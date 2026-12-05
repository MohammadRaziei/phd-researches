"""Thread-parallel SPARK-graphs (restarts on a subsample + exact pruned refinement), for free-threaded Python 3.14t
(also works, with less speed-up on the Python-level parts, under the GIL: NumPy releases it for large array operations).

Design (see notes in the docstrings below):
  * kgraphs_prune_par  - same algorithm as fast.kgraphs_prune. The N signals are cut into FIXED tasks of `task_rows` rows
    (independent of the number of workers). One task does, for its own slice only, everything of an epoch: bound update,
    survivor test, re-assignment of the survivors, and the partial second-moment corrections. Tasks write only to their own
    slice of the shared arrays (a, u, l, nx2) and return partial sums; the main thread adds the partial sums in task
    order. Hence: no locks, and the result does not depend on the number of workers (bitwise).
    The K graph solves stay serial (about 1% of the time at N=1e6).
  * the cost kernel is the cache-friendly fused GEMM of assign_fast.py (labels agree with assign_costs up to float32
    rounding, relative cost difference ~5e-7; the pruning slack 1e-6*||x||^2 covers it).
  * spark_par          - R restarts of batch K-graphs on a p% subsample run in R threads (own GL per thread), best by the
    label-free cheap_obj, then kgraphs_prune_par on all the data.
BLAS is limited to one thread inside these functions (threadpoolctl) so BLAS threads do not mix with ours."""
import os, time, contextlib
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from kg import GL, lap_from, kgraphs_batch, init_stats
from fast import _M, graphs_from, cheap_obj
from assign_fast import assign_costs_fused
try:
    from threadpoolctl import threadpool_limits
except Exception:                                    # pragma: no cover
    threadpool_limits = None

@contextlib.contextmanager
def _one_blas_thread():
    if threadpool_limits is None: yield
    else:
        with threadpool_limits(1): yield

def kgraphs_prune_par(X, K, gl, S0, max_epochs=60, gl_iters=60, init_iters=300, tol=1e-4, slack=1e-6, init=None,
                      workers=None, task_rows=16384, block=1024, pool=None):
    """Parallel version of fast.kgraphs_prune (same arguments, same result dict). init=(Ws, states): warm start."""
    N, m = X.shape
    t0 = time.perf_counter(); tgl = 0.0
    own = pool is None
    if own: pool = ThreadPoolExecutor(workers or os.cpu_count() or 1)
    tasks = [(s, min(s + task_rows, N)) for s in range(0, N, task_rows)]
    pmap = lambda f: list(pool.map(f, tasks))        # results come back in task order
    try:
        with _one_blas_thread():
            states, Ws = [], []
            if init is not None:
                Ws, states = [w.copy() for w in init[0]], list(init[1])
            else:
                for k in range(K):
                    t = time.perf_counter(); W, st = gl.solve(S0[k], None, init_iters)
                    states.append(st); Ws.append(W); tgl += time.perf_counter() - t
            nx2 = np.empty(N, np.float32); a = np.empty(N, np.intp)
            u = np.empty(N, np.float32); l = np.empty(N, np.float32)
            Mold = None; first = True; Ssum = [None] * K; cnt = np.zeros(K); surv = []
            for ep in range(1, max_epochs + 1):
                M = _M(Ws); M32 = [Mk.astype(np.float32) for Mk in M]; ones = [1.0] * K
                if first:                                # first epoch: full pass, in parallel
                    def full_pass(task):
                        s, e = task; xb = X[s:e]
                        nx2[s:e] = np.einsum('ij,ij->i', xb, xb)
                        C = assign_costs_fused(xb, M32, ones, block)
                        part = np.partition(C, 1, axis=1)
                        a[s:e] = C.argmin(1); u[s:e] = part[:, 0]; l[s:e] = part[:, 1]
                        Xd = xb.astype(np.float64); ak = a[s:e]; S = []; c = np.zeros(K)
                        for k in range(K):
                            Xk = Xd[ak == k]; S.append(Xk.T @ Xk); c[k] = len(Xk)
                        return S, c
                    res = pmap(full_pass)
                    for k in range(K):
                        Ssum[k] = sum(r[0][k] for r in res); cnt[k] = sum(r[1][k] for r in res)
                    changed = 1.0; surv.append(1.0); first = False
                else:
                    delta = np.array([np.linalg.norm(M[k] - Mold[k], 2) for k in range(K)]) * (1 + 1e-3)
                    dmax = delta.max(); delta32 = delta.astype(np.float32)
                    def step(task):
                        s, e = task
                        ub, lb, ab, nb = u[s:e], l[s:e], a[s:e], nx2[s:e]       # views: this task's slice only
                        ub += delta32[ab] * nb + slack * nb
                        lb -= dmax * nb + slack * nb
                        idx = np.nonzero(ub > lb)[0]
                        if not len(idx): return 0, 0, None, None
                        xb = X[s:e]
                        Cs = assign_costs_fused(xb[idx], M32, ones, block)
                        an = Cs.argmin(1); ps = np.partition(Cs, 1, axis=1)
                        ub[idx] = ps[:, 0]; lb[idx] = ps[:, 1]
                        mv = an != ab[idx]; ch = idx[mv]; new = an[mv]; old = ab[ch]
                        if not len(ch): return len(idx), 0, None, None
                        Xc = xb[ch].astype(np.float64)
                        dS = [None] * K; dc = np.zeros(K)
                        for k in range(K):
                            o = old == k; n_ = new == k
                            if o.any(): dS[k] = -(Xc[o].T @ Xc[o]); dc[k] -= o.sum()
                            if n_.any():
                                add = Xc[n_].T @ Xc[n_]; dS[k] = add if dS[k] is None else dS[k] + add; dc[k] += n_.sum()
                        ab[ch] = new
                        return len(idx), len(ch), dS, dc
                    res = pmap(step)
                    surv.append(sum(r[0] for r in res) / N); changed = sum(r[1] for r in res) / N
                    for r in res:                        # reduce in task order -> deterministic
                        if r[2] is None: continue
                        for k in range(K):
                            if r[2][k] is not None: Ssum[k] += r[2][k]
                        cnt += r[3]
                Mold = M
                if changed < tol: break
                for k in range(K):
                    if cnt[k] < 5: continue
                    t = time.perf_counter(); Ws[k], states[k] = gl.solve(Ssum[k] / cnt[k], states[k], gl_iters)
                    tgl += time.perf_counter() - t
    finally:
        if own: pool.shutdown()
    total = time.perf_counter() - t0
    Sfin = [Ssum[k] / max(1, cnt[k]) for k in range(K)]
    return dict(a=a, S=Sfin, states=states, epochs=ep, time=total, t_gl=tgl, surv=surv)

def spark_par(X, K, S0, p=5, R=3, seed=0, make_gl=None, workers=None, max_epochs=60, task_rows=16384, block=1024):
    """SPARK-graphs: R restarts of batch K-graphs on a p% subsample (in R threads), best by the label-free cheap_obj,
    then exact pruned refinement on all the data (thread-parallel). Same recipe as exp6 (warm{p}_r{R}).
    S0: initial second-moment matrices of the first start; further starts are seeded like in exp6."""
    N, m = X.shape
    make_gl = make_gl or (lambda: GL(m, 5, 5))
    workers = workers or os.cpu_count() or 1
    t0 = time.perf_counter()
    idx = np.random.default_rng(seed + 7).permutation(N)[:N * p // 100]; Xs = X[idx]
    S0s = [S0] + [init_stats(X, K, 100, np.random.default_rng(10_000 * seed + j)) for j in range(1, R)]
    def one_start(j):
        g = make_gl()
        rs = kgraphs_batch(Xs, K, g, S0s[j], max_epochs=max_epochs)
        return cheap_obj(Xs, rs, g), rs, g
    with ThreadPoolExecutor(min(R, workers)) as ex, _one_blas_thread():
        starts = list(ex.map(one_start, range(R)))
    scores = [s[0] for s in starts]; j = int(np.argmin(scores)); _, best, g = starts[j]
    t_restarts = time.perf_counter() - t0
    res = kgraphs_prune_par(X, K, g, S0, max_epochs=max_epochs, init=graphs_from(best, g), workers=workers,
                            task_rows=task_rows, block=block)
    res.update(time_restarts=t_restarts, time_refine=res['time'], time=time.perf_counter() - t0,
               restart_scores=scores, best_restart=j, gl=g)
    return res
