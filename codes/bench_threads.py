"""bench_threads: threads (free-threaded Python 3.14t) for K-graphs / SPARK. One JSON line per run:
  - single-thread baseline (batch, pruned) and share of graph-learning time
  - single-thread sweep of the assignment kernel: original (chunk=200000), blocked (smaller chunk), fused GEMM
  - for each thread count T in RS:
      * T restarts on a p% subsample: sequential vs T threads, per-start times (ceiling = sum/max from load imbalance)
      * assignment split in T chunks for each variant: sequential vs T threads
  - K independent graph solves, sequential vs K threads
Threaded restarts must equal sequential ones; assignment is checked for label agreement with the original kernel,
and bitwise/relative equality of threaded vs sequential result of the same variant.
Usage: python bench_threads.py [N] [seed] [RS comma list]   e.g. 1000000 100 1,2,4,8
Env: BCH = block size of the cache-friendly variants (default 1024). Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1."""
import sys, time, json, os
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from kg import GL, init_stats, kgraphs_batch, lap_from, assign_costs
from fast import kgraphs_prune, cheap_obj
from assign_fast import assign_costs_fused
from exp_common import data

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 100
RS = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else [1, 2, 4, 8]
BCH = int(os.environ.get('BCH', 1024))
m, K, snr, p = 30, 5, 15, 5
rng, Ws, X, y = data(m, K, N, snr, seed)
S0 = init_stats(X, K, 100, rng)
out = dict(py=sys.version.split()[0], gil=sys._is_gil_enabled(), nproc=os.cpu_count(), N=N, seed=seed,
           blas_threads=os.environ.get('OPENBLAS_NUM_THREADS'), bch=BCH)

def timed(f):
    t = time.perf_counter(); r = f(); return time.perf_counter() - t, r

def med_timed(f, reps):
    """median wall time over reps runs (and the last result): single runs are too noisy for ms-scale work"""
    ts = []; r = None
    for _ in range(reps):
        t = time.perf_counter(); r = f(); ts.append(time.perf_counter() - t)
    return float(np.median(ts)), r

# single-thread baseline
tb, rb = timed(lambda: kgraphs_batch(X, K, GL(m, 5, 5), S0, max_epochs=60))
out.update(batch_time=tb, batch_epochs=rb['epochs'], batch_gl_share=rb['t_gl'] / rb['time'])
tp, rp = timed(lambda: kgraphs_prune(X, K, GL(m, 5, 5), S0, max_epochs=60))
out.update(prune_time=tp, prune_epochs=rp['epochs'], prune_gl_share=rp['t_gl'] / rp['time'])

# restarts on a subsample
idx = np.random.default_rng(seed + 7).permutation(N)[:N * p // 100]; Xs = X[idx]
S0s = [S0] + [init_stats(X, K, 100, np.random.default_rng(10_000 * seed + j)) for j in range(1, max(RS))]

def one_start(j):
    gl = GL(m, 5, 5)                                   # own solver object per thread
    rs = kgraphs_batch(Xs, K, gl, S0s[j], max_epochs=60)
    return cheap_obj(Xs, rs, gl), rs

# assignment variants (all take a block of signals, return N x K float32 costs)
Ls = [lap_from(W).astype(np.float32) for W in Ws]; trs = [float(np.trace(lap_from(W))) for W in Ws]
VARIANTS = {
    'orig':    lambda Xc: assign_costs(Xc, Ls, trs),                          # chunk=200000, as in the paper's code
    'blocked': lambda Xc: assign_costs(Xc, Ls, trs, chunk=BCH),               # same arithmetic, cache-sized blocks
    'fused':   lambda Xc: assign_costs_fused(Xc, Ls, trs, chunk=BCH),         # one GEMM per block, reused buffer
}
bounds = lambda T: np.linspace(0, N, T + 1).astype(int)

# warm-up: thread pool start, BLAS init, page faults, first-call costs
one_start(0)
for f in VARIANTS.values(): f(X[:2000])
with ThreadPoolExecutor(2) as ex: list(ex.map(lambda i: VARIANTS['orig'](X[:1000]), range(2)))

# single-thread sweep of the assignment kernel
Cref = VARIANTS['orig'](X); lab_ref = Cref.argmin(1); chunks = []
def chunk_entry(name, ch, f):
    t, C = med_timed(f, 5)
    chunks.append(dict(variant=name, chunk=ch, ms=t * 1e3, maxrel=float(np.max(np.abs(C - Cref) / (np.abs(Cref) + 1e-30))),
                       labels_same=bool(np.array_equal(C.argmin(1), lab_ref))))
for ch in (200000, 65536, 16384, 4096, 1024): chunk_entry('blocked', ch, lambda: assign_costs(X, Ls, trs, chunk=ch))
for ch in (16384, 4096, 1024):                chunk_entry('fused', ch, lambda: assign_costs_fused(X, Ls, trs, chunk=ch))
out['assign_chunks'] = chunks

sweep = []
for T in RS:
    ts, seq = med_timed(lambda: [one_start(j) for j in range(T)], 3)
    def par():
        with ThreadPoolExecutor(T) as ex: return list(ex.map(one_start, range(T)))
    tt, thr = med_timed(par, 3)
    same = all(abs(a[0] - b[0]) < 1e-9 and np.array_equal(a[1]['a'], b[1]['a']) for a, b in zip(seq, thr))
    st_ = [rs['time'] for _, rs in seq]
    entry = dict(T=T, restarts_seq=ts, restarts_thr=tt, restarts_same=bool(same), start_times=st_,
                 start_epochs=[rs['epochs'] for _, rs in seq], assign={})
    bd = bounds(T)
    for name, f in VARIANTS.items():
        ta, Cfull = med_timed(lambda: f(X), 7)
        def par_a():
            with ThreadPoolExecutor(T) as ex: return np.concatenate(list(ex.map(lambda c: f(X[bd[c]:bd[c + 1]]), range(T))))
        tat, Cthr = med_timed(par_a, 7)
        entry['assign'][name] = dict(seq=ta, thr=tat, labels_vs_orig=bool(np.array_equal(Cthr.argmin(1), lab_ref)),
                                     bitwise=bool(np.array_equal(Cfull, Cthr)),
                                     maxrel=float(np.max(np.abs(Cfull - Cthr) / (np.abs(Cfull) + 1e-30))))
    sweep.append(entry)
out['sweep'] = sweep

# K independent graph solves
def solve_k(k): return GL(m, 5, 5).solve(S0[k], None, 300)[0]
ts2, a = med_timed(lambda: [solve_k(k) for k in range(K)], 5)
def par2():
    with ThreadPoolExecutor(K) as ex: return list(ex.map(solve_k, range(K)))
tt2, b = med_timed(par2, 5)
out.update(gl_seq=ts2, gl_thr=tt2, gl_same=all(np.allclose(x, z) for x, z in zip(a, b)))
print(json.dumps(out))
