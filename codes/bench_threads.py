"""bench_threads: GIL (3.14) vs free-threaded (3.14t) for K-graphs / SPARK.
Prints one JSON line per run with:
  - single-thread baseline (batch, pruned) and share of graph-learning time
  - for each thread count T in RS: sequential vs ThreadPoolExecutor(T) for
      * T restarts on a p% subsample          (task-parallel, mostly Python-overhead + small BLAS)
      * the assignment step split in T chunks (data-parallel, big BLAS/einsum calls)
  - K independent graph solves, sequential vs K threads (pure-Python-overhead part)
  Threaded restarts are checked to be identical to sequential ones; for the chunked assignment we report
  label equality, bitwise equality and the max relative cost difference (BLAS may round differently per matrix shape).
  Timings are medians over repeats after a warm-up.
Usage: python bench_threads.py [N] [seed] [RS comma list]   e.g. 1000000 100 1,2,4,8
Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 so BLAS threads do not mix with ours."""
import sys, time, json, os
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from kg import GL, init_stats, kgraphs_batch, lap_from, assign_costs
from fast import kgraphs_prune, cheap_obj
from exp_common import data

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 100
RS = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else [1, 2, 4, 8]
m, K, snr, p = 30, 5, 15, 5
rng, Ws, X, y = data(m, K, N, snr, seed)
S0 = init_stats(X, K, 100, rng)
out = dict(py=sys.version.split()[0], gil=sys._is_gil_enabled(), nproc=os.cpu_count(), N=N, seed=seed,
           blas_threads=os.environ.get('OPENBLAS_NUM_THREADS'))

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

# data-parallel assignment step
Ls = [lap_from(W).astype(np.float32) for W in Ws]; trs = [float(np.trace(lap_from(W))) for W in Ws]
def chunk(c, T):
    b = np.linspace(0, N, T + 1).astype(int)
    return assign_costs(X[b[c]:b[c + 1]], Ls, trs)

# warm-up: thread pool start, BLAS init, page faults, first-call costs
one_start(0); assign_costs(X[:2000], Ls, trs)
with ThreadPoolExecutor(2) as ex: list(ex.map(lambda i: chunk(i, 2), range(2)))

sweep = []
for T in RS:
    ts, seq = med_timed(lambda: [one_start(j) for j in range(T)], 3)
    def par():
        with ThreadPoolExecutor(T) as ex: return list(ex.map(one_start, range(T)))
    tt, thr = med_timed(par, 3)
    same = all(abs(a[0] - b[0]) < 1e-9 and np.array_equal(a[1]['a'], b[1]['a']) for a, b in zip(seq, thr))
    # assignment: one call on all data vs T chunks in T threads
    ta, Cfull = med_timed(lambda: assign_costs(X, Ls, trs), 7)
    def par_a():
        with ThreadPoolExecutor(T) as ex: return np.concatenate(list(ex.map(lambda c: chunk(c, T), range(T))))
    tat, Cthr = med_timed(par_a, 7)
    rel = float(np.max(np.abs(Cfull - Cthr) / (np.abs(Cfull) + 1e-30)))
    sweep.append(dict(T=T, restarts_seq=ts, restarts_thr=tt, restarts_same=bool(same),
                      assign_seq=ta, assign_thr=tat,
                      assign_labels_same=bool(np.array_equal(Cfull.argmin(1), Cthr.argmin(1))),
                      assign_bitwise=bool(np.array_equal(Cfull, Cthr)), assign_maxrel=rel))
out['sweep'] = sweep

# K independent graph solves
def solve_k(k): return GL(m, 5, 5).solve(S0[k], None, 300)[0]
ts2, a = med_timed(lambda: [solve_k(k) for k in range(K)], 5)
def par2():
    with ThreadPoolExecutor(K) as ex: return list(ex.map(solve_k, range(K)))
tt2, b = med_timed(par2, 5)
out.update(gl_seq=ts2, gl_thr=tt2, gl_same=all(np.allclose(x, z) for x, z in zip(a, b)))
print(json.dumps(out))
