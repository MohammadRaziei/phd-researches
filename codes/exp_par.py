"""exp_par: batch K-graphs vs SPARK (warm5_r3, as exp6) serial vs SPARK thread-parallel (spark_par.py) [vs SPARK on the GPU].
Usage: python exp_par.py TAG s0 s1 [W1,W2,...]      TAG in A1,B,A2 (as exp6).  Prints one JSON line per seed and a summary.
Run with the free-threaded interpreter and OPENBLAS_NUM_THREADS=1 (the Makefile does this: make exp-par).
GPU rows: set SPARK_GPU=cuda (needs torch with CUDA; Makefile: make exp-gpu). Both statistics modes are timed."""
import sys, os, time, statistics as st
import numpy as np
from kg import GL, init_stats, kgraphs_batch, evaluate
from fast import kgraphs_prune, graphs_from, cheap_obj
from spark_par import spark_par, _one_blas_thread
from exp_common import data, emit
CFG = dict(A1=(30, 5, 100000, 15), B=(30, 8, 200000, 10), A2=(30, 5, 1000000, 15))
tag, s0, s1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); m, K, N, snr = CFG[tag]
WL = [int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else [1, 2, 4, 8, 16]
p, R = 5, 3
GPU = os.environ.get('SPARK_GPU')
if GPU:
    import torch
    from spark_gpu import spark_gpu, kgraphs_gpu, warmup
    warmup(GPU)
ev = lambda X, y, Ws, r, g: float(evaluate(X, y, Ws, r, g)['car'])
rows = []
for seed in range(s0, s1):
    rng, Ws, X, y = data(m, K, N, snr, seed); S0 = init_stats(X, K, 100, rng); out = dict(tag=tag, seed=seed)
    with _one_blas_thread():
        g = GL(m, 5, 5); r = kgraphs_batch(X, K, g, S0, max_epochs=60)
        out['batch'] = dict(time=r['time'], epochs=r['epochs'], car=ev(X, y, Ws, r, g))
        g = GL(m, 5, 5); t0 = time.perf_counter(); best = None            # serial SPARK, exactly the exp6 recipe
        idx = np.random.default_rng(seed + 7).permutation(N)[:N * p // 100]; Xs = X[idx]
        for j in range(R):
            S0j = S0 if j == 0 else init_stats(X, K, 100, np.random.default_rng(10_000 * seed + j))
            rs = kgraphs_batch(Xs, K, g, S0j, max_epochs=60); sc = cheap_obj(Xs, rs, g)
            if best is None or sc < best[0]: best = (sc, rs)
        ser = kgraphs_prune(X, K, g, S0, max_epochs=60, init=graphs_from(best[1], g))
        out['serial'] = dict(time=time.perf_counter() - t0, epochs=ser['epochs'], car=ev(X, y, Ws, ser, g))
    out['par'] = {}
    for W in WL:
        pr = spark_par(X, K, S0, p=p, R=R, seed=seed, workers=W)
        out['par'][W] = dict(time=pr['time'], t_restarts=pr['time_restarts'], t_refine=pr['time_refine'], epochs=pr['epochs'],
                             car=ev(X, y, Ws, pr, pr['gl']), same_labels=float((pr['a'] == ser['a']).mean()))
    if GPU:
        Xt = torch.from_numpy(X).to(GPU); t0 = time.perf_counter(); g = GL(m, 5, 5)     # batch K-graphs on the GPU: the fair GPU baseline
        bg = kgraphs_gpu(Xt, K, g, S0=S0, max_epochs=60, stats='f32chunk'); del Xt
        out['batch_gpu'] = dict(time=bg['time'], epochs=bg['epochs'], car=ev(X, y, Ws, bg, g), same_labels=float((bg['a'] == r['a']).mean()))
        out['gpu'] = {}
        for mode in ('f64', 'f32chunk'):
            gr = spark_gpu(X, K, S0, p=p, R=R, seed=seed, device=GPU, stats=mode)
            out['gpu'][mode] = dict(time=gr['time'], t_transfer=gr['t_transfer'], t_restarts=gr['time_restarts'], t_refine=gr['time_refine'],
                                    epochs=gr['epochs'], car=ev(X, y, Ws, gr, gr['gl']), same_labels=float((gr['a'] == ser['a']).mean()))
    emit(**out); rows.append(out)
med = lambda xs: st.median(xs)
print(f"\n=== {tag}  N={N}  seeds={len(rows)}  (median over seeds; BLAS 1 thread) ===")
bt, sT = med([r['batch']['time'] for r in rows]), med([r['serial']['time'] for r in rows])
print(f"batch K-graphs   {bt:8.2f} s   CAR {med([r['batch']['car'] for r in rows]):.4f}")
print(f"SPARK serial     {sT:8.2f} s   CAR {med([r['serial']['car'] for r in rows]):.4f}   ({bt / sT:.2f}x vs batch)")
print("SPARK parallel   workers   time s   restarts s   refine s   x serial-SPARK   x batch    CAR      labels==serial(min)")
for W in WL:
    q = [r['par'][W] for r in rows]; t = med([x['time'] for x in q])
    print(f"                 {W:7d} {t:9.2f} {med([x['t_restarts'] for x in q]):11.2f} {med([x['t_refine'] for x in q]):10.2f} "
          f"{sT / t:13.2f}x {bt / t:9.2f}x   {med([x['car'] for x in q]):.4f}   {min(x['same_labels'] for x in q):.6f}")
if GPU:
    bgt = med([r['batch_gpu']['time'] for r in rows])
    print(f"batch K-graphs on the GPU (f32chunk, data already on the device) {bgt:8.2f} s   CAR {med([r['batch_gpu']['car'] for r in rows]):.4f}   "
          f"({bt / bgt:.2f}x vs batch CPU)")
    print("SPARK GPU        stats        time s   transfer s  restarts s   refine s   x serial-SPARK   x batch    CAR      labels==serial(min)")
    for mode in ('f64', 'f32chunk'):
        q = [r['gpu'][mode] for r in rows]; t = med([x['time'] for x in q])
        print(f"                 {mode:9s} {t:9.2f} {med([x['t_transfer'] for x in q]):11.3f} {med([x['t_restarts'] for x in q]):10.2f} "
              f"{med([x['t_refine'] for x in q]):10.2f} {sT / t:13.2f}x {bt / t:9.2f}x   {med([x['car'] for x in q]):.4f}   {min(x['same_labels'] for x in q):.6f}")
