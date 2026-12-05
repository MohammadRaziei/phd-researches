"""Checks for spark_gpu.py:  python test_spark_gpu.py [N] [device]      (device defaults to cuda if available, else cpu)
 1. kgraphs_gpu vs kg.kgraphs_batch (same start): labels agree up to near-ties, CAR
 2. float64 statistics vs per-block float32 statistics (stats='f32chunk')
 3. spark_gpu end to end vs the serial exp6 recipe (restart scores, labels, CAR)"""
import sys, numpy as np, torch
from kg import GL, init_stats, kgraphs_batch, evaluate
from fast import kgraphs_prune, graphs_from, cheap_obj
from spark_gpu import kgraphs_gpu, spark_gpu, warmup, stats_gpu
from exp_common import data
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60000
dev = sys.argv[2] if len(sys.argv) > 2 else ('cuda' if torch.cuda.is_available() else 'cpu')
print('device:', dev, torch.cuda.get_device_name(0) if dev == 'cuda' else '')
if dev == 'cuda': warmup(dev)
m, K, snr, seed = 30, 5, 15, 3
rng, Ws, X, y = data(m, K, N, snr, seed); S0 = init_stats(X, K, 100, rng)
car = lambda r, g: evaluate(X, y, Ws, r, g)['car']
Xt = torch.from_numpy(X).to(dev)

g = GL(m, 5, 5); rb = kgraphs_batch(X, K, g, S0, max_epochs=60)
g1 = GL(m, 5, 5); rg = kgraphs_gpu(Xt, K, g1, S0=S0, max_epochs=60)
agree = float((rb['a'] == rg['a']).mean())
print(f"[1] gpu vs batch: label agreement {agree:.6f}  epochs {rb['epochs']} vs {rg['epochs']}  CAR {car(rb, g):.4f} vs {car(rg, g1):.4f}")
assert agree > 0.999 and abs(rb['epochs'] - rg['epochs']) <= 1

S64, c64 = stats_gpu(Xt, torch.from_numpy(rg['a']).to(dev), K, 'f64')
S32, c32 = stats_gpu(Xt, torch.from_numpy(rg['a']).to(dev), K, 'f32chunk')
rel = max(float(np.abs(S64[k] - S32[k]).max() / np.abs(S64[k]).max()) for k in range(K))
print(f"[2] statistics f64 vs f32chunk: max relative difference {rel:.1e}  counts equal {np.array_equal(c64, c32)}"); assert rel < 1e-5

idx = np.random.default_rng(seed + 7).permutation(N)[:N * 5 // 100]; Xs = X[idx]
gs = GL(m, 5, 5); best = None
for j in range(3):
    S0j = S0 if j == 0 else init_stats(X, K, 100, np.random.default_rng(10_000 * seed + j))
    r = kgraphs_batch(Xs, K, gs, S0j, max_epochs=60); sc = cheap_obj(Xs, r, gs)
    if best is None or sc < best[0]: best = (sc, r)
ser = kgraphs_prune(X, K, gs, S0, max_epochs=60, init=graphs_from(best[1], gs))
res = spark_gpu(X, K, S0, p=5, R=3, seed=seed, device=dev)
a = float((ser['a'] == res['a']).mean())
print(f"[3] SPARK serial vs gpu: label agreement {a:.6f}  CAR {car(ser, gs):.4f} vs {car(res, res['gl']):.4f}  "
      f"best restart {res['best_restart']}  scores {np.round(res['restart_scores'], 5)}  times: transfer {res['t_transfer']:.3f}s "
      f"restarts {res['time_restarts']:.3f}s refine {res['time_refine']:.3f}s")
assert a > 0.999
print('ok')
