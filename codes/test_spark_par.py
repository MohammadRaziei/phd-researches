"""Checks for spark_par.py:  python test_spark_par.py [N]
 1. kgraphs_prune_par agrees with fast.kgraphs_prune (labels up to float32 rounding; epochs; CAR)
 2. the result does not depend on the number of workers (bitwise), because tasks are fixed and reduced in order
 3. spark_par end to end: same recipe as exp6, CAR close to serial SPARK"""
import sys, time, numpy as np
from kg import GL, init_stats, kgraphs_batch, evaluate
from fast import kgraphs_prune, graphs_from, cheap_obj
from spark_par import kgraphs_prune_par, spark_par
from exp_common import data
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60000
m, K, snr, seed = 30, 5, 15, 3
rng, Ws, X, y = data(m, K, N, snr, seed); S0 = init_stats(X, K, 100, rng)
car = lambda r, g: evaluate(X, y, Ws, r, g)['car']

g = GL(m, 5, 5); rs = kgraphs_prune(X, K, g, S0, max_epochs=60)
res = {}
for w in (1, 4):
    g2 = GL(m, 5, 5); res[w] = kgraphs_prune_par(X, K, g2, S0, max_epochs=60, workers=w, task_rows=8192)
agree = float((rs['a'] == res[4]['a']).mean())
print(f"[1] prune_par vs prune: label agreement {agree:.6f}  epochs {rs['epochs']} vs {res[4]['epochs']}  "
      f"CAR {car(rs, g):.4f} vs {car(res[4], g2):.4f}  surv(serial)={[round(s, 3) for s in rs['surv']][:5]}  surv(par)={[round(s, 3) for s in res[4]['surv']][:5]}")
assert agree > 0.9995 and abs(rs['epochs'] - res[4]['epochs']) <= 1
same = np.array_equal(res[1]['a'], res[4]['a']) and all(np.array_equal(res[1]['S'][k], res[4]['S'][k]) for k in range(K))
print(f"[2] workers=1 vs workers=4: identical labels and statistics: {same}"); assert same

# warm start path + end to end SPARK, same recipe as exp6 (warm5_r3), serial reference built from the original code
idx = np.random.default_rng(seed + 7).permutation(N)[:N * 5 // 100]; Xs = X[idx]
gs = GL(m, 5, 5); best = None
for j in range(3):
    S0j = S0 if j == 0 else init_stats(X, K, 100, np.random.default_rng(10_000 * seed + j))
    r = kgraphs_batch(Xs, K, gs, S0j, max_epochs=60); sc = cheap_obj(Xs, r, gs)
    if best is None or sc < best[0]: best = (sc, r)
ser = kgraphs_prune(X, K, gs, S0, max_epochs=60, init=graphs_from(best[1], gs))
par = spark_par(X, K, S0, p=5, R=3, seed=seed, workers=4, task_rows=8192)
a = float((ser['a'] == par['a']).mean())
print(f"[3] SPARK serial vs parallel: label agreement {a:.6f}  CAR {car(ser, gs):.4f} vs {car(par, par['gl']):.4f}  "
      f"restart scores {np.round(par['restart_scores'], 5)} best={par['best_restart']}")
assert a > 0.999
print('ok')
