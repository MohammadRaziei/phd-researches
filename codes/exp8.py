"""exp8: competitors. Independent implementations (LTS4 graph-structure-learning: K-graphs, GLMM; sklearn full-covariance GMM)
versus our batch K-graphs and SPARK-graphs. CAR is computed from each method's returned labels (best permutation).
Usage (run with the venv that has graph_learn and scikit-learn 1.5.2):
  python exp8.py TAG M SNR N S0 S1 METHODS [TIMEOUT_S=120] [INIT_ITERS=300] > exp8_TAG.log
METHODS: comma list of gmm (1 init),gmm10 (10 inits),kg_lts4,glmm_lts4,ours_batch,spark   (avg_degree=5 is given to LTS4 methods: the true 5-NN degree)"""
import numpy as np, sys, time, signal, json
from scipy.optimize import linear_sum_assignment
from kg import make_graph, gen_data, oracle_car, GL, init_stats, kgraphs_batch
from fast import kgraphs_prune, graphs_from, cheap_obj
from exp_common import emit
tag, m, snr, N, s0, s1, meths = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7].split(",")
TMO = int(sys.argv[8]) if len(sys.argv) > 8 else 120; INIT = int(sys.argv[9]) if len(sys.argv) > 9 else 300; K = 5; n0 = max(100, 3 * m)
def car(y, a):
    C = np.zeros((K, K)); np.add.at(C, (y, a), 1); r, c = linear_sum_assignment(-C); return float(C[r, c].sum() / len(y))
class TO(Exception): pass
def _h(*a): raise TO()
signal.signal(signal.SIGALRM, _h)
def spark(X, S0, seed, p=5, R=3):
    Xs = X[np.random.default_rng(seed + 7).permutation(len(X))[:len(X) * p // 100]]; g = GL(m, 5, 5); best = None
    for j in range(R):
        S0j = S0 if j == 0 else init_stats(X, K, n0, np.random.default_rng(10_000 * seed + j))
        rs = kgraphs_batch(Xs, K, g, S0j, max_epochs=60, init_iters=INIT); sc = cheap_obj(Xs, rs, g)
        if best is None or sc < best[0]: best = (sc, rs)
    return kgraphs_prune(X, K, g, S0, max_epochs=60, init=graphs_from(best[1], g))['a']
for seed in range(s0, s1):
    rng = np.random.default_rng(seed); Ws = [make_graph(m, rng) for _ in range(K)]; X, y = gen_data(Ws, N, snr, rng); X64 = X.astype(np.float64); S0 = init_stats(X, K, n0, rng)
    out = dict(tag=tag, m=m, snr=snr, N=N, seed=seed, oracle=float(oracle_car(X, y, Ws)))
    for name in meths:
        t = time.perf_counter(); signal.alarm(TMO)
        try:
            if name == "gmm":
                from sklearn.mixture import GaussianMixture; lab = GaussianMixture(K, covariance_type="full", n_init=1, max_iter=100, random_state=seed).fit_predict(X64)
            elif name == "gmm10":
                from sklearn.mixture import GaussianMixture; lab = GaussianMixture(K, covariance_type="full", n_init=10, max_iter=100, random_state=seed).fit_predict(X64)
            elif name == "kg_lts4":
                from graph_learn.clustering.kgraphs import KGraphs; lab = KGraphs(K, avg_degree=5, max_iter=50, random_state=seed).fit_predict(X64)
            elif name == "glmm_lts4":
                from graph_learn.clustering.glmm import GLMM; lab = GLMM(K, avg_degree=5, max_iter=30, random_state=seed).fit_predict(X64)
            elif name == "ours_batch":
                g = GL(m, 5, 5); lab = kgraphs_batch(X, K, g, S0, max_epochs=60, init_iters=INIT)['a']
            elif name == "spark":
                lab = spark(X, S0, seed)
            signal.alarm(0); out[name] = dict(time=time.perf_counter() - t, car=car(y, np.asarray(lab)), status="ok")
        except TO: out[name] = dict(time=float(TMO), car=None, status="timeout")
        except Exception as e: signal.alarm(0); out[name] = dict(time=time.perf_counter() - t, car=None, status=f"error:{type(e).__name__}")
    emit(**out)
