import numpy as np, time, json, sys
from kg import *

def run(m, K, N, snr, seed, B=4096, a0=0.15, T=3, tag="", rand_init=False):
    rng = np.random.default_rng(seed)
    Ws = [make_graph(m, rng) for _ in range(K)]
    X, y = gen_data(Ws, N, snr, rng)
    n0 = 100
    S0 = init_stats(X, K, (N // K) if rand_init else n0, rng)
    out = dict(m=m, K=K, N=N, snr=snr, seed=seed, tag=tag)
    gl = GL(m, 5, 5)
    rb = kgraphs_batch(X, K, gl, S0)
    eb = evaluate(X, y, Ws, rb, gl)
    out['batch'] = dict(epochs=rb['epochs'], time=rb['time'], t_gl=rb['t_gl'], **{k: float(v) for k, v in eb.items()})
    if not rand_init:
        gl2 = GL(m, 5, 5)
        ro = egraphs(X, K, gl2, S0, n0, T=T, B=B, alpha0=a0, seed=seed)
        eo = evaluate(X, y, Ws, ro, gl2)
        out['online'] = dict(epochs=T, time=ro['time'], t_gl=ro['t_gl'], **{k: float(v) for k, v in eo.items()})
    print(json.dumps(out), flush=True)

cfgs = []
for s in range(3):
    cfgs.append(dict(m=30, K=5, N=100000, snr=15, seed=s, tag="A1"))
for s in range(3):
    cfgs.append(dict(m=30, K=5, N=1000000, snr=15, seed=s, tag="A2"))
for s in range(3):
    cfgs.append(dict(m=30, K=8, N=200000, snr=10, seed=s, tag="B_hard"))
for s in range(3):
    cfgs.append(dict(m=30, K=5, N=100000, snr=15, seed=s, tag="A1_randinit", rand_init=True))
for s in range(2):
    cfgs.append(dict(m=100, K=5, N=200000, snr=15, seed=s, tag="C_bigm"))
START = int(sys.argv[1]) if len(sys.argv) > 1 else 0
for c in cfgs[START:]:
    run(**c)
print("DONE", flush=True)
