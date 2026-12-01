import numpy as np, time, sys
from kg import *
m=30
for K in [3,5]:
    for seed in range(3):
        rng = np.random.default_rng(100+seed)
        Ws = [make_graph(m, rng) for _ in range(K)]
        X,y = gen_data(Ws, 4000, 15, rng)
        gl = GL(m,5,5)
        n0 = 100
        S0 = init_stats(X,K,n0,rng)
        r = kgraphs_batch(X,K,gl,S0)
        e = evaluate(X,y,Ws,r,gl)
        # kmeans baseline quick
        print(f"K={K} seed={seed} batch: ep={r['epochs']} t={r['time']:.1f}s tgl={r['t_gl']:.1f}s", {k:round(v,3) for k,v in e.items()})
