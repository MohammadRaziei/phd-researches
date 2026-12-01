import numpy as np, time
from kg import *
m=30; K=5; N=100000
rng = np.random.default_rng(999)   # tuning seed, NOT used in final runs
Ws = [make_graph(m, rng) for _ in range(K)]
X,y = gen_data(Ws, N, 15, rng)
gl = GL(m,5,5); n0=100
S0 = init_stats(X,K,n0,rng)
r = kgraphs_batch(X,K,gl,S0)
e = evaluate(X,y,Ws,r,gl)
print("batch", r['epochs'], round(r['time'],1), round(r['t_gl'],1), {k:round(float(v),3) for k,v in e.items()})
for B in [2048, 8192]:
    for a0 in [0.02, 0.05, 0.15, 0.4]:
        gl2 = GL(m,5,5)
        r = egraphs(X,K,gl2,S0,n0,T=3,B=B,alpha0=a0)
        e = evaluate(X,y,Ws,r,gl2)
        print(f"online B={B} a0={a0} t={r['time']:.1f}s tgl={r['t_gl']:.1f}s", {k:round(float(v),3) for k,v in e.items()})
