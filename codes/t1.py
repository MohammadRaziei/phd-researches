import numpy as np, time
from kg import *
rng = np.random.default_rng(0)
m=30
W = make_graph(m, rng)
X,_ = gen_data([W], 5000, 15, rng, np.float64)
S = X.T@X/len(X)
iu = np.triu_indices(m,1)
for a in [0.1,0.5,1,2,5]:
    for b in [0.05,0.2,0.5,1,2]:
        gl = GL(m,a,b); t=time.perf_counter()
        Wh,_ = gl.solve(S,None,1500)
        aps = average_precision_score((W[iu]>0).astype(int), Wh[iu])
        print(f"a={a} b={b} APS={aps:.3f} nnz={int((Wh[iu]>1e-4).sum())} true_nnz={int((W[iu]>0).sum())} t={time.perf_counter()-t:.2f}s")
