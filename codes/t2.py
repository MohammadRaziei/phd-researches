import numpy as np, time
from kg import *
rng = np.random.default_rng(1)
m=30
W = make_graph(m, rng)
X,_ = gen_data([W], 5000, 15, rng, np.float64)
S = X.T@X/len(X)
iu = np.triu_indices(m,1)
for a in [5,10,20,40]:
    for b in [2,5,10,20]:
        gl = GL(m,a,b)
        res=[]
        for it in [100,500,3000]:
            Wh,_ = gl.solve(S,None,it)
            res.append(round(average_precision_score((W[iu]>0).astype(int), Wh[iu]),3))
        print(a,b,res, "nnz",int((Wh[iu]>1e-3).sum()))
