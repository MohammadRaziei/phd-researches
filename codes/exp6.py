"""exp6: cost/robustness trade-off of 'restarts on a subsample, then pruned refinement on all data'.
Variants: warm{p}_r{r}: r starts of batch K-graphs on a p% subsample, best by label-free cheap_obj, then exact pruned refinement."""
import numpy as np, sys, time
from kg import *; from fast import *; from exp_common import data, emit
CFG = dict(A1=(30,5,100000,15), B=(30,8,200000,10), A2=(30,5,1000000,15))
tag, s0, s1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); m,K,N,snr = CFG[tag]
ev = lambda X,y,Ws,r,g: {k:float(v) for k,v in evaluate(X,y,Ws,r,g).items()}
VARIANTS = [(2,3),(2,5),(5,3)]
for seed in range(s0, s1):
    rng,Ws,X,y = data(m,K,N,snr,seed); S0 = init_stats(X,K,100,rng); out = dict(tag=tag, seed=seed)
    g=GL(m,5,5); r=kgraphs_batch(X,K,g,S0,max_epochs=60); out["batch_t4"]=dict(time=r['time'],epochs=r['epochs'],**ev(X,y,Ws,r,g))
    for p,R in VARIANTS:
        idx=np.random.default_rng(seed+7).permutation(N)[:N*p//100]; Xs=X[idx]
        g=GL(m,5,5); t0=time.perf_counter(); best=None
        for j in range(R):
            S0j = S0 if j==0 else init_stats(X,K,100,np.random.default_rng(10_000*seed+j))
            rs=kgraphs_batch(Xs,K,g,S0j,max_epochs=60); sc=cheap_obj(Xs,rs,g)
            if best is None or sc<best[0]: best=(sc,rs)
        r=kgraphs_prune(X,K,g,S0,max_epochs=60,init=graphs_from(best[1],g))
        out[f"warm{p}_r{R}"]=dict(time=time.perf_counter()-t0,epochs=r['epochs'],**ev(X,y,Ws,r,g))
    emit(**out)
