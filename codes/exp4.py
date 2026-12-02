"""exp4: missing baselines + tol sensitivity + more seeds.
Usage: python3 exp4.py TAG SEED_START SEED_END  > exp4_TAG.log
Methods per seed (same data/init as exp2, seeds >=100):
  batch_t4/t3/t2 : batch K-graphs, stop when < 1e-4 / 1e-3 / 1e-2 of labels change
  sub{2,5,10}    : batch K-graphs on a random p% subsample + ONE full assignment pass (timed)
  mb_noema       : mini-batch e-graphs with alpha=1 (no EMA, no decay), no revival
  egraphs        : reference e-graphs (alpha0=0.15, B=4096, T=3, R=2)
"""
import numpy as np, json, sys, time
from kg import *
from exp_common import data, emit

CFG = dict(A1=(30,5,100000,15), B=(30,8,200000,10), A2=(30,5,1000000,15))
tag, s0, s1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m,K,N,snr = CFG[tag]

def ev(X,y,Ws,res,gl):
    return {k:float(v) for k,v in evaluate(X,y,Ws,res,gl).items()}

for seed in range(s0,s1):
    rng,Ws,X,y = data(m,K,N,snr,seed)
    S0 = init_stats(X,K,100,rng)
    out = dict(tag=tag, seed=seed)
    for name,tol in [("batch_t4",1e-4),("batch_t3",1e-3),("batch_t2",1e-2)]:
        gl=GL(m,5,5); r=kgraphs_batch(X,K,gl,S0,max_epochs=60,tol=tol)
        out[name]=dict(time=r['time'],epochs=r['epochs'],**ev(X,y,Ws,r,gl))
    for p in (2,5,10):
        n_s=N*p//100; idx=np.random.default_rng(seed+7).permutation(N)[:n_s]; Xs=X[idx]
        gl=GL(m,5,5); r=kgraphs_batch(Xs,K,gl,S0,max_epochs=60,tol=1e-4)
        Ls=[lap_from(W).astype(np.float32) for W in [gl.solve(S,st,0)[0] for S,st in zip(r['S'],r['states'])]]
        t=time.perf_counter(); assign_costs(X,Ls,[np.trace(L) for L in Ls]); tf=time.perf_counter()-t
        out[f"sub{p}"]=dict(time=r['time']+tf,epochs=r['epochs'],**ev(X,y,Ws,r,gl))
    gl=GL(m,5,5); r=egraphs(X,K,gl,S0,100,T=3,B=4096,alpha0=1.0,eps=1.0,revive=False,seed=seed)
    out["mb_noema"]=dict(time=r['time'],**ev(X,y,Ws,r,gl))
    gl=GL(m,5,5); r=egraphs(X,K,gl,S0,100,T=3,B=4096,alpha0=0.15,seed=seed)
    out["egraphs"]=dict(time=r['time'],**ev(X,y,Ws,r,gl))
    emit(**out)
