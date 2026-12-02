"""exp5: exact pruning, subsample warm start (+ refinement on all data with pruning), and restarts on the subsample.
Usage: python3 exp5.py TAG SEED_START SEED_END
Methods: batch_t4 | prune (exact) | sub5 (baseline) | warm5 (5% batch, then pruned full refinement) | warm5_r3 (3 starts on 5%, best by cheap_obj, refine)"""
import numpy as np, sys, time
from kg import *; from fast import *; from exp_common import data, emit
CFG = dict(A1=(30,5,100000,15), B=(30,8,200000,10), A2=(30,5,1000000,15))
tag, s0, s1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); m,K,N,snr = CFG[tag]
ev = lambda X,y,Ws,r,g: {k:float(v) for k,v in evaluate(X,y,Ws,r,g).items()}
def final_assign_time(X, res, gl):
    Ws,_ = graphs_from(res, gl); M=[lap_from(W)/np.trace(lap_from(W)) for W in Ws]
    t=time.perf_counter(); assign_costs(X,[x.astype(np.float32) for x in M],[1.0]*len(M)); return time.perf_counter()-t
for seed in range(s0, s1):
    rng,Ws,X,y = data(m,K,N,snr,seed); S0 = init_stats(X,K,100,rng); out = dict(tag=tag, seed=seed)
    g=GL(m,5,5); r=kgraphs_batch(X,K,g,S0,max_epochs=60); out["batch_t4"]=dict(time=r['time'],epochs=r['epochs'],**ev(X,y,Ws,r,g))
    g=GL(m,5,5); r=kgraphs_prune(X,K,g,S0,max_epochs=60); out["prune"]=dict(time=r['time'],epochs=r['epochs'],surv=r['surv'],**ev(X,y,Ws,r,g))
    idx=np.random.default_rng(seed+7).permutation(N)[:N//20]; Xs=X[idx]
    g=GL(m,5,5); r=kgraphs_batch(Xs,K,g,S0,max_epochs=60); out["sub5"]=dict(time=r['time']+final_assign_time(X,r,g),epochs=r['epochs'],**ev(X,y,Ws,r,g))
    # warm start: subsample run, then exact pruned refinement on all data
    g=GL(m,5,5); t0=time.perf_counter(); rs=kgraphs_batch(Xs,K,g,S0,max_epochs=60); ini=graphs_from(rs,g)
    r=kgraphs_prune(X,K,g,S0,max_epochs=60,init=ini); out["warm5"]=dict(time=time.perf_counter()-t0,epochs_sub=rs['epochs'],epochs=r['epochs'],surv=r['surv'],**ev(X,y,Ws,r,g))
    # warm start with 3 starts on the subsample, selected by the label-free objective
    g=GL(m,5,5); t0=time.perf_counter(); best=None
    for j in range(3):
        S0j = S0 if j==0 else init_stats(X,K,100,np.random.default_rng(10_000*seed+j))
        rs=kgraphs_batch(Xs,K,g,S0j,max_epochs=60); sc=cheap_obj(Xs,rs,g)
        if best is None or sc<best[0]: best=(sc,rs)
    ini=graphs_from(best[1],g); r=kgraphs_prune(X,K,g,S0,max_epochs=60,init=ini)
    out["warm5_r3"]=dict(time=time.perf_counter()-t0,epochs=r['epochs'],surv=r['surv'],**ev(X,y,Ws,r,g))
    emit(**out)
