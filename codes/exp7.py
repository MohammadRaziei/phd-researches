"""exp7: SPARK-graphs vs batch K-graphs at larger m (SNR calibrated so that the oracle CAR stays ~0.94).
Usage: python3 exp7.py TAG M SNR_DB N S0 S1 [INIT_ITERS=300] > exp7_TAG.log   (INIT_ITERS: solver iterations of the initial graphs; 300 is enough up to m=90, use 1500 at m=120)
Methods: batch_t4 | prune | sub5 | warm5 (p=5%, r=1) | warm2_r3 | warm5_r3 | warm10 (p=10%, r=1)"""
import numpy as np, sys, time
from kg import *; from fast import *; from exp_common import emit
tag, m, snr, N, s0, s1 = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]); K = 5
n0 = max(100, 3 * m); INIT = int(sys.argv[7]) if len(sys.argv) > 7 else 300
ev = lambda X,y,Ws,r,g: {k:float(v) for k,v in evaluate(X,y,Ws,r,g).items()}
def assign_pass(X, res, gl):
    Ws,_ = graphs_from(res, gl); M=[(lap_from(W)/np.trace(lap_from(W))).astype(np.float32) for W in Ws]
    t=time.perf_counter(); assign_costs(X,M,[1.0]*len(M)); return time.perf_counter()-t
def warm(X, K, S0, Xs, R, seed, m, n0):
    g=GL(m,5,5); t0=time.perf_counter(); best=None
    for j in range(R):
        S0j = S0 if j==0 else init_stats(X,K,n0,np.random.default_rng(10_000*seed+j))
        rs=kgraphs_batch(Xs,K,g,S0j,max_epochs=60,init_iters=INIT); sc=cheap_obj(Xs,rs,g) if R>1 else 0.0
        if best is None or sc<best[0]: best=(sc,rs)
    r=kgraphs_prune(X,K,g,S0,max_epochs=60,init=graphs_from(best[1],g)); return r,g,time.perf_counter()-t0
for seed in range(s0, s1):
    rng=np.random.default_rng(seed); Ws=[make_graph(m,rng) for _ in range(K)]; X,y=gen_data(Ws,N,snr,rng); S0=init_stats(X,K,n0,rng)
    out=dict(tag=tag, m=m, snr=snr, N=N, seed=seed, oracle=float(oracle_car(X,y,Ws)))
    g=GL(m,5,5); r=kgraphs_batch(X,K,g,S0,max_epochs=60,init_iters=INIT); out["batch_t4"]=dict(time=r['time'],epochs=r['epochs'],**ev(X,y,Ws,r,g))
    g=GL(m,5,5); r=kgraphs_prune(X,K,g,S0,max_epochs=60,init_iters=INIT); out["prune"]=dict(time=r['time'],epochs=r['epochs'],**ev(X,y,Ws,r,g))
    for name,p in (("sub5",5),("sub10",10)):
        Xs=X[np.random.default_rng(seed+7).permutation(N)[:N*p//100]]
        g=GL(m,5,5); r=kgraphs_batch(Xs,K,g,S0,max_epochs=60,init_iters=INIT); out[name]=dict(time=r['time']+assign_pass(X,r,g),epochs=r['epochs'],**ev(X,y,Ws,r,g))
    for name,p,R in (("warm5",5,1),("warm10",10,1),("warm2_r3",2,3),("warm5_r3",5,3)):
        Xs=X[np.random.default_rng(seed+7).permutation(N)[:N*p//100]]; r,g,t=warm(X,K,S0,Xs,R,seed,m,n0)
        out[name]=dict(time=t,epochs=r['epochs'],**ev(X,y,Ws,r,g))
    emit(**out)
