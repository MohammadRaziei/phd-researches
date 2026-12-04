import numpy as np, sys, json, time
from scipy.optimize import linear_sum_assignment
from kg import *; from init_methods import *
def car(y,a,K):
    C=np.zeros((K,K)); np.add.at(C,(y,a),1); r,c=linear_sum_assignment(-C); return C[r,c].sum()/len(y)
m,snr,N=int(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]); K=5; n0=max(100,3*m); INIT=int(sys.argv[6]) if len(sys.argv)>6 else 300
for seed in range(int(sys.argv[4]),int(sys.argv[5])):
    rng=np.random.default_rng(seed); Ws=[make_graph(m,rng) for _ in range(K)]; X,y=gen_data(Ws,N,snr,rng); orc=oracle_car(X,y,Ws); row={"oracle":round(float(orc),3)}
    for meth in ("random","eigpow","sketch"):
        r2=np.random.default_rng(seed+1)
        if meth=="random": t=time.perf_counter(); S0=init_stats(X,K,n0,r2); ti=time.perf_counter()-t; c0=float("nan")
        else: S0,lab,ti=init_data_driven(X,K,n0,r2,meth); c0=car(y,lab,K)
        g=GL(m,5,5); r=kgraphs_batch(X,K,g,S0,max_epochs=60,init_iters=INIT); e=evaluate(X,y,Ws,r,g)
        row[meth]=dict(init_car=None if np.isnan(c0) else round(float(c0),3), init_s=round(ti,2), epochs=r['epochs'], car=round(float(e['car']),3), t=round(r['time'],1))
    print(seed, json.dumps(row), flush=True)
