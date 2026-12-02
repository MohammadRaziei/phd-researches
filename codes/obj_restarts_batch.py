"""Equal-budget test: single batch K-graphs run vs best-of-r e-graphs restarts selected by (label-free) objective."""
import numpy as np, json, time
from scipy.optimize import linear_sum_assignment
from kg import *

def data(m,K,N,snr,seed):
    rng=np.random.default_rng(seed); Ws=[make_graph(m,rng) for _ in range(K)]
    X,y=gen_data(Ws,N,snr,rng); return rng,Ws,X,y

def full_eval(X,y,res,gl,K):
    Wl=[gl.solve(res['S'][k],res['states'][k],600)[0] for k in range(K)]
    Ls=[lap_from(W).astype(np.float32) for W in Wl]; C=assign_costs(X,Ls,[np.trace(L) for L in Ls]); a=C.argmin(1)
    conf=np.zeros((K,K)); np.add.at(conf,(y,a),1); r,c=linear_sum_assignment(-conf)
    return float(C.min(1).mean()), float(conf[r,c].sum()/len(y))

def cheap_obj(Xsub,res,gl,K):      # label-free selection score, 100 solver steps, 20k-signal subsample
    Ls=[lap_from(gl.solve(res['S'][k],res['states'][k],100)[0]).astype(np.float32) for k in range(K)]
    return float(assign_costs(Xsub,Ls,[np.trace(L) for L in Ls]).min(1).mean())

R_RESTARTS=3
out=[]
for tag,(m,K,N,snr,orc) in dict(A1=(30,5,100000,15,0.938), B=(30,8,200000,10,0.888)).items():
    for s_ in range(10):
        seed=100+s_
        rng,Ws,X,y=data(m,K,N,snr,seed)
        sub=X[np.random.default_rng(seed).permutation(N)[:20000]]
        S0=init_stats(X,K,100,rng)
        t0=time.perf_counter(); best=None
        for j in range(R_RESTARTS):
            r2=np.random.default_rng(10_000*seed+j)
            S0j=S0 if j==0 else init_stats(X,K,100,r2)
            g=GL(m,5,5); rb=kgraphs_batch(X,K,g,S0j,max_epochs=60)
            sc=cheap_obj(sub,rb,g,K)
            if best is None or sc<best[0]: best=(sc,rb,g)
        t_b=time.perf_counter()-t0
        ob,cb=full_eval(X,y,best[1],best[2],K)
        out.append(dict(tag=tag,seed=seed,t_batch3=t_b,obj_batch3=ob,car_batch3=cb)); print(json.dumps(out[-1]),flush=True)
json.dump(out,open('obj_restarts_batch.json','w'))
prev=json.load(open('obj_restarts.json'))
for tag,orc in [('A1',0.938),('B',0.888)]:
    a=[r for r in out if r['tag']==tag]; p=[r for r in prev if r['tag']==tag]
    f=lambda L,k: np.array([r[k] for r in L]); thr=0.95*orc
    print(f"\n{tag}: best-of-3 with the SAME three initialisations")
    print(f"  batch K-graphs   objective {f(a,'obj_batch3').mean():.4f}  CAR {f(a,'car_batch3').mean():.3f}  failures {(f(a,'car_batch3')<thr).sum()}/10  time median {np.median(f(a,'t_batch3')):.2f}s")
    print(f"  e-graphs         objective {f(p,'obj_best3').mean():.4f}  CAR {f(p,'car_best3').mean():.3f}  failures {(f(p,'car_best3')<thr).sum()}/10  time median {np.median(f(p,'t_best3')):.2f}s")
