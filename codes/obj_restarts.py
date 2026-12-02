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
    for s in range(10):
        seed=100+s
        rng,Ws,X,y=data(m,K,N,snr,seed)
        sub=X[np.random.default_rng(seed).permutation(N)[:20000]]
        S0=init_stats(X,K,100,rng)                       # same init as earlier experiments
        g=GL(m,5,5); rb=kgraphs_batch(X,K,g,S0,max_epochs=60); ob,cb=full_eval(X,y,rb,g,K)
        # best-of-r e-graphs; selection cost is included in the timing
        t0=time.perf_counter(); best=None
        for j in range(R_RESTARTS):
            r2=np.random.default_rng(10_000*seed+j)
            S0j=S0 if j==0 else init_stats(X,K,100,r2)
            g2=GL(m,5,5); ro=egraphs(X,K,g2,S0j,100,T=3,B=4096,alpha0=0.15,seed=seed+j)
            sc=cheap_obj(sub,ro,g2,K)
            if best is None or sc<best[0]: best=(sc,ro,g2)
        t_e=time.perf_counter()-t0
        oo,co=full_eval(X,y,best[1],best[2],K)
        # e-graphs single run (first init) for reference
        g3=GL(m,5,5); r1=egraphs(X,K,g3,S0,100,T=3,B=4096,alpha0=0.15,seed=seed); o1,c1=full_eval(X,y,r1,g3,K)
        out.append(dict(tag=tag,seed=seed,t_batch=rb['time'],t_best3=t_e,t_single=r1['time'],obj_batch=ob,car_batch=cb,obj_best3=oo,car_best3=co,obj_single=o1,car_single=c1))
        print(json.dumps(out[-1]),flush=True)
json.dump(out,open('obj_restarts.json','w'))
for tag,orc in [('A1',0.938),('B',0.888)]:
    a=[r for r in out if r['tag']==tag]
    f=lambda k: np.array([r[k] for r in a])
    thr=0.95*orc
    print(f"\n{tag} (10 seeds)")
    for name,(o,c,t) in {'batch K-graphs (1 run)':('obj_batch','car_batch','t_batch'),'e-graphs (1 run)':('obj_single','car_single','t_single'),'e-graphs best-of-3 by objective':('obj_best3','car_best3','t_best3')}.items():
        print(f"  {name:34s} objective {f(o).mean():.4f}  CAR mean {f(c).mean():.3f}  failures {(f(c)<thr).sum()}/10  time median {np.median(f(t)):.2f}s")
