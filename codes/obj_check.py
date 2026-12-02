"""Are the OUTPUTS of batch K-graphs and e-graphs the same? Compare final objective (eq. 9 of the K-graphs letter, per sample)
and agreement of the two partitions (Hungarian-matched)."""
import numpy as np, json
from scipy.optimize import linear_sum_assignment
from kg import *

def data(m,K,N,snr,seed):
    rng=np.random.default_rng(seed); Ws=[make_graph(m,rng) for _ in range(K)]
    X,y=gen_data(Ws,N,snr,rng); return rng,Ws,X,y

def final_partition(X,res,gl,K):
    Wl=[gl.solve(res['S'][k],res['states'][k],600)[0] for k in range(K)]
    Ls=[lap_from(W).astype(np.float32) for W in Wl]; trs=[np.trace(L) for L in Ls]
    C=assign_costs(X,Ls,trs); a=C.argmin(1)
    return a, float(C.min(1).mean())   # objective (9) divided by N

for tag,(m,K,N,snr) in dict(A1=(30,5,100000,15), B=(30,8,200000,10)).items():
    rows=[]
    for s in range(10):
        seed=100+s
        rng,Ws,X,y=data(m,K,N,snr,seed); S0=init_stats(X,K,100,rng)
        g1=GL(m,5,5); rb=kgraphs_batch(X,K,g1,S0,max_epochs=60); ab,ob=final_partition(X,rb,g1,K)
        g2=GL(m,5,5); ro=egraphs(X,K,g2,S0,100,T=3,B=4096,alpha0=0.15,seed=seed); ao,oo=final_partition(X,ro,g2,K)
        conf=np.zeros((K,K)); np.add.at(conf,(ab,ao),1); r,c=linear_sum_assignment(-conf)
        agree=conf[r,c].sum()/len(ab)
        # accuracy of each vs truth for reference
        rows.append(dict(seed=seed,obj_batch=ob,obj_online=oo,agree=float(agree)))
    ob=np.array([r['obj_batch'] for r in rows]); oo=np.array([r['obj_online'] for r in rows]); ag=np.array([r['agree'] for r in rows])
    rel=(oo-ob)/ob
    print(f"{tag}: objective/sample batch {ob.mean():.4f}  e-graphs {oo.mean():.4f}  rel.diff mean {100*rel.mean():+.2f}%  (per-seed range {100*rel.min():+.2f}% .. {100*rel.max():+.2f}%), e-graphs lower in {int((oo<ob).sum())}/10")
    print(f"     partition agreement between the two methods: mean {ag.mean():.3f}  min {ag.min():.3f}  max {ag.max():.3f}  identical(>0.999) in {int((ag>0.999).sum())}/10")
    json.dump(rows,open(f'obj_check_{tag}.json','w'))
