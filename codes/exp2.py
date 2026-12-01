import numpy as np, json, sys, time
from kg import *

def data(m,K,N,snr,seed):
    rng = np.random.default_rng(seed)
    Ws = [make_graph(m, rng) for _ in range(K)]
    X,y = gen_data(Ws,N,snr,rng)
    return rng,Ws,X,y

def emit(**kw): print(json.dumps(kw), flush=True)

# ---- E0: oracle ceilings
for tag,(m,K,N,snr) in dict(A1=(30,5,100000,15), B_hard=(30,8,200000,10)).items():
    for s in range(5):
        rng,Ws,X,y = data(m,K,N,snr,500+s)
        oc = oracle_car(X,y,Ws)
        # graphs learned from the TRUE labels, then assign
        gl = GL(m,5,5); Sk=[(X[y==k].T.astype(np.float64)@X[y==k].astype(np.float64))/(y==k).sum() for k in range(K)]
        Wl=[gl.solve(S,None,600)[0] for S in Sk]
        Ls=[lap_from(W).astype(np.float32) for W in Wl]
        a=assign_costs(X,Ls,[np.trace(L) for L in Ls]).argmin(1)
        emit(exp="E0", tag=tag, seed=500+s, oracle_true_L=oc, oracle_learned_L=float((a==y).mean()))

# ---- E1: more seeds, batch vs online
def pair(tag,m,K,N,snr,seed,**kw):
    rng,Ws,X,y = data(m,K,N,snr,seed)
    S0 = init_stats(X,K,100,rng)
    gl=GL(m,5,5); rb=kgraphs_batch(X,K,gl,S0,max_epochs=60); eb=evaluate(X,y,Ws,rb,gl)
    gl2=GL(m,5,5); ro=egraphs(X,K,gl2,S0,100,T=3,B=4096,alpha0=0.15,seed=seed); eo=evaluate(X,y,Ws,ro,gl2)
    emit(exp="E1", tag=tag, seed=seed, batch=dict(epochs=rb['epochs'],time=rb['time'],**{k:float(v) for k,v in eb.items()}),
         online=dict(time=ro['time'],t_gl=ro['t_gl'],**{k:float(v) for k,v in eo.items()}))
for s in range(10): pair("A1",30,5,100000,15,100+s)
for s in range(10): pair("B_hard",30,8,200000,10,100+s)
for s in range(6):  pair("A2",30,5,1000000,15,100+s)

# ---- E2: ablations on the hard setting
variants = {
 "full": {},
 "no_revive": dict(revive=False),
 "final_ema": dict(finalize='ema'),
 "R8": dict(R=8),
 "R32": dict(R=32),
 "B1024": dict(B=1024),
 "soft5": dict(soft=5.0),
 "soft20": dict(soft=20.0),
}
for s in range(10):
    rng,Ws,X,y = data(30,8,200000,10,300+s)
    S0 = init_stats(X,8,100,rng)
    for name,kw in variants.items():
        base = dict(T=3,B=4096,alpha0=0.15,seed=s); base.update(kw)
        gl2=GL(30,5,5); ro=egraphs(X,8,gl2,S0,100,**base); eo=evaluate(X,y,Ws,ro,gl2)
        emit(exp="E2", variant=name, seed=300+s, time=ro['time'], t_gl=ro['t_gl'], **{k:float(v) for k,v in eo.items()})
print("DONE", flush=True)
