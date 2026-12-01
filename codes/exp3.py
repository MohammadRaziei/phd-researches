import numpy as np, json
from kg import *
def emit(**kw): print(json.dumps(kw), flush=True)
m,K,N,snr=30,5,1000000,15
for s in range(6):
    seed=100+s
    rng=np.random.default_rng(seed)
    Ws=[make_graph(m,rng) for _ in range(K)]
    X,y=gen_data(Ws,N,snr,rng)
    S0=init_stats(X,K,100,rng)
    for R in [2,6,12,24]:
        gl=GL(m,5,5); ro=egraphs(X,K,gl,S0,100,T=3,B=4096,alpha0=0.15,R=R,seed=seed)
        eo=evaluate(X,y,Ws,ro,gl)
        emit(exp="E3",seed=seed,R=R,updates=(3*(N//4096))//R,time=ro['time'],t_gl=ro['t_gl'],**{k:float(v) for k,v in eo.items()})
print("DONE",flush=True)
