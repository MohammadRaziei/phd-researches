import numpy as np, sys, json
from kg import *; from fast import kgraphs_prune; from exp_common import data
tag = sys.argv[1]; s0,s1 = int(sys.argv[2]), int(sys.argv[3])
CFG = dict(A1=(30,5,100000,15), B=(30,8,200000,10), A2=(30,5,1000000,15))
m,K,N,snr = CFG[tag]
for seed in range(s0,s1):
    rng,Ws,X,y = data(m,K,N,snr,seed); S0 = init_stats(X,K,100,rng)
    g=GL(m,5,5); rb=kgraphs_batch(X,K,g,S0,max_epochs=60)
    g2=GL(m,5,5); rp=kgraphs_prune(X,K,g2,S0,max_epochs=60)
    eb=evaluate(X,y,Ws,rb,g); ep=evaluate(X,y,Ws,rp,g2)
    print(json.dumps(dict(seed=seed, same_labels=float((rb['a']==rp['a']).mean()), ep_b=rb['epochs'], ep_p=rp['epochs'],
        t_b=round(rb['time'],2), t_p=round(rp['time'],2), car_b=round(eb['car'],4), car_p=round(ep['car'],4),
        surv=[round(s,3) for s in rp['surv']])), flush=True)
