import numpy as np,time
from gh import *
N=101;L=100.;dmin=.5;eps=.1;U0=(0,.5,.707,.9)
print("N=101 L=100 eps=0.1, PSL (first-null main lobe), 2 seeds averaged: u0=0,.5,.707,.9 | worst | kurt-far | <E> | acc | ESS")
ch=make_chain(N,L,dmin,eps)
for g in (.08,.12,.2):
    R=[];ks=[];Es=[];ac=[];es=[];t=time.time()
    for s in (1,2):
        X,em,a=ch(g,1200,300,6,seed=s*31+int(g*100))
        st=pattern_stats(X,N,L,U0,ov=8);P,d,_=st[.707];m=P.mean(0);ks.append(((P**2).mean(0)/m**2)[abs(d)>=.25].mean())
        R.append([st[u][2].mean() for u in U0]);Es.append(em);ac.append(a);es.append(np.mean([ess(st[u][2]) for u in U0]))
    mu=np.mean(R,0);print(f"g={g:4.2f}: "+" ".join(f"{v:6.2f}" for v in mu)+f" | {mu.max():6.2f} | {np.mean(ks):4.2f} | {np.mean(Es):7.0f} | {np.mean(ac):.2f} | {np.mean(es):4.0f} ({time.time()-t:.0f}s)",flush=True)
