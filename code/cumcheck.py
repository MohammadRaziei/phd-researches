"""Does S alone, or S + kurtosis profile, explain the PSL change caused by the distance-coincidence penalty? (first-null PSL)"""
import numpy as np,pickle
from gh import *
N=31;L=30.
st=pickle.load(open('store31b.pkl','rb'));rng=np.random.default_rng(1)
def profile(X,u0):
    P,d,psl=pattern_stats(X,N,L,[u0])[u0];m=P.mean(0);return d,m,(P**2).mean(0)/m**2,psl
def pred(d,m,r,use_r,T=20000):
    nb=int(2*L);idx=np.unique(np.searchsorted(d,np.linspace(d.min(),d.max(),nb)).clip(0,len(d)-1))
    mm=m[idx];k=np.full(len(idx),1.0) if not use_r else 1/np.clip(r[idx]-1,.02,1)
    G=rng.gamma(shape=k[None,:],scale=1/k[None,:],size=(T,len(idx)));return np.mean(10*np.log10((mm[None,:]*G).max(1)/N))
for u0 in (0,.707):
    d0,m0,r0,p0=profile(st[(0.1,0,1)],u0)
    for key in [(0.1,.1,1),(0.1,.25,1),(0.1,.5,1),(0.2,.5,1)]:
        d1,m1,r1,p1=profile(st[key],u0)
        print(f"u0={u0:5.3f} eps={key[0]} g={key[1]:4.2f}: measured dPSL={p1.mean()-p0.mean():6.2f} | S only={pred(d1,m1,r1,False)-pred(d0,m0,r0,False):6.2f} | S+kurtosis={pred(d1,m1,r1,True)-pred(d0,m0,r0,True):6.2f}")
