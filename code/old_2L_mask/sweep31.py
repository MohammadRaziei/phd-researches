import numpy as np,time,pickle
from gh import *
N=31;L=30.;dmin=.5;U0=(0,.5,.707,.9)
rows=[];store={}
print(f"N={N} L={L}  PSL mean dB at u0=0,.5,.707,.9 | std@.707 | kurt-far@.707 | <E> | acc | ESS@.707")
for eps,g in [(0.04,0),(0.04,.5),(0.04,1),(0.04,2),(0.02,1),(0.1,1),(0.1,.5)]:
    ch=make_chain(N,L,dmin,eps);t=time.time()
    X,em,acc=ch(g,2500,600,8,seed=int(1000*eps)+int(10*g))
    st=pattern_stats(X,N,L,U0);store[(eps,g)]=X
    psl={u0:10*np.log10(P.max(1)/N) for u0,(P,d) in st.items()}
    P,d=st[.707];m=P.mean(0);r=((P**2).mean(0)/m**2)[abs(d)>=.25].mean()
    print(f"eps={eps:4.2f} g={g:3.1f}: "+" ".join(f"{psl[u].mean():6.2f}" for u in U0)+f" | {psl[.707].std():4.2f} | {r:5.2f} | {em:7.0f} | {acc:.2f} | {ess(psl[.707]):4.0f}  ({time.time()-t:.0f}s)",flush=True)
pickle.dump(store,open('store31.pkl','wb'))
