import numpy as np,time,pickle
from gh import *
N=31;L=30.;dmin=.5;U0=(0,.5,.707,.9);seeds=(1,2,3)
print("N=31 L=30, PSL (first-null main lobe), mean of 3 seeds at u0=0,.5,.707,.9 | worst | std@.707 | kurt-far | <E> | acc | ESS | seed spread@.707")
store={}
for eps,g in [(0.1,0),(0.1,.1),(0.1,.25),(0.1,.5),(0.2,.25),(0.2,.5)]:
    ch=make_chain(N,L,dmin,eps);R=[];Es=[];acc=[];es=[];ks=[];sd=[];t=time.time()
    for s in seeds:
        X,em,a=ch(g,3000,600,8,seed=s*17+int(g*100)+int(eps*100));store[(eps,g,s)]=X
        st=pattern_stats(X,N,L,U0);psl={u0:v[2] for u0,v in st.items()}
        P,d,_=st[.707];m=P.mean(0);ks.append(((P**2).mean(0)/m**2)[abs(d)>=.25].mean())
        R.append([psl[u].mean() for u in U0]);Es.append(em);acc.append(a);es.append(np.mean([ess(psl[u]) for u in U0]));sd.append(psl[.707].std())
    R=np.array(R);mu=R.mean(0)
    print(f"eps={eps:3.1f} g={g:4.2f}: "+" ".join(f"{v:6.2f}" for v in mu)+f" | {mu.max():6.2f} | {np.mean(sd):4.2f} | {np.mean(ks):4.2f} | {np.mean(Es):6.0f} | {np.mean(acc):.2f} | {np.mean(es):4.0f} | {R[:,2].std():.2f} ({time.time()-t:.0f}s)",flush=True)
pickle.dump(store,open('store31b.pkl','wb'))
