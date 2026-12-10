import numpy as np, time, sys
rng=np.random.default_rng(2024)
N=31;L=30.;dmin=.5;eps=.04;S=1000;thin=8;burn=2500;step=.5
iu=np.triu_indices(N,1)
def E(x):
    D=np.sort(np.abs(x[:,None]-x[None,:])[iu]);return int((np.searchsorted(D,D+eps)-np.arange(len(D))-1).sum())
def chain(g):
    x=np.arange(N)*L/(N-1);e=E(x);out=[];es=[]
    for sw in range(burn+S*thin):
        for _ in range(N-2):
            i=rng.integers(1,N-1);xn=x[i]+step*(2*rng.random()-1)
            if xn<=0 or xn>=L or np.min(np.abs(np.delete(x,i)-xn))<dmin: continue
            y=x.copy();y[i]=xn;en=E(y)
            if g==0 or np.log(rng.random())<-g*(en-e): x=y;e=en
        if sw>=burn and (sw-burn)%thin==0: out.append(np.sort(x));es.append(e)
    return out,np.mean(es)
u=np.linspace(-1,1,16*int(2*L)+1)
def stats(X,u0):
    d=u-u0;mask=abs(d)>2/L;K=2*np.pi*d
    P=np.array([abs(np.exp(1j*K[:,None]*x[None,:]).sum(1))**2/N for x in X])[:,mask]
    psl=10*np.log10(P.max(1)/N);m=P.mean(0);r=((P**2).mean(0)/m**2)
    far=abs(d[mask])>=.25
    return psl.mean(),psl.std(),np.percentile(psl,95),r[far].mean(),r[~far].mean(),10*np.log10(m[far].mean()/N)
print(f"{'gamma':>6s} {'<E>':>6s} | u0   PSLmean  std   p95   kurt-far kurt-near floor-far")
for g in (0,.3,1,3):
    t=time.time();X,em=chain(g)
    for u0 in (0,.707):
        s=stats(X,u0);print(f"{g:6.2f} {em:6.0f} | {u0:4.2f} {s[0]:7.2f} {s[1]:5.2f} {s[2]:6.2f} {s[3]:7.3f} {s[4]:8.3f} {s[5]:8.2f}",flush=True)
    print(f"   ({time.time()-t:.0f}s)",flush=True)
