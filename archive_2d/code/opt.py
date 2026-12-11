"""Optimal 2-D arrays: N elements in a disk, minimise smooth-max PSL over steering up to asin(UMAX),
then estimate the ensemble statistics (PSL, density(r), g(r), S(k)). Usage: python opt.py M
ponytail: random start + L-BFGS gives local optima (not exact Gibbs samples); upgrade: Langevin on exp(-beta*J)."""
import numpy as np, sys
from scipy.optimize import minimize
N,DBAR,UMAX,M=61,0.6,0.9,int(sys.argv[1]) if len(sys.argv)>1 else 100
assert M>1
rho=1/DBAR**2; s=1/np.sqrt(np.pi*rho); a=s*np.sqrt(N); r0=.61/a; K=1+UMAX
iu=np.triu_indices(N,1)
def grid(D):
    g=np.arange(-K,K+D,D); U,V=np.meshgrid(g,g); U,V=U.ravel(),V.ravel(); q=np.hypot(U,V)
    m=(q>r0)&(q<=K)&((V>0)|((V==0)&(U>0))); return 2*np.pi*np.c_[U[m],V[m]]
Q,QF=grid(1/(6*a)),grid(1/(16*a))
def f(z,t,dmin):
    p=z.reshape(N,2); E=np.exp(1j*(Q@p.T)); A=E.sum(1)/N; P=abs(A)**2
    mx=P.max(); w=np.exp(t*(P-mx)/mx); L=mx+mx/t*np.log(w.sum()); w/=w.sum()
    G=2*np.real((w*A.conj())[:,None]*1j*E/N).T@Q
    d=p[iu[0]]-p[iu[1]]; r=np.hypot(*d.T); o=np.maximum(0,dmin-r); L+=(o**2).sum()
    h=(-2*o/np.maximum(r,1e-9))[:,None]*d; np.add.at(G,iu[0],h); np.add.at(G,iu[1],-h)
    R=np.hypot(*p.T); o=np.maximum(0,R-a); L+=(o**2).sum(); G+=(2*o/np.maximum(R,1e-9))[:,None]*p
    return L,G.ravel()
def start(rng): r=a*np.sqrt(rng.random(N)); t=2*np.pi*rng.random(N); return np.c_[r*np.cos(t),r*np.sin(t)]
def ginibre(rng):
    ev=np.linalg.eigvals((rng.standard_normal((N,N))+1j*rng.standard_normal((N,N)))/np.sqrt(2))*s
    return np.c_[ev.real,ev.imag]
def optimize(rng,dmin):
    z=start(rng).ravel()
    for t in (10,30,100): z=minimize(f,z,args=(t,dmin),jac=True,method='L-BFGS-B',options={'maxiter':250}).x
    return z.reshape(N,2)
psl=lambda p:10*np.log10((abs(np.exp(1j*(QF@p.T)).sum(1)/N)**2).max())
def stats(name,X):
    rng=np.random.default_rng(1); X=np.array(X); v=np.array([psl(p) for p in X])
    R=np.minimum(np.hypot(X[...,0],X[...,1]).ravel(),a)
    dens=np.histogram((R/a)**2,bins=5,range=(0,1))[0]/len(X)/(N/5)   # equal-area rings, 1 = uniform
    eb=np.arange(0,2.01,.2)
    def hist(A,B,same):
        d=np.hypot(*(A[:,None]-B[None]).transpose(2,0,1)); d=d[iu] if same else d.ravel()
        return np.histogram(d/DBAR,eb)[0]/d.size
    g=sum(hist(p,p,True) for p in X)/sum(hist(X[i],X[j],False) for i,j in zip(range(len(X)),np.roll(range(len(X)),1)))
    k=np.array([.3,.6,.9,1.2,1.5,1.9,2.3]); th=np.linspace(0,np.pi,36,endpoint=False)
    kv=2*np.pi*(k[:,None,None]*np.c_[np.cos(th),np.sin(th)][None]).reshape(-1,2)
    F=np.array([np.exp(1j*(kv@p.T)).sum(1) for p in X]); S=(F.var(0,ddof=1)/N).reshape(len(k),-1).mean(1)
    mp=[np.hypot(*(p[iu[0]]-p[iu[1]]).T).min() for p in X]
    print(f"\n== {name} (M={len(X)})\nPSL dB mean {v.mean():.2f} std {v.std():.2f} best {v.min():.2f} | min pair {np.mean(mp):.2f} lambda")
    print("density, 5 equal-area rings:",dens.round(2))
    print("g(r/dbar) bins 0.2:",g.round(2))
    print("S at |q|=",k,":",S.round(3),flush=True)
for name,dmin in (('optimised dmin=0.5',.5),('optimised dmin=0',0.)):
    rng=np.random.default_rng(3); X=[optimize(rng,dmin) for _ in range(M)]
    np.save(f"results/opt_dmin{dmin}.npy",X); stats(name,X)
rng=np.random.default_rng(3); stats('Ginibre',[ginibre(rng) for _ in range(M)])
