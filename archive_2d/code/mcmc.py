"""Finite-temperature "electrons": exact Metropolis sampling of exp(-beta*H), H = (M/2)*mean_{|q|<K} |A_q|^2/N,
M = number of independent Fourier modes, hard disk of radius a, optional min spacing. PSL is never looked at.
Compared with Poisson, Ginibre and the optimised array. Run from project root:  python code/mcmc.py
ponytail: flat weight, fixed 200 sweeps, no autocorrelation check; upgrade: learned weight, longer chains."""
import numpy as np
src=open('code/opt.py').read().split("for name,dmin in")[0]; exec(src.replace("int(sys.argv[1]) if len(sys.argv)>1 else 100","30"))
gr=open('code/grating.py').read()
D=1/(10*a); t=np.arange(-4,4+D,D); U,V=np.meshgrid(t,t); q=np.hypot(U,V)
m=(q>r0)&(q<=4)&((V>0)|((V==0)&(U>0))); U,V,q=U[m],V[m],q[m]; KC=(1.9,2.0,2.5,3.0,4.0)
exec(gr[gr.index("def levels"):gr.index("d=np.sqrt(2")])
def sample(rng,beta,Kw,dmin=.5,sweeps=200):
    h=1/(4*a); g=np.arange(-Kw,Kw+h,h); X,Y=np.meshgrid(g,g); R=np.hypot(X,Y); mm=(R>r0)&(R<=Kw)&((Y>0)|((Y==0)&(X>0)))
    Qm=2*np.pi*np.c_[X[mm],Y[mm]]; c=beta*(np.pi*Kw**2*np.pi*a**2/2)/len(Qm)/N
    while True:   # random sequential start respecting dmin
        p=start(rng)[:1]
        for _ in range(20000):
            x=start(rng)[0]
            if np.hypot(*(p-x).T).min()>=dmin: p=np.vstack([p,x])
            if len(p)==N: break
        if len(p)==N: break
    E=np.exp(1j*(Qm@p.T)); A=E.sum(1); H=c*np.vdot(A,A).real; step=.4
    for s in range(sweeps):
        acc=0
        for i in rng.permutation(N):
            x=p[i]+step*rng.standard_normal(2) if rng.random()<.8 else start(rng)[0]
            if x@x>a*a: continue
            d=np.hypot(*(p-x).T); d[i]=np.inf
            if d.min()<dmin: continue
            e=np.exp(1j*(Qm@x)); B=A-E[:,i]+e; Hn=c*np.vdot(B,B).real
            if rng.random()<np.exp(min(0,H-Hn)): p[i],E[:,i],A,H=x,e,B,Hn; acc+=1
        if s<sweeps//2: step*=1.1 if acc>.35*N else .9
    return p
def run(name,X):
    L=levels(X); print(f"{name:28s}"+' '.join(f"{x:6.1f}" for x in L.mean(0))+f" | best@3 {L[:,3].min():6.1f} | P(>-6dB) {np.mean(L[:,-1]>-6):.2f}",flush=True)
    return X
rng=np.random.default_rng(7); n=30
print(f"{'mean peak dB, |q|<=Kc':28s}"+' '.join(f"{x:6.1f}" for x in KC))
run('Poisson',[start(rng) for _ in range(n)])
run('Poisson + dmin',[sample(rng,0,1.9,sweeps=20) for _ in range(n)])
run('Ginibre',[ginibre(rng) for _ in range(n)])
run('optimised K=3',np.load('results/opt_K3.0.npy'))
for Kw in (1.9,3.0):
    for beta in (.3,1,3,10):
        X=run(f'MC K={Kw} beta={beta}',[sample(rng,beta,Kw) for _ in range(n)]); np.save(f'results/mc_K{Kw}_b{beta}.npy',X)
