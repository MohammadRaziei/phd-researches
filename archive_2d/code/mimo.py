"""Multi-user MIMO test: N=61 planar array, K line-of-sight users, directions uniform in the (u,v) disk radius 0.9.
Per-user rate for conjugate beamforming (MRT) and zero forcing (ZF), equal power, 10 dB post-array SNR.
"pair-force" = random start relaxed under E|AF(u1-u2)|^2 = mean of Phi(r_nm)^2 (Phi: user-distribution transform).
Run from project root: python code/mimo.py
ponytail: isotropic point elements, no coupling, pure LoS; upgrade: element pattern + multipath channel."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import j1,jv
src=open('code/opt.py').read().split("for name,dmin in")[0]; exec(src.replace("int(sys.argv[1]) if len(sys.argv)>1 else 100","30"))
R=.9; c=2*np.pi*R
def relax(rng,dmin=.5):
    def f(z):
        p=z.reshape(N,2); d=p[iu[0]]-p[iu[1]]; r=np.maximum(np.hypot(*d.T),1e-6)
        phi=2*j1(c*r)/(c*r); dphi=-2*jv(2,c*r)/r; o=np.maximum(0,dmin-r)
        L=(phi**2).sum()+100*(o**2).sum(); h=((2*phi*dphi-200*o)/r)[:,None]*d
        G=np.zeros_like(p); np.add.at(G,iu[0],h); np.add.at(G,iu[1],-h)
        Rr=np.hypot(*p.T); o=np.maximum(0,Rr-a); L+=100*(o**2).sum(); G+=(200*o/np.maximum(Rr,1e-9))[:,None]*p
        return L,G.ravel()
    return minimize(f,start(rng).ravel(),jac=True,method='L-BFGS-B',options={'maxiter':500}).x.reshape(N,2)
def rates(X,K,drops=600,snr=10.):
    rng=np.random.default_rng(0); r=R*np.sqrt(rng.random((drops,K))); t=2*np.pi*rng.random((drops,K))
    uv=np.stack([r*np.cos(t),r*np.sin(t)],-1); out={'MRT':[],'ZF':[]}
    for p in X:
        H=np.exp(2j*np.pi*(uv@p.T)).transpose(0,2,1)/np.sqrt(N); G=H.conj().transpose(0,2,1)@H
        I=(abs(G)**2).sum(-1)-1
        out['MRT'].append(np.log2(1+snr/(1+snr*I)))
        out['ZF'].append(np.log2(1+snr/np.maximum(np.linalg.inv(G+1e-12*np.eye(K)).diagonal(0,1,2).real,1)))
    return {k:np.array(v) for k,v in out.items()}
d=np.sqrt(2/(np.sqrt(3)/.36)); i,j=np.mgrid[-4:5,-4:5]; k=(abs(i+j)<=4)
hexa=np.c_[d*(i[k]+j[k]/2),d*np.sqrt(3)/2*j[k]]
rng=np.random.default_rng(21); n=30
sets={'Poisson':[start(rng) for _ in range(n)],'Ginibre':[ginibre(rng) for _ in range(n)],'hex lattice':[hexa],
      'optimised PSL (K=3)':list(np.load('results/opt_K3.0.npy')),'pair-force':[relax(rng) for _ in range(n)]}
np.save('results/pairforce.npy',sets['pair-force'])
# fairness: same N AND same enclosing aperture (outermost element exactly at radius a)
sets={k:[p*a/np.hypot(*p.T).max() for p in X] for k,X in sets.items()}
assert all(len(p)==N and np.hypot(*p.T).max()<=a+1e-9 for X in sets.values() for p in X)
for K in (8,20):
    print(f"\n== K={K} users: per-user rate bit/s/Hz (interference-free = {np.log2(11):.2f})")
    print(f"{'array':22s} MRT mean  MRT 5%   ZF mean  ZF 5%")
    for name,X in sets.items():
        o=rates(X,K)
        print(f"{name:22s}"+''.join(f"{o[m].mean():8.2f}{np.percentile(o[m],5):8.2f} " for m in ('MRT','ZF')),flush=True)

# same arrays at 1.5x frequency (all electrical distances grow): grating-lobe stress test
R=1.35
for K in (8,20):
    print(f"\n== 1.5x frequency, K={K}")
    for name,X in sets.items():
        o=rates(X,K)
        print(f"{name:22s}"+''.join(f"{o[m].mean():8.2f}{np.percentile(o[m],5):8.2f} " for m in ('MRT','ZF')),flush=True)
