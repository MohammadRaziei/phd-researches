"""Inverse design of the pair force: find radial weights w(|q|) such that random points relaxed under
E = sum_q w(|q|) |sum_n exp(i 2 pi q.x_n)|^2 / N reproduce the structure factor of the optimised K=3 ensemble.
The generator never looks at PSL. Run from project root:  python code/learn_force.py [iterations]
ponytail: zero-temperature relaxation, second moments only; upgrade: Langevin sampling / four-point terms."""
import numpy as np, sys, os
from scipy.optimize import minimize
IT=int(sys.argv[1]) if len(sys.argv)>1 else 15
src=open('code/opt.py').read().split("for name,dmin in")[0]; sys.argv=['x','60']; exec(src)
D=1/(4*a); t=np.arange(-4,4+D,D); U,V=np.meshgrid(t,t); q=np.hypot(U,V)
m=(q>r0)&(q<=4)&((V>0)|((V==0)&(U>0))); Qw=2*np.pi*np.c_[U[m],V[m]]; B=np.minimum((q[m]/.2).astype(int),19)
cnt=np.maximum(np.bincount(B,minlength=20),1)
def sfac(X): F=np.array([np.exp(1j*(Qw@p.T)).sum(1) for p in X]); return np.bincount(B,F.var(0,ddof=1)/N,20)/cnt
def relax(rng,w,dmin=.5):
    wq=w[B]/cnt[B].mean()
    def f(z):
        p=z.reshape(N,2); E=np.exp(1j*(Qw@p.T)); A=E.sum(1)
        L=(wq*abs(A)**2).sum()/N; G=2*np.real((wq*A.conj())[:,None]*1j*E).T@Qw/N
        d=p[iu[0]]-p[iu[1]]; r=np.hypot(*d.T); o=np.maximum(0,dmin-r); L+=100*(o**2).sum()
        h=(-200*o/np.maximum(r,1e-9))[:,None]*d; np.add.at(G,iu[0],h); np.add.at(G,iu[1],-h)
        R=np.hypot(*p.T); o=np.maximum(0,R-a); L+=100*(o**2).sum(); G+=(200*o/np.maximum(R,1e-9))[:,None]*p
        return L,G.ravel()
    return minimize(f,start(rng).ravel(),jac=True,method='L-BFGS-B',options={'maxiter':250}).x.reshape(N,2)
T=sfac(np.load('results/opt_K3.0.npy'))
if __name__=='__main__':
    w=np.load('results/force_w.npy') if os.path.exists('results/force_w.npy') else np.where(np.arange(20)<15,1.,0.)
    for i in range(IT):
        rng=np.random.default_rng(100+i); S=sfac([relax(rng,w) for _ in range(8)])
        w=np.maximum(0,w+.7*np.clip(S-T,-1,1)); np.save('results/force_w.npy',w)
        print(i,'max|S-S*| %.2f mean %.3f'%(abs(S-T).max(),abs(S-T).mean()),flush=True)
    print('target',T.round(2),'\ngot   ',S.round(2),'\nw     ',w.round(2))
