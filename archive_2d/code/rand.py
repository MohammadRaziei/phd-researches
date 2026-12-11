"""Pure random generators (PSL is never optimised), drawn once and frozen:
Ginibre (best of 1 and of 1000) vs "electrons" with the antenna force: random start relaxed under the
pair energy mean |AF(q)|^2 over the steering window. Run from project root.
ponytail: zero-temperature relaxation of one flat-weight potential; upgrade: finite beta / learned weight."""
import numpy as np, sys
from scipy.optimize import minimize
src=open('code/opt.py').read().split("for name,dmin in")[0]; sys.argv=['x','60']; exec(src)
def energy(z,dmin):
    p=z.reshape(N,2); E=np.exp(1j*(Q@p.T)); A=E.sum(1)/N; w=N/len(Q)   # L = mean S(q)
    L=w*(abs(A)**2).sum(); G=2*w*np.real(A.conj()[:,None]*1j*E/N).T@Q
    d=p[iu[0]]-p[iu[1]]; r=np.hypot(*d.T); o=np.maximum(0,dmin-r); L+=10*(o**2).sum()
    h=(-20*o/np.maximum(r,1e-9))[:,None]*d; np.add.at(G,iu[0],h); np.add.at(G,iu[1],-h)
    R=np.hypot(*p.T); o=np.maximum(0,R-a); L+=10*(o**2).sum(); G+=(20*o/np.maximum(R,1e-9))[:,None]*p
    return L,G.ravel()
def electrons(rng,dmin=.5):
    return minimize(energy,start(rng).ravel(),args=(dmin,),jac=True,method='L-BFGS-B',options={'maxiter':500}).x.reshape(N,2)
rng=np.random.default_rng(11)
X=np.array([electrons(rng) for _ in range(60)]); np.save('results/electrons.npy',X); stats('electrons (antenna force)',X)
G=[ginibre(rng) for _ in range(1000)]; v=np.array([psl(p) for p in G])
print(f"\n== Ginibre best of 1000\nPSL dB mean {v.mean():.2f} best {v.min():.2f}")
