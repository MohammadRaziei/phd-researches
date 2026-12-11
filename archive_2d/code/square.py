"""Same MIMO test with a square aperture, N=64. All layouts fill the same square. Run from project root."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import j1,jv
src=open('code/mimo.py').read(); g={}
exec(src.split("d=np.sqrt(2/(np.sqrt(3)/.36))")[0],g)
N=64; h=.3*8; c=g['c']; iu=np.triu_indices(N,1)          # half side: 8 cells of 0.6 lambda
def relax(rng,dmin=.5):
    def f(z):
        p=z.reshape(N,2); d=p[iu[0]]-p[iu[1]]; r=np.maximum(np.hypot(*d.T),1e-6)
        phi=2*j1(c*r)/(c*r); dphi=-2*jv(2,c*r)/r; o=np.maximum(0,dmin-r)
        w=(2*phi*dphi-200*o)/r; G=np.zeros_like(p); np.add.at(G,iu[0],w[:,None]*d); np.add.at(G,iu[1],-w[:,None]*d)
        return (phi**2).sum()+100*(o**2).sum(),G.ravel()
    return minimize(f,rng.uniform(-h,h,2*N),jac=True,method='L-BFGS-B',bounds=[(-h,h)]*(2*N),options={'maxiter':500}).x.reshape(N,2)
rng=np.random.default_rng(21); t=.6*(np.arange(8)-3.5); grid=np.array([(x,y) for x in t for y in t])
sets={'Poisson':[rng.uniform(-h,h,(N,2)) for _ in range(30)],'square grid 8x8':[grid],'pair-force':[relax(rng) for _ in range(30)]}
sets={k:[p*h/abs(p).max() for p in X] for k,X in sets.items()}
g['N']=N
for R,tag in ((.9,'design frequency'),(1.35,'1.5x frequency')):
    g['R']=R
    for K in (8,20):
        print(f"\n== square, {tag}, K={K}\n{'array':18s} MRT mean  MRT 5%   ZF mean  ZF 5%")
        for name,X in sets.items():
            o=g['rates'](X,K); print(f"{name:18s}"+''.join(f"{o[m].mean():8.2f}{np.percentile(o[m],5):8.2f} " for m in ('MRT','ZF')),flush=True)
