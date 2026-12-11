"""Grating-lobe check: peak |AF|^2 (dB, rel. mainlobe) for |q| <= Kc, Kc = (f/f0)(1+sin(steer)), all azimuths.
Then re-design the electron / optimised generators for a wider window K and re-check. Run from project root."""
import numpy as np, sys
base=open('code/opt.py').read().split("for name,dmin in")[0]; el=open('code/rand.py').read()
el=el[el.index("def energy"):el.index("rng=np.random.default_rng(11)")]
def load(umax):
    g={}; sys.argv=['x','60']; exec(base.replace("UMAX,M=61,0.6,0.9,",f"UMAX,M=61,0.6,{umax},")+el,g); return g
g=load(0.9); a,r0,N=g['a'],g['r0'],g['N']
D=1/(10*a); t=np.arange(-4,4+D,D); U,V=np.meshgrid(t,t); q=np.hypot(U,V)
m=(q>r0)&(q<=4)&((V>0)|((V==0)&(U>0))); U,V,q=U[m],V[m],q[m]
KC=(1.9,2.0,2.5,3.0,4.0)
def levels(X):
    out=[]
    for p in X:
        ex=lambda c,v: np.exp(2j*np.pi*np.outer(v,p[:,c]))
        P=abs((ex(0,t)@ex(1,t).T)[np.searchsorted(t,U),np.searchsorted(t,V)]/N)**2
        out.append([10*np.log10(P[q<=k].max()) for k in KC])
    return np.array(out)
def show(name,X):
    L=levels(X); print(f"{name:30s} mean "+' '.join(f"{x:6.1f}" for x in L.mean(0))+f" | P(peak>-6dB, |q|<=4)={np.mean(L[:,-1]>-6):.2f}",flush=True)
d=np.sqrt(2/(np.sqrt(3)/.36)); i,j=np.mgrid[-4:5,-4:5]; k=(abs(i+j)<=4)
hexa=np.c_[d*(i[k]+j[k]/2),d*np.sqrt(3)/2*j[k]]; assert len(hexa)==N
rng=np.random.default_rng(5)
print(f"{'Kc':30s}      "+' '.join(f"{x:6.1f}" for x in KC))
show('hex lattice',[hexa])
show('Ginibre',[g['ginibre'](rng) for _ in range(60)])
show('electrons K=1.9',np.load('results/electrons.npy'))
show('optimised K=1.9',np.load('results/opt_dmin0.5.npy'))
for K in (2.5,3.0):
    h=load(K-1)
    show(f'electrons K={K}',[h['electrons'](rng) for _ in range(30)])
    X=[h['optimize'](rng,.5) for _ in range(10)]; np.save(f'results/opt_K{K}.npy',X); show(f'optimised K={K} (M=10)',X)
