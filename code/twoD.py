"""2-D arrays (N elements in a disk): Poisson vs hex lattice vs Ginibre vs 2-D one-component plasma (log-gas, beta).
Positions in wavelengths. Main lobe excluded: |(u,v)-(u0,0)| < 0.61/a (Airy first null of the mean pattern). ponytail: fixed N, v0=0 only."""
import numpy as np, sys, time
rng=np.random.default_rng(7)
N=61;dbar=float(sys.argv[1]);M=300;U0=(0,.5,.707,.9)
rho=1/dbar**2;s=1/np.sqrt(np.pi*rho);a=s*np.sqrt(N)
def poisson():
    r=a*np.sqrt(rng.random(N));t=2*np.pi*rng.random(N);return r*np.cos(t),r*np.sin(t)
def hexlat():
    d=np.sqrt(2/(np.sqrt(3)*rho));p=[(d*(i+.5*j),d*np.sqrt(3)/2*j) for i in range(-12,13) for j in range(-12,13)]
    p=np.array(p);p=p[np.argsort(np.hypot(*p.T))[:N]];return p[:,0],p[:,1]
def ginibre():
    n=300;Z=(rng.standard_normal((n,n))+1j*rng.standard_normal((n,n)))/np.sqrt(2);ev=np.linalg.eigvals(Z)   # density 1/pi in |z|<sqrt(n)
    ev=ev[np.argsort(abs(ev))[:N]];return ev.real*s,ev.imag*s
def ocp(beta,S=300,thin=10,burn=3000,step=.5):
    z=np.sqrt(N)*np.sqrt(rng.random(N))*np.exp(2j*np.pi*rng.random(N));out=[]
    def e(i,w):return beta*np.log(abs(np.delete(z,i)-w)).sum()-beta/2*abs(w)**2
    for sw in range(burn+S*thin):
        for _ in range(N):
            i=rng.integers(N);w=z[i]+step*(rng.standard_normal()+1j*rng.standard_normal())
            if np.log(rng.random())<e(i,w)-e(i,z[i]):z[i]=w
        if sw>=burn and (sw-burn)%thin==0:out.append((z.real*s,z.imag*s))
    return out
D=1/(8*a);g=np.arange(-1.3,1.3+D,D);GU,GV=np.meshgrid(g,g);GU,GV=GU.ravel(),GV.ravel()
def psl(x,y,u0):
    m=(GU**2+GV**2<=1);u=GU[m];v=GV[m]
    P=abs(np.exp(2j*np.pi*((u-u0)[:,None]*x[None,:]+v[:,None]*y[None,:])).sum(1))**2/len(x)**2
    far=np.hypot(u-u0,v)>0.61/a;return 10*np.log10(P[far].max())
def minpair(x,y):
    d=np.hypot(x[:,None]-x[None,:],y[:,None]-y[None,:]);return d[np.triu_indices(len(x),1)].min()
sets={'Hex lattice (ref)':[hexlat()],'Poisson':[poisson() for _ in range(M)],'Ginibre eig':[ginibre() for _ in range(M)]}
t=time.time()
for b in (1,2,4,6):sets[f'OCP beta={b}']=ocp(b)
print(f"N={N}, mean spacing {dbar} lambda, aperture radius a={a:.2f} lambda  (MCMC {time.time()-t:.0f}s)")
print(f"{'process':20s} PSL dB at u0=0,.5,.707,.9 | worst | std@.707 | mean min-pair (lambda)",flush=True)
for n,X in sets.items():
    R=np.array([[psl(x,y,u0) for (x,y) in X[:M]] for u0 in U0]);mu=R.mean(1)
    print(f"{n:20s} "+" ".join(f"{v:6.2f}" for v in mu)+f" | {mu.max():6.2f} | {R[2].std():4.2f} | {np.mean([minpair(x,y) for x,y in X[:60]]):.2f}",flush=True)
