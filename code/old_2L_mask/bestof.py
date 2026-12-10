import numpy as np
rng=np.random.default_rng(55)
N=31;L=30.;dmin=.5;M=2000
u=np.linspace(-1,1,16*int(2*L)+1)
def gaps(dm):
    e=rng.exponential(size=N-1);return dm+(L-(N-1)*dm)*e/e.sum()
cum=lambda g:np.concatenate([[0],np.cumsum(g)])
def cue():
    Z=(rng.standard_normal((N,N))+1j*rng.standard_normal((N,N)))/np.sqrt(2)
    Q,R=np.linalg.qr(Z);Q=Q*(np.diag(R)/abs(np.diag(R)));x=np.sort(np.angle(np.linalg.eigvals(Q)));return (x-x[0])/(x[-1]-x[0])*L
gen={'Poisson':lambda:cum(gaps(0)),'Hard-core':lambda:cum(gaps(dmin)),'CUE':cue}
xs={n:[g() for _ in range(M)] for n,g in gen.items()}
print("PSL [dB] over 2000 random arrays: mean | best of 100 | best of 2000 | std")
for u0 in (0,.707):
    d=u-u0;mask=abs(d)>2/L;K=2*np.pi*d
    print(f"u0={u0}")
    for n,X in xs.items():
        p=np.array([10*np.log10((abs(np.exp(1j*K[:,None]*x[None,:]).sum(1))**2/N**2)[mask].max()) for x in X])
        print(f"  {n:10s} {p.mean():6.2f} | {p[:100].min():6.2f} | {p.min():6.2f} | {p.std():.2f}")
