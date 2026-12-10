import numpy as np
rng=np.random.default_rng(5)
N=31;L=30.0;M=1000;dmin=.5
def gaps(dm):  # N-1 gaps, each >=dm, total exactly L  -> endpoints pinned at 0 and L
    e=rng.exponential(size=N-1);return dm+(L-(N-1)*dm)*e/e.sum()
def cum(g):return np.concatenate([[0],np.cumsum(g)])
def aff(x):x=np.sort(x);return (x-x[0])/(x[-1]-x[0])*L
def cue():
    Z=(rng.standard_normal((N,N))+1j*rng.standard_normal((N,N)))/np.sqrt(2)
    Q,R=np.linalg.qr(Z);Q=Q*(np.diag(R)/abs(np.diag(R)));return aff(np.angle(np.linalg.eigvals(Q)))
def jit():
    d=L/(N-1);x=np.arange(N)*d+(rng.random(N)-.5)*d;x[0]=0;x[-1]=L;return np.sort(x)
G={'Regular d=1.0 (N=31)':lambda:np.arange(N)*L/(N-1),
'Regular d=0.5 (N=61)':lambda:np.arange(61)*0.5,
'Poisson (ends pinned)':lambda:cum(gaps(0)),
'Hard-core dmin=.5':lambda:cum(gaps(dmin)),
'Jittered':jit,'CUE (normalised)':cue}
def run(f,u0):
    u=np.linspace(-1,1,16*int(np.ceil(2*L))+1);d=u-u0;mask=abs(d)>2/L;K=2*np.pi*d
    reps=1 if 'Regular' in name else M;p=[];
    for _ in range(reps):
        x=f();n=len(x);pw=abs(np.exp(1j*K[:,None]*x[None,:]).sum(1))**2/n**2
        p.append(10*np.log10(pw[mask].max()))
    return np.mean(p),np.std(p)
print(f"aperture L={L}; mainlobe excluded |u-u0|<2/L")
print(f"{'process':24s} u0=0          u0=0.5")
for name,f in G.items():
    a=run(f,0);b=run(f,.5);print(f"{name:24s} {a[0]:6.2f}±{a[1]:.2f}   {b[0]:6.2f}±{b[1]:.2f}")
