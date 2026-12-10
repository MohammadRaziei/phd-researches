import numpy as np
rng=np.random.default_rng(4)
N=31;L=N;dmin=.5;M=1000
def run(x_fn,u0=0.0):
    u=np.linspace(-1,1,16*int(np.ceil(2*L))+1);d=u-u0;mask=abs(d)>2/L;K=2*np.pi*d
    psl=[];P=0
    for _ in range(M if x_fn.__name__!='lat' else 1):
        x=x_fn();pw=abs(np.exp(1j*K[:,None]*x[None,:]).sum(1))**2/N**2
        psl.append(10*np.log10(pw[mask].max()));P=P+pw
    return np.mean(psl),np.std(psl)
def lat():return np.arange(N)*1.0
def half():return np.arange(N)*0.5
poi=lambda:L*rng.random(N)
poi.__name__='poi'
def hc():return np.sort(rng.random(N))*(L-(N-1)*dmin)+np.arange(N)*dmin
def jit():return np.arange(N)+rng.random(N)
def cue():
    Z=(rng.standard_normal((N,N))+1j*rng.standard_normal((N,N)))/np.sqrt(2)
    Q,R=np.linalg.qr(Z);Q=Q*(np.diag(R)/abs(np.diag(R)))
    return (np.sort(np.angle(np.linalg.eigvals(Q)))+np.pi)/(2*np.pi)*L
print(f"{'process':22s} broadside(u0=0)   steered(u0=0.5)")
for n,f in [('Regular d=1.0 (same L)',lat),('Regular d=0.5 (L/2)',half),('Poisson',poi),('Hard-core',hc),('Jittered',jit),('CUE',cue)]:
    a=run(f,0);b=run(f,0.5)
    print(f"{n:22s} {a[0]:7.2f} ±{a[1]:.2f}     {b[0]:7.2f} ±{b[1]:.2f}")
