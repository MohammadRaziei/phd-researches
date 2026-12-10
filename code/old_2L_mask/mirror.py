import numpy as np
rng=np.random.default_rng(1)
N=31;L=N;dmin=.5;M=1000
u=np.linspace(-1,1,16*int(np.ceil(2*L))+1);mask=abs(u)>2/L;K=2*np.pi*u
def cue():
    Z=(rng.standard_normal((N,N))+1j*rng.standard_normal((N,N)))/np.sqrt(2)
    Q,R=np.linalg.qr(Z);Q=Q*(np.diag(R)/abs(np.diag(R)))
    return (np.sort(np.angle(np.linalg.eigvals(Q)))+np.pi)/(2*np.pi)*L
def sidon():
    k=np.arange(N);a=rng.integers(1,N)
    return (2*N*k+(a*k**2)%N)/(2*N**2)*L
g={'Poisson':lambda:L*rng.random(N),
'Hard-core':lambda:np.sort(rng.random(N))*(L-(N-1)*dmin)+np.arange(N)*dmin,
'Jittered':lambda:(np.arange(N)+rng.random(N)),
'CUE':cue,'Sidon':sidon}
print(f"{'process':10s} PSLmean PSLstd near far")
for n,f in g.items():
    psl=[];P=0
    for _ in range(M):
        x=f();pw=abs(np.exp(1j*K[:,None]*x[None,:]).sum(1))**2/N**2
        psl.append(10*np.log10(pw[mask].max()));P=P+pw/M
    near=mask&(abs(u)<.25);far=abs(u)>=.25
    print(f"{n:10s} {np.mean(psl):7.2f} {np.std(psl):6.2f} {10*np.log10(P[near].mean()):6.2f} {10*np.log10(P[far].mean()):6.2f}")
x=sidon();print('sidon min gap',np.diff(np.sort(x)).min())
