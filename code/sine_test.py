import numpy as np
rng=np.random.default_rng(3)
N=200;M=3000;rho=1.0  # CUE on circle length N -> density 1
def cue():
    Z=(rng.standard_normal((N,N))+1j*rng.standard_normal((N,N)))/np.sqrt(2)
    Q,R=np.linalg.qr(Z);Q=Q*(np.diag(R)/abs(np.diag(R)))
    return (np.angle(np.linalg.eigvals(Q))+np.pi)/(2*np.pi)*N
# g(r)
rs=np.array([.05,.1,.25,.5,1,1.5,2,3]);h=0.05;cnt=np.zeros(len(rs))
Rs=np.array([1,2,5,10,20,50]);cnts={R:[] for R in Rs};S=np.zeros(N//2);
for _ in range(M):
    x=np.sort(cue())
    d=np.abs(x[:,None]-x[None,:]);d=np.minimum(d,N-d)[np.triu_indices(N,1)]
    for i,r in enumerate(rs): cnt[i]+=np.sum(np.abs(d-r)<h/2)
    for R in Rs:
        s=rng.random()*N;cnts[R].append(np.sum(((x-s)%N)<R))
    F=np.fft.fft(np.exp(0j+0)*np.histogram(x,bins=np.arange(N+1))[0]*0) if False else None
    k=np.arange(1,N//2+1);S+=np.abs(np.exp(-2j*np.pi*np.outer(k,x)/N).sum(1))**2/N
g_est=cnt/(M*N/2*rho*h*2)  # pairs: N(N-1)/2 pairs, per unit length *2 sides? 
# expected pair count in |d-r|<h/2 (d in [0,N/2]) : N*rho*h  (each point has 2 sides, divided by 2 for pairs -> N*rho*h)
g_est=cnt/(M*N*rho*h*rho)
g_th=1-(np.sin(np.pi*rho*rs)/(np.pi*rho*rs))**2
print("r      g_est   g_theory")
for r,a,b in zip(rs,g_est,g_th):print(f"{r:5.2f} {a:7.3f} {b:7.3f}")
print("\nR  Var_est  Var_asym=(ln(2piR)+gamma+1)/pi^2   Poisson(R)")
for R in Rs:
    print(f"{R:3d} {np.var(cnts[R]):7.3f} {(np.log(2*np.pi*R)+0.5772+1)/np.pi**2:8.3f}   {R:5.1f}  | pure (1/pi^2)lnR={np.log(R)/np.pi**2:.3f}")
S/=M;k=np.arange(1,N//2+1)
print("\nm(k=2pi m/N)  S_est   min(k/(2pi rho),1)")
for m in [1,2,5,10,20,50,100]:
    print(f"{m:4d} (k={2*np.pi*m/N:.3f}) {S[m-1]:6.3f} {min(m/N/rho,1):6.3f}")
print("k=2pi*rho region: S for k>2pi rho can't be reached on grid (m<=N/2 -> k<=pi); mean S over m in [N/4,N/2]:",S[N//4:].mean())
