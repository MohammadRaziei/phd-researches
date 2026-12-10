import numpy as np
rng=np.random.default_rng(31)
def cue(N,C):
    Z=(rng.standard_normal((N,N))+1j*rng.standard_normal((N,N)))/np.sqrt(2)
    Q,R=np.linalg.qr(Z);Q=Q*(np.diag(R)/abs(np.diag(R)))
    return np.sort((np.angle(np.linalg.eigvals(Q))+np.pi)/(2*np.pi)*C)
def hc(N,C,dmin):   # periodic hard-core: gaps = dmin + Dirichlet share
    e=rng.exponential(size=N);g=dmin+(C-N*dmin)*e/e.sum();return (np.cumsum(g)+rng.random()*C)%C
# ---- (A) long-range statistics, periodic, density 1
N=200;C=200.;M=3000;dmin=.5
Rs=[1,2,5,10,20,50];res={}
for name,f in [('Hard-core',lambda:hc(N,C,dmin)),('CUE',lambda:cue(N,C))]:
    cnt={R:[] for R in Rs};gs=[];ac=[]
    for _ in range(M):
        x=np.sort(f());g=np.diff(np.append(x,x[0]+C));gs.append(g.std())
        ac.append(np.corrcoef(g[:-1],g[1:])[0,1])
        for R in Rs:cnt[R].append(np.sum(((x-rng.random()*C)%C)<R))
    res[name]=(np.mean(gs),np.mean(ac),{R:(np.var(cnt[R]),(np.mean((np.array(cnt[R])-np.mean(cnt[R]))**4)/np.var(cnt[R])**2-3)) for R in Rs})
print("(A) periodic, density 1, N=200")
print(f"{'':10s} gap-std  adjacent-gap-corr")
for n,(gs,ac,_) in res.items():print(f"{n:10s} {gs:7.3f}  {ac:7.3f}")
print("Var N(R) / excess-kurtosis of N(R)")
print("R      Poisson   Hard-core        CUE")
for R in Rs:
    print(f"{R:3d}   {R:7.2f}   {res['Hard-core'][2][R][0]:6.3f}/{res['Hard-core'][2][R][1]:6.2f}   {res['CUE'][2][R][0]:6.3f}/{res['CUE'][2][R][1]:6.2f}")
# ---- (B) array pattern fourth moment, N=31 L=30 (as before)
N=31;L=30.;M=2000;u=np.linspace(-1,1,961);mask=abs(u)>2/L;K=2*np.pi*u
def pat(x):return abs(np.exp(1j*K[:,None]*x[None,:]).sum(1))**2/N
def aff(x):x=np.sort(x);return (x-x[0])/(x[-1]-x[0])*L
def hcl():
    e=rng.exponential(size=N-1);g=.5+(L-(N-1)*.5)*e/e.sum();return np.concatenate([[0],np.cumsum(g)])
G={'Poisson':lambda:L*rng.random(N),'Hard-core':hcl,'CUE':lambda:aff(cue(N,N*1.0))}
print("\n(B) array N=31: E[P]  and  E[P^2]/E[P]^2 on sidelobe region (complex Gaussian => 2)")
for n,f in G.items():
    P=np.array([pat(f()) for _ in range(M)])[:,mask]
    m=P.mean(0);r=(P**2).mean(0)/m**2
    near=abs(u[mask])<.25
    print(f"{n:10s} mean-level(near) {10*np.log10(m[near].mean()/N):6.2f} dB  kurt-ratio near {r[near].mean():.2f}  far {r[~near].mean():.2f}")
