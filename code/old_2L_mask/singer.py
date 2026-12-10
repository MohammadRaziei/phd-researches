import numpy as np, itertools, math
rng=np.random.default_rng(2)
q=13;N=q+1;v=q*q+q+1;L=float(N);dmin=.5;M=2000
# primitive cubic x^3=a x^2+b x+c over GF(q); find one whose x has order q^3-1
def mulx(p,a,b,c):  # p=(p0,p1,p2) coeffs of 1,x,x^2 ; multiply by x
    p0,p1,p2=p; return ((p2*c)%q,(p0+p2*b)%q,(p1+p2*a)%q)
def powers(a,b,c):
    p=(1,0,0);seen=[]
    for i in range(q**3-1):
        seen.append(p);p=mulx(p,a,b,c)
        if p==(1,0,0) and i<q**3-2: return None
    return seen if p==(1,0,0) else None
for a,b,c in itertools.product(range(q),repeat=3):
    if c==0: continue
    s=powers(a,b,c)
    if s: break
D=sorted({i%v for i,p in enumerate(s) if p[2]==0})
D=np.array(D);assert len(D)==q+1
dif=[(x-y)%v for x in D for y in D if x!=y];assert sorted(dif)==sorted(list(range(1,v))*1) or len(set(dif))==v-1
units=[m for m in range(1,v) if math.gcd(m,v)==1]
def singer():
    m=rng.choice(units);x=np.sort((D*m+rng.integers(v))%v);return x/v*L
u=np.linspace(-1,1,16*int(np.ceil(2*L))+1);mask=abs(u)>2/L;K=2*np.pi*u
def cue():
    Z=(rng.standard_normal((N,N))+1j*rng.standard_normal((N,N)))/np.sqrt(2)
    Q,R=np.linalg.qr(Z);Q=Q*(np.diag(R)/abs(np.diag(R)))
    return (np.sort(np.angle(np.linalg.eigvals(Q)))+np.pi)/(2*np.pi)*L
w=1-dmin
g={'Poisson':lambda:L*rng.random(N),
'Hard-core':lambda:np.sort(rng.random(N))*(L-(N-1)*dmin)+np.arange(N)*dmin,
'Jittered':lambda:np.arange(N)+rng.random(N),
'Jitter+HC':lambda:np.arange(N)+.5+(rng.random(N)-.5)*w,
'CUE':cue,'Singer DS':singer}
print(f"N={N}, v={v}")
print(f"{'process':10s} PSLmean PSLstd near far  mingap")
for n,f in g.items():
    psl=[];P=0;mg=[]
    for _ in range(M):
        x=f();mg.append(np.diff(np.sort(x)).min())
        pw=abs(np.exp(1j*K[:,None]*x[None,:]).sum(1))**2/N**2
        psl.append(10*np.log10(pw[mask].max()));P=P+pw/M
    near=mask&(abs(u)<.25);far=abs(u)>=.25
    print(f"{n:10s} {np.mean(psl):7.2f} {np.std(psl):6.2f} {10*np.log10(P[near].mean()):6.2f} {10*np.log10(P[far].mean()):6.2f} {np.mean(mg):.2f}")
