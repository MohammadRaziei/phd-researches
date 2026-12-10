import numpy as np, time
rng=np.random.default_rng(11)
N=31;L=15.0;C=N*L/(N-1);dmin=.25;S=1000;thin=12;burn=1000
u=np.linspace(-1,1,16*int(np.ceil(2*L))+1)
def psl(xs,u0):
    d=u-u0;mask=abs(d)>2/L;K=2*np.pi*d;r=[]
    for y in xs:
        pw=abs(np.exp(1j*K[:,None]*y[None,:]).sum(1))**2/N**2;r.append(10*np.log10(pw[mask].max()))
    return np.mean(r),np.std(r)
def gaps(dm):
    e=rng.exponential(size=N-1);return dm+(L-(N-1)*dm)*e/e.sum()
cum=lambda g:np.concatenate([[0],np.cumsum(g)])
def jit():
    d=L/(N-1);x=np.arange(N)*d+(rng.random(N)-.5)*d;x[0]=0;x[-1]=L;return np.sort(x)
def logw(xi,x,i,beta):
    d=np.abs(np.delete(x,i)-xi);d=np.minimum(d,C-d);return d,beta*np.log(2*np.sin(np.pi*d/C)).sum()
def chain(beta,hc):
    x=np.arange(N)*C/N;out=[];step=0.2 if beta<4 else 0.12
    for sw in range(burn+S*thin):
        for _ in range(N):
            i=rng.integers(N);xn=(x[i]+step*(rng.random()-.5)*2)%C
            do,lo=logw(x[i],x,i,beta);dn,ln=logw(xn,x,i,beta)
            if hc and dn.min()<dmin: continue
            if beta==0 or np.log(rng.random())<ln-lo: x[i]=xn
        if sw>=burn and (sw-burn)%thin==0:
            y=np.sort(x);out.append((y-y[0])/(y[-1]-y[0])*L)
    return out
print(f"N={N} L={L} (mean spacing {L/(N-1):.2f}) dmin={dmin}")
print(f"{'process':26s} mingap | u0=0        u0=0.5")
rows=[('Regular d=0.5',[np.arange(N)*L/(N-1)]),
('Poisson',[cum(gaps(0)) for _ in range(S)]),
(f'Hard-core dmin={dmin}',[cum(gaps(dmin)) for _ in range(S)]),
('Jittered',[jit() for _ in range(S)])]
for beta in (1,2,4,8): rows.append((f'beta={beta}',chain(beta,0)))
for beta in (1,2,4): rows.append((f'beta={beta}+hardcore',chain(beta,1)))
for n,xs in rows:
    mg=np.mean([np.diff(y).min() for y in xs]);a=psl(xs,0);b=psl(xs,.5)
    print(f"{n:26s} {mg:5.2f} | {a[0]:6.2f}±{a[1]:.2f} {b[0]:6.2f}±{b[1]:.2f}",flush=True)
