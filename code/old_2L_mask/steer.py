import numpy as np, sys
rng=np.random.default_rng(21)
N=31;S=1000;thin=12;burn=800
U0=[0,.3,.5,np.sin(np.pi/4),.9]
def run(L,dmin,betas,hcbetas):
    C=N*L/(N-1);u=np.linspace(-1,1,16*int(np.ceil(2*L))+1)
    def psl(xs,u0):
        d=u-u0;mask=abs(d)>2/L;K=2*np.pi*d;r=[]
        for y in xs:
            pw=abs(np.exp(1j*K[:,None]*y[None,:]).sum(1))**2/N**2;r.append(10*np.log10(pw[mask].max()))
        return np.mean(r)
    def gaps(dm):
        e=rng.exponential(size=N-1);return dm+(L-(N-1)*dm)*e/e.sum()
    cum=lambda g:np.concatenate([[0],np.cumsum(g)])
    def jit():
        d=L/(N-1);x=np.arange(N)*d+(rng.random(N)-.5)*d;x[0]=0;x[-1]=L;return np.sort(x)
    def logw(xi,x,i,b):
        d=np.abs(np.delete(x,i)-xi);d=np.minimum(d,C-d);return d,b*np.log(2*np.sin(np.pi*d/C)).sum()
    def chain(b,hc):
        x=np.arange(N)*C/N;out=[];st=0.4*L/30 if b<4 else 0.25*L/30
        for sw in range(burn+S*thin):
            for _ in range(N):
                i=rng.integers(N);xn=(x[i]+st*(rng.random()-.5)*2)%C
                do,lo=logw(x[i],x,i,b);dn,ln=logw(xn,x,i,b)
                if hc and dn.min()<dmin: continue
                if np.log(rng.random())<ln-lo: x[i]=xn
            if sw>=burn and (sw-burn)%thin==0:
                y=np.sort(x);out.append((y-y[0])/(y[-1]-y[0])*L)
        return out
    rows=[('Regular',[np.arange(N)*L/(N-1)]),('Poisson',[cum(gaps(0)) for _ in range(S)]),
          ('Hard-core',[cum(gaps(dmin)) for _ in range(S)]),('Jittered',[jit() for _ in range(S)])]
    for b in betas: rows.append((f'beta={b}',chain(b,0)))
    for b in hcbetas: rows.append((f'beta={b}+hc',chain(b,1)))
    print(f"\nL={L} (mean spacing {L/(N-1):.2f}), dmin={dmin}; PSL mean [dB] at u0 = "+", ".join(f"{v:.2f}" for v in U0)+"  (u0=0.71 is 45deg)")
    print(f"{'process':14s}"+"".join(f"{v:>8.2f}" for v in U0)+"   worst")
    for n,xs in rows:
        p=[psl(xs,v) for v in U0];print(f"{n:14s}"+"".join(f"{v:8.2f}" for v in p)+f"  {max(p):7.2f}",flush=True)
run(30.0,.5,[2,4],[2])
run(15.0,.25,[2,4,8],[2])
