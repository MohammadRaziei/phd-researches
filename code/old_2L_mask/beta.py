import numpy as np, time
rng=np.random.default_rng(7)
N=31;L=30.0;C=N*L/(N-1);dmin=.5;S=1000;thin=12;burn=1000
u=np.linspace(-1,1,16*int(np.ceil(2*L))+1);K0=2*np.pi*u
def logw(xi,x,i,beta):
    d=np.delete(x,i)-xi;d=np.abs(d);d=np.minimum(d,C-d)
    return d,beta*np.log(2*np.sin(np.pi*d/C)).sum()
def chain(beta,hc):
    x=np.arange(N)*C/N+0.0;acc=0;tot=0;out=[];step=0.4 if beta<4 else 0.25
    for sweep in range(burn+S*thin):
        for _ in range(N):
            i=rng.integers(N);xn=(x[i]+step*(rng.random()-.5)*2)%C
            do,lo=logw(x[i],x,i,beta);dn,ln=logw(xn,x,i,beta)
            tot+=1
            if hc and dn.min()<dmin: continue
            if beta==0 or np.log(rng.random())<ln-lo: x[i]=xn;acc+=1
        if sweep>=burn and (sweep-burn)%thin==0:
            y=np.sort(x);y=(y-y[0])/(y[-1]-y[0])*L;out.append(y)
    return out,acc/tot
def psl(xs,u0):
    d=u-u0;mask=abs(d)>2/L;K=2*np.pi*d;r=[]
    for y in xs:
        pw=abs(np.exp(1j*K[:,None]*y[None,:]).sum(1))**2/N**2;r.append(10*np.log10(pw[mask].max()))
    return np.mean(r),np.std(r)
print(f"N={N} L={L} dmin={dmin}")
print(f"{'beta':>5s} {'hc':>3s} acc  mingap | PSL u0=0   PSL u0=0.5")
for hc in (0,1):
    for beta in (0,1,2,4,8):
        t=time.time();xs,a=chain(beta,hc)
        mg=np.mean([np.diff(y).min() for y in xs]);p0=psl(xs,0);p5=psl(xs,.5)
        print(f"{beta:5d} {hc:3d} {a:.2f} {mg:6.2f} | {p0[0]:6.2f}±{p0[1]:.2f} {p5[0]:6.2f}±{p5[1]:.2f}  ({time.time()-t:.0f}s)",flush=True)
