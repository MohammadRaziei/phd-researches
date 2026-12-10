import numpy as np, sys, json
rng=np.random.default_rng(101)
N=31;M=400;U0=[0,.5,np.sin(np.pi/4),.9]
def metrics(x,L,u0,u):
    K=2*np.pi*(u-u0)
    P=abs(np.exp(1j*K[:,None]*x[None,:]).sum(1))**2/N**2
    ip=int(np.argmin(abs(u-u0)))
    iL=ip
    while iL>0 and P[iL-1]<P[iL]: iL-=1
    iR=ip
    while iR<len(u)-1 and P[iR+1]<P[iR]: iR+=1
    out=np.ones(len(u),bool);out[iL:iR+1]=False
    d=abs(u-u0)
    def cross(i0,step):
        i=ip
        while 0<=i+step<len(u) and P[i+step]>0.5: i+=step
        j=i+step
        if not (0<=j<len(u)): return u[i]
        t=(P[i]-0.5)/(P[i]-P[j]);return u[i]+t*(u[j]-u[i])
    uL3,uR3=cross(ip,-1),cross(ip,1)
    ang=lambda a,b:np.degrees(np.arcsin(np.clip(b,-1,1))-np.arcsin(np.clip(a,-1,1)))
    psl=10*np.log10(P[out].max())
    far=out&(d>=.25);pslf=10*np.log10(P[far].max())
    islr=10*np.log10(P[out].sum()/P[iL:iR+1].sum())
    return psl,pslf,islr,ang(uL3,uR3),ang(u[iL],u[iR])
def run(L,dmin,label):
    u0g=np.linspace(-1,1,32*int(np.ceil(2*L))+1)
    C=N*L/(N-1)
    def gaps(dm):
        e=rng.exponential(size=N-1);return dm+(L-(N-1)*dm)*e/e.sum()
    cum=lambda g:np.concatenate([[0],np.cumsum(g)])
    def aff(x):x=np.sort(x);return (x-x[0])/(x[-1]-x[0])*L
    def cue():
        Z=(rng.standard_normal((N,N))+1j*rng.standard_normal((N,N)))/np.sqrt(2)
        Q,R=np.linalg.qr(Z);Q=Q*(np.diag(R)/abs(np.diag(R)));return aff(np.angle(np.linalg.eigvals(Q)))
    def jit():
        d=L/(N-1);x=np.arange(N)*d+(rng.random(N)-.5)*d;x[0]=0;x[-1]=L;return np.sort(x)
    def logw(xi,x,i,b):
        d=np.abs(np.delete(x,i)-xi);d=np.minimum(d,C-d);return b*np.log(2*np.sin(np.pi*d/C)).sum()
    def chain(b):
        x=np.arange(N)*C/N;out=[];st=0.25*L/30
        for sw in range(400+M*8):
            for _ in range(N):
                i=rng.integers(N);xn=(x[i]+st*(rng.random()-.5)*2)%C
                if np.log(rng.random())<logw(xn,x,i,b)-logw(x[i],x,i,b):x[i]=xn
            if sw>=400 and (sw-400)%8==0:out.append(aff(x.copy()))
        return out
    P={'Regular':[np.arange(N)*L/(N-1)],'Poisson':[cum(gaps(0)) for _ in range(M)],
       f'Hard-core {dmin}':[cum(gaps(dmin)) for _ in range(M)],'Jittered':[jit() for _ in range(M)],
       'CUE':[cue() for _ in range(M)],'beta=4':chain(4)}
    R={}
    for n,xs in P.items():
        for u0 in U0:
            u=u0g.copy();u[int(np.argmin(abs(u0g-u0)))]=u0
            m=np.array([metrics(x,L,u0,u) for x in xs]);R[(n,u0)]=m.mean(0)
    return R
out={}
for L,dm in [(30.,.5),(15.,.25)]:
    out[L]=run(L,dm,'');print("done",L,flush=True)
import pickle;pickle.dump(out,open('full.pkl','wb'))
