"""Predicted (S(k)-based Gaussian-field model) vs measured PSL, both with first-null main lobe (model: |d|>1/L)."""
import numpy as np
rng=np.random.default_rng(9)
def sinc(x):return np.sinc(x/np.pi)
def S_pois(k,m,dm):return np.ones_like(k)
def S_cue(k,m,dm):return np.minimum(np.abs(k)/(2*np.pi/m),1)
def S_hc(k,m,dm):
    k=np.where(abs(k)<1e-9,1e-9,k);ph=np.exp(1j*k*dm)/(1-1j*k*(m-dm));return np.real((1+ph)/(1-ph))
def S_jit(k,m,dm):
    x=k*m/2;x=np.where(abs(x)<1e-9,1e-9,x);return 1-(np.sin(x)/x)**2
def pred(S,N,L,u0,m,dm,T=3000,ov=8,cut=1.0):
    nb=int(round(2*L))*ov;u=np.linspace(-1,1,nb,endpoint=False);d=u-u0;keep=abs(d)>cut/L;d=d[keep];k=2*np.pi*d
    sig=np.sqrt(np.maximum(S(k,m,dm),0)/N);a=sinc(k*L/2)
    j=np.arange(int(np.floor((-1-u0)*L))-12,int(np.ceil((1-u0)*L))+13);B=np.sinc(L*d[:,None]-j[None,:])
    c=(rng.standard_normal((T,len(j)))+1j*rng.standard_normal((T,len(j))))/np.sqrt(2)
    P=abs(a[None,:]+sig[None,:]*(c@B.T))**2;return np.mean(10*np.log10(P.max(1)))
def psl_null(P,ip):
    iL=ip
    while iL>0 and P[iL-1]<P[iL]:iL-=1
    iR=ip
    while iR<len(P)-1 and P[iR+1]<P[iR]:iR+=1
    m=np.ones(len(P),bool);m[iL:iR+1]=False;return 10*np.log10(P[m].max())
def measure(gen,N,L,u0,M,ov=16):
    u=np.linspace(-1,1,ov*int(2*L)+1);u[np.argmin(abs(u-u0))]=u0;ip=int(np.argmin(abs(u-u0)));K=2*np.pi*(u-u0)
    return np.mean([psl_null(abs(np.exp(1j*K[:,None]*gen()[None,:]).sum(1))**2/N**2,ip) for _ in range(M)])
def gens(N,L,dmin):
    def gaps(dm):
        e=rng.exponential(size=N-1);return dm+(L-(N-1)*dm)*e/e.sum()
    cum=lambda g:np.concatenate([[0],np.cumsum(g)])
    def aff(x):x=np.sort(x);return (x-x[0])/(x[-1]-x[0])*L
    def cue():
        Z=(rng.standard_normal((N,N))+1j*rng.standard_normal((N,N)))/np.sqrt(2)
        Q,R=np.linalg.qr(Z);Q=Q*(np.diag(R)/abs(np.diag(R)));return aff(np.angle(np.linalg.eigvals(Q)))
    def jit():
        d=L/(N-1);x=np.arange(N)*d+(rng.random(N)-.5)*d;x[0]=0;x[-1]=L;return np.sort(x)
    return [lambda:cum(gaps(0)),lambda:cum(gaps(dmin)),jit,cue]
if __name__=="__main__":
    errs=[]
    print("PSL dB [predicted | measured], first-null main lobe")
    print("  N    L    u0     Poisson         Hard-core       Jittered        CUE")
    for N,L,dm,M in [(31,30.,.5,300),(31,15.,.25,300),(101,100.,.5,150)]:
        for u0 in (0,.5,.707,.9):
            m=L/(N-1);fs=(S_pois,S_hc,S_jit,S_cue)
            pv=[pred(f,N,L,u0,m,dm) for f in fs];mv=[measure(g,N,L,u0,M) for g in gens(N,L,dm)]
            errs+=[abs(a-b) for a,b in zip(pv,mv)]
            print(f"{N:4d} {L:4.0f} {u0:5.2f}  "+"  ".join(f"{a:6.2f}|{b:6.2f}" for a,b in zip(pv,mv)),flush=True)
    print(f"mean |err| = {np.mean(errs):.2f} dB, max {np.max(errs):.2f}")
