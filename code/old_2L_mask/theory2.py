import numpy as np
rng=np.random.default_rng(8)
N=31
def S_pois(k,m,dm):return np.ones_like(k)
def S_cue(k,m,dm):return np.minimum(np.abs(k)/(2*np.pi/m),1)
def S_hc(k,m,dm):
    k=np.where(abs(k)<1e-9,1e-9,k);ph=np.exp(1j*k*dm)/(1-1j*k*(m-dm));return np.real((1+ph)/(1-ph))
def S_jit(k,m,dm):
    x=k*m/2;x=np.where(abs(x)<1e-9,1e-9,x);return 1-(np.sin(x)/x)**2
def sinc(x):return np.sinc(x/np.pi)
def pred(S,L,u0,m,dm,T=20000,smooth=True,rician=True):
    # smoothed floor S_sm(d)=1-conv(1-S,K); K(k)=(L/2pi) sinc^2(kL/2)
    dq=2*np.pi/(40*L);qg=np.arange(-2*np.pi*8,2*np.pi*8+dq/2,dq)
    D=1-S(qg,m,dm);K=(L/(2*np.pi))*sinc(qg*L/2)**2
    Dsm=np.convolve(D,K,mode='same')*dq
    nb=int(round(2*L));out=[]
    for t in range(T//200):
        off=rng.random()/L
        u=np.linspace(-1,1,nb,endpoint=False)+off;d=u-u0;keep=abs(d)>2/L
        k=2*np.pi*d[keep]
        Ssm=np.interp(k,qg,1-Dsm) if smooth else np.maximum(S(k,m,dm),0)
        var=np.maximum(Ssm,0)/N
        a=sinc(k*L/2) if rician else 0
        z=(rng.standard_normal((200,len(k)))+1j*rng.standard_normal((200,len(k))))/np.sqrt(2)
        P=abs(a+np.sqrt(var)[None,:]*z)**2
        out.append(10*np.log10(P.max(1)))
    return np.mean(out)
meas={(30,0):(-8.03,-11.20,-9.50,-10.01),(30,.707):(-7.65,-7.51,-8.22,-8.24),
      (15,0):(-8.61,-12.21,-12.57,-12.61),(15,.707):(-8.18,-11.62,-10.14,-10.75)}
fs=(S_pois,S_hc,S_jit,S_cue)
if __name__=="__main__":
    for label,kw in [('v1 no smoothing, no mean-pattern sidelobes',dict(smooth=False,rician=False)),
                     ('v2 + window smoothing of S',dict(smooth=True,rician=False)),
                     ('v3 + smoothing + mean-pattern (Rician) sidelobes',dict(smooth=True,rician=True))]:
        print("\n"+label+"  [pred|meas]  mean abs err")
        errs=[]
        for (L,u0),mv in meas.items():
            m=L/(N-1);dm=.5 if L==30 else .25
            pv=[pred(f,L,u0,m,dm,**kw) for f in fs];errs+=[abs(p-q) for p,q in zip(pv,mv)]
            print(f"{L:3d} {u0:5.2f} "+"  ".join(f"{p:6.2f}|{q:6.2f}" for p,q in zip(pv,mv)))
        print(f"   mean |err| = {np.mean(errs):.2f} dB, max {np.max(errs):.2f}")
