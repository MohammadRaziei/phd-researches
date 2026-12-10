import numpy as np
from theory2 import S_pois,S_cue,S_hc,S_jit,sinc,N,meas,fs
rng=np.random.default_rng(9)
def pred4(S,L,u0,m,dm,T=3000,ov=8):
    nb=int(round(2*L))*ov;u=np.linspace(-1,1,nb,endpoint=False);d=u-u0;keep=abs(d)>2/L;d=d[keep];k=2*np.pi*d
    sig=np.sqrt(np.maximum(S(k,m,dm),0)/N);a=sinc(k*L/2)
    j=np.arange(int(np.floor((-1-u0)*L))-12,int(np.ceil((1-u0)*L))+13)
    B=sinc(np.pi*(L*d[:,None]-j[None,:]))          # interpolation matrix (sinc(pi x)->np.sinc form)
    B=np.sinc(L*d[:,None]-j[None,:])
    c=(rng.standard_normal((T,len(j)))+1j*rng.standard_normal((T,len(j))))/np.sqrt(2)
    xi=c@B.T
    P=abs(a[None,:]*np.exp(0)+sig[None,:]*xi)**2
    return np.mean(10*np.log10(P.max(1)))
errs=[];print("v4: Rician + continuous (oversampled) bandlimited field   [pred|meas]")
for (L,u0),mv in meas.items():
    m=L/(N-1);dm=.5 if L==30 else .25
    pv=[pred4(f,L,u0,m,dm) for f in fs];errs+=[abs(p-q) for p,q in zip(pv,mv)]
    print(f"{L:3d} {u0:5.2f} "+"  ".join(f"{p:6.2f}|{q:6.2f}" for p,q in zip(pv,mv)))
print(f"mean |err| = {np.mean(errs):.2f} dB, max {np.max(errs):.2f}")
