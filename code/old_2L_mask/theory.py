import numpy as np
rng=np.random.default_rng(5)
N=31
def S_pois(k,m,dm):return np.ones_like(k)
def S_cue(k,m,dm):return np.minimum(np.abs(k)/(2*np.pi/m),1)           # rho=1/m
def S_hc(k,m,dm):
    k=np.where(abs(k)<1e-9,1e-9,k);ph=np.exp(1j*k*dm)/(1-1j*k*(m-dm));return np.real((1+ph)/(1-ph))
def S_jit(k,m,dm):
    x=k*m/2;x=np.where(abs(x)<1e-9,1e-9,x);return 1-(np.sin(x)/x)**2
def pred(S,L,u0,m,dm,T=20000):
    nb=int(round(2*L));u=np.linspace(-1,1,nb,endpoint=False)+1/nb   # one bin per independent sample (1/L)
    d=u-u0;keep=abs(d)>2/L;k=2*np.pi*d[keep]
    s=np.maximum(S(k,m,dm),0)/N
    mx=(s[None,:]*rng.exponential(size=(T,len(s)))).max(1)
    return np.mean(10*np.log10(mx))
meas={ (30,0):(-8.03,-11.20,-9.50,-10.01),(30,.707):(-7.65,-7.51,-8.22,-8.24),
       (15,0):(-8.61,-12.21,-12.57,-12.61),(15,.707):(-8.18,-11.62,-10.14,-10.75)}
print("PSL dB: predicted (Gaussian-bin theory)  |  measured")
print(f"{'L':>3s} {'u0':>5s}   Poisson        Hard-core      Jittered       CUE")
for (L,u0),mv in meas.items():
    m=L/(N-1);dm=.5 if L==30 else .25
    pv=[pred(f,L,u0,m,dm) for f in (S_pois,S_hc,S_jit,S_cue)]
    print(f"{L:3d} {u0:5.2f}   "+"   ".join(f"{p:6.2f}|{q:6.2f}" for p,q in zip(pv,mv)))
