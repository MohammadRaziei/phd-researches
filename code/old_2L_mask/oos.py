import numpy as np
import theory2 as T2
rng=np.random.default_rng(77)
def sinc(x):return np.sinc(x/np.pi)
def pred4(S,L,u0,m,dm,N,T=3000,ov=8):
    nb=int(round(2*L))*ov;u=np.linspace(-1,1,nb,endpoint=False);d=u-u0;keep=abs(d)>2/L;d=d[keep];k=2*np.pi*d
    sig=np.sqrt(np.maximum(S(k,m,dm),0)/N);a=sinc(k*L/2)
    j=np.arange(int(np.floor((-1-u0)*L))-12,int(np.ceil((1-u0)*L))+13)
    B=np.sinc(L*d[:,None]-j[None,:])
    c=(rng.standard_normal((T,len(j)))+1j*rng.standard_normal((T,len(j))))/np.sqrt(2)
    P=abs(a[None,:]+sig[None,:]*(c@B.T))**2
    return np.mean(10*np.log10(P.max(1)))
fs=(T2.S_pois,T2.S_hc,T2.S_jit,T2.S_cue)
# (A) out-of-sample angles, N=31 (measured earlier with null-based mainlobe, so ~0.1-0.3dB definitional mismatch)
oos={(30,.5):(-7.73,-8.21,-8.41,-8.51),(30,.9):(-7.60,-7.28,-8.04,-8.09),(15,.5):(-8.29,-11.87,-10.93,-11.38),(15,.9):(-8.11,-11.28,-9.68,-10.16)}
print("(A) held-out angles, N=31  [pred|meas]")
e=[]
for (L,u0),mv in oos.items():
    m=L/30;dm=.5 if L==30 else .25
    pv=[pred4(f,L,u0,m,dm,31) for f in fs];e+=[abs(p-q) for p,q in zip(pv,mv)]
    print(f"{L:3d} {u0:4.1f} "+"  ".join(f"{p:6.2f}|{q:6.2f}" for p,q in zip(pv,mv)))
print(f"mean|err|={np.mean(e):.2f} max={np.max(e):.2f}")
# (B) new N=101, L=100 (spacing 1), simulate
N=101;L=100.;M=300;dmin=.5
def cue():
    Z=(rng.standard_normal((N,N))+1j*rng.standard_normal((N,N)))/np.sqrt(2)
    Q,R=np.linalg.qr(Z);Q=Q*(np.diag(R)/abs(np.diag(R)));x=np.sort(np.angle(np.linalg.eigvals(Q)));return (x-x[0])/(x[-1]-x[0])*L
def gaps(dm):
    g=rng.exponential(size=N-1);return dm+(L-(N-1)*dm)*g/g.sum()
cum=lambda g:np.concatenate([[0],np.cumsum(g)])
def jit():
    x=np.arange(N)*(L/(N-1))+(rng.random(N)-.5)*(L/(N-1));x[0]=0;x[-1]=L;return np.sort(x)
gen=[lambda:cum(gaps(0)),lambda:cum(gaps(dmin)),jit,cue]
print("\n(B) new size N=101, L=100 (mean spacing 1), broadside and 45deg  [pred|meas]")
for u0 in (0,.707):
    u=np.linspace(-1,1,16*int(2*L)+1);d=u-u0;mask=abs(d)>2/L;K=2*np.pi*d
    mv=[]
    for g in gen:
        r=[]
        for _ in range(M):
            x=g();P=abs(np.exp(1j*K[:,None]*x[None,:]).sum(1))**2/N**2;r.append(10*np.log10(P[mask].max()))
        mv.append(np.mean(r))
    pv=[pred4(f,L,u0,L/(N-1),dmin,N) for f in fs]
    print(f"u0={u0:4.2f} "+"  ".join(f"{p:6.2f}|{q:6.2f}" for p,q in zip(pv,mv)))
