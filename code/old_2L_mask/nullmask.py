import numpy as np,pickle
from gh import *
def psl_null(x,L,u0,ov=32):
    n=len(x);u=np.linspace(-1,1,ov*int(2*L)+1);u[np.argmin(abs(u-u0))]=u0
    P=abs(np.exp(1j*2*np.pi*(u-u0)[:,None]*x[None,:]).sum(1))**2/n**2
    ip=np.argmin(abs(u-u0));iL=ip
    while iL>0 and P[iL-1]<P[iL]:iL-=1
    iR=ip
    while iR<len(u)-1 and P[iR+1]<P[iR]:iR+=1
    m=np.ones(len(u),bool);m[iL:iR+1]=False;return 10*np.log10(P[m].max())
def psl_2L(x,L,u0,ov=32):
    n=len(x);u=np.linspace(-1,1,ov*int(2*L)+1);d=u-u0
    P=abs(np.exp(1j*2*np.pi*d[:,None]*x[None,:]).sum(1))**2/n**2
    return 10*np.log10(P[abs(d)>2/L].max())
U0=(0,.5,.707,.9)
print("N=31, L=30: mean PSL over samples, two mainlobe definitions  [2/L-cut | null-based]")
st=pickle.load(open('store31b.pkl','rb'))
for key in [(0.1,0,1),(0.1,.25,1),(0.1,.5,1),(0.2,.5,1)]:
    X=st[key][::6][:100]
    print(f"  eps={key[0]} g={key[1]:4.2f}: "+"  ".join(f"{np.mean([psl_2L(x,30.,u) for x in X]):6.2f}|{np.mean([psl_null(x,30.,u) for x in X]):6.2f}" for u in U0))
print("\nN=101, L=100: [2/L-cut | null-based]")
ch=make_chain(101,100.,.5,.1)
for g in (0,.08):
    X,em,a=ch(g,1200,120,6,seed=5+int(g*100));X=X[:100]
    print(f"  g={g:4.2f}: "+"  ".join(f"{np.mean([psl_2L(x,100.,u,16) for x in X]):6.2f}|{np.mean([psl_null(x,100.,u,16) for x in X]):6.2f}" for u in U0),flush=True)
