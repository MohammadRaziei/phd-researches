import numpy as np, sys
q=int(sys.argv[1]); k=int(sys.argv[2]); steps=int(sys.argv[3]); seed=int(sys.argv[4])
rng=np.random.default_rng(seed)
# Legendre symbol table
chi=np.zeros(q,dtype=np.int8)
for t in range(1,q): chi[(t*t)%q]=1
chi=np.where(chi==1,1,-1).astype(np.int8); chi[0]=0
idx=np.arange(q)
def Xs(S):
    S=np.asarray(S); return chi[(S[None,:]-S[:,None])%q].astype(float)   # [chi(l-k)]_{k,l}
def delta_vec(S):
    X=Xs(S); w,V=np.linalg.eigh(1j*X)
    i=np.argmax(np.abs(w)); return abs(w[i])/np.sqrt(q), V[:,i]
S=list(rng.choice(q,k,replace=False)); d,v=delta_vec(S)
d0=d
for _ in range(steps):
    inS=np.zeros(q,bool); inS[S]=True
    out=idx[~inS]
    # overlap of outside vertex w with top eigenvector
    Xo=chi[(np.array(S)[None,:]-out[:,None])%q].astype(float)   # chi(s-w)
    ov=np.abs(Xo@v)
    w=out[np.argmax(ov)]; j=int(np.argmin(np.abs(v)))
    T=S.copy(); T[j]=w
    d2,v2=delta_vec(T)
    if d2>=d: S,d,v=T,d2,v2
print("q=%d k=%d start delta=%.4f  final delta_S=%.4f"%(q,k,d0,d))
# direct check on explicit Phi of Construction 1
qr=sorted({(t*t)%q for t in range(1,q)}); s=np.array([0]+qr)         # s_0=0 plus (q-1)/2 residues
assert len(s)==(q+1)//2
D=np.diag(np.r_[1/np.sqrt(q), np.sqrt(2/q)*np.ones((q-1)//2)])
Phi=D@np.exp(2j*np.pi*np.outer(s,np.arange(q))/q)
sv=np.linalg.svd(Phi[:,S],compute_uv=False)**2
print("  explicit Phi: sigma_min^2=%.4f sigma_max^2=%.4f  => delta=%.4f"%(sv.min(),sv.max(),max(1-sv.min(),sv.max()-1)))
print("  columns unit norm:",np.allclose(np.linalg.norm(Phi,axis=0),1), " q%4=",q%4)
