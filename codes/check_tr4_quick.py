import numpy as np, sys
q=int(sys.argv[1]); k=int(sys.argv[2]); steps=int(sys.argv[3])
rng=np.random.default_rng(3)
chi=np.zeros(q,dtype=np.int8)
for t in range(1,q): chi[(t*t)%q]=1
chi=np.where(chi==1,1,-1).astype(np.int8); chi[0]=0
idx=np.arange(q)
def A(S): S=np.asarray(S); return chi[(S[None,:]-S[:,None])%q].astype(float)
def tr4(S): M=A(S); M2=M@M; return float((M2*M2).sum())/k**3
def lam(S):
    w,V=np.linalg.eigh(1j*A(S)); i=np.argmax(np.abs(w)); return abs(w[i]),V[:,i]
S0=list(rng.choice(q,k,replace=False))
print("q=%d k=%d random tr/k^3=%.2f"%(q,k,tr4(S0)))
# climb on lambda_max
S=S0.copy(); l,v=lam(S)
for _ in range(steps):
    m=np.zeros(q,bool); m[S]=True; out=idx[~m]
    ov=np.abs(chi[(np.array(S)[None,:]-out[:,None])%q].astype(float)@v)
    T=S.copy(); T[int(np.argmin(np.abs(v)))]=out[np.argmax(ov)]; l2,v2=lam(T)
    if l2>=l: S,l,v=T,l2,v2
print("  climb(lambda_max): tr/k^3=%.2f"%tr4(S))
# climb on tr(A^4) directly
S=S0.copy(); t=tr4(S)
for _ in range(steps):
    m=np.zeros(q,bool); m[S]=True; out=idx[~m]
    _,v=lam(S)
    ov=np.abs(chi[(np.array(S)[None,:]-out[:,None])%q].astype(float)@v)
    cand=out[np.argsort(-ov)[:6]]; rem=np.argsort(np.abs(v))[:4]
    bt,bT=t,None
    for c in cand:
        for r in rem:
            T=S.copy(); T[int(r)]=c; tt=tr4(T)
            if tt>bt: bt,bT=tt,T
    if bT is None: break
    S,t=bT,bt
print("  climb(tr):         tr/k^3=%.2f"%t)
