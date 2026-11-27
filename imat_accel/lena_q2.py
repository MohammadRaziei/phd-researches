"""Does the parameter rule of IMAT.m (P0) change M1/M2/T2 on Lena?  P0/M1/M2 with the T0 and alpha of IMAT.m (no tuning) and T2+CG with several nu."""
import numpy as np, json
from lena_p0 import *
seeds=(0,1,2); out={}
def mk(s): return np.random.default_rng(s).random((R,C))<0.2
cfgs={
 "P0 (T0,alpha of IMAT.m)": lambda t0f,al: dict(method="plain",schedule="exp",lam=1.8,alpha=al,t0frac=t0f,maxit=40),
 "M2 CG (T0,alpha of IMAT.m)": lambda t0f,al: dict(method="cg",schedule="exp",lam=1.8,alpha=al,t0frac=t0f,maxit=40),
 "M1 Cheb (T0,alpha of IMAT.m)": lambda t0f,al: dict(method="cheb",schedule="exp",lam=1.8,alpha=al,t0frac=t0f,maxit=40),
 "T2+CG nu=1": lambda *a: dict(method="cg",schedule="residual",lam=1.8,nu=1.0,maxit=60),
 "T2+CG nu=0.5": lambda *a: dict(method="cg",schedule="residual",lam=1.8,nu=0.5,maxit=60),
 "T2+CG nu=0.2": lambda *a: dict(method="cg",schedule="residual",lam=1.8,nu=0.2,maxit=60),
}
rows={k:[] for k in cfgs}; rows["P0 (IMAT.m, own stop)"]=[]
for s in seeds:
    M=mk(s).astype(float); pr=Problem2D(M)
    h,info=run_p0_2d(pr,M); rows["P0 (IMAT.m, own stop)"].append(h)
    u1=np.abs(dctn((M*IMG*1.8),norm="ortho")).max(); t0f=info["T0"]/u1
    for k,f in cfgs.items():
        pr=Problem2D(M)
        try:
            r=run(pr,**f(t0f,info["alpha"])); rows[k].append([(float(a),float(b)) for a,b in r.hist])
        except Exception as e: rows[k].append([]); print(k,'ERR',e)
    print('seed',s,'done',flush=True)
def best_at(h,b):
    v=[x for p,x in h if p<=b]; return max(v) if v else np.nan
print("\nmean PSNR (dB) reached within budget of pairs")
print("%-24s %7s %7s %7s %7s"%("method","10.5","17.5","30","60"))
for k,v in rows.items():
    print("%-24s"%k," ".join("%7.2f"%np.mean([best_at(h,b) for h in v]) for b in (10.5,17.5,30,60)))
json.dump({k:v for k,v in rows.items()},open("results/lena_q2.json","w"),default=float)
