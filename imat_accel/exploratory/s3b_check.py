import sys, numpy as np
sys.path.insert(0,"..")
from imat_accel import *
from bench import SCEN, TUNE, TEST, evaluate, score, ALPHAS
# (a) nu sweep on burst-loss variants (test seeds, T2+CG lam=1.8)
NUS=[0.8,0.9,1.0,1.1,1.2,1.3,1.4,1.6]
print("nu:                      "+" ".join(f"{n:>9}" for n in NUS))
for name,sc in {"S3b burst8 p.4 K30":dict(K=30,p=0.4,amp="flat",mask_kind="burst"),
                "burst4 p.4 K30":dict(K=30,p=0.4,amp="flat",mask_kind="burst",burst=4),
                "burst16 p.4 K30":dict(K=30,p=0.4,amp="flat",mask_kind="burst",burst=16),
                "burst8 p.3 K30":dict(K=30,p=0.3,amp="flat",mask_kind="burst"),
                "burst8 p.5 K30":dict(K=30,p=0.5,amp="flat",mask_kind="burst")}.items():
    row=[]
    for nu in NUS:
        v=evaluate("run",dict(method="cg",schedule="residual",lam=1.8,nu=nu),sc,TEST,40); ok=np.isfinite(v)
        row.append(f"{np.median(v[ok]):4.1f}/{ok.mean():.0%}" if ok.any() else "  fail ")
    print(f"{name:24s}"+" ".join(f"{r:>9s}" for r in row),flush=True)
# (b) fairness: finer alpha grid for P0 and M0 (same fineness as the nu grid, sqrt(2) steps)
AF=[0.05,0.07,0.1,0.14,0.2,0.28,0.4,0.57,0.8]
G={"P0 coarse a":[("run",dict(method="plain",lam=1.8,alpha=a)) for a in ALPHAS],
   "P0 fine a":[("run",dict(method="plain",lam=1.8,alpha=a)) for a in AF],
   "M0 coarse a":[("run",dict(method="plain",lam="richardson",alpha=a)) for a in ALPHAS],
   "M0 fine a":[("run",dict(method="plain",lam="richardson",alpha=a)) for a in AF]}
print("\n"+f"{'scenario':26s}"+"".join(f"{n:>16s}" for n in G))
for sn,(scen,tgt) in SCEN.items():
    row=[]
    for gn,g in G.items():
        k,kw=min(g,key=lambda e: score(evaluate(e[0],e[1],scen,TUNE,tgt))); v=evaluate(k,kw,scen,TEST,tgt); ok=np.isfinite(v)
        row.append(f"{np.median(v[ok]):5.1f}({ok.mean():3.0%})" if ok.any() else "fail")
    print(f"{sn:26s}"+"".join(f"{r:>16s}" for r in row),flush=True)
