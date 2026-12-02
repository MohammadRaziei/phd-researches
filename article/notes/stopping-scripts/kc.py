import os
IMAT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "imat_accel")
import sys, json, numpy as np
sys.path.insert(0, IMAT_DIR)
from imat_accel import *
from config import SCEN, TEST
bk = json.load(open(os.path.join(IMAT_DIR, "results", "bench_kcap.json")))
def ev(sc, tgt, **kw):
    v = []
    for s in TEST:
        with np.errstate(all="ignore"):
            r = run(make_problem(seed=s, **sc), method="cg", schedule="residual", lam=1.8, maxit=300, target_db=tgt, **kw)
        v.append(r.pairs_to(tgt))
    v = np.array(v, float); ok = np.isfinite(v)
    return f"{ok.mean():.2f}/{np.median(v[ok]):.1f}" if ok.any() else "0.00/--"
FS = [0.75, 1.0, 1.25, 1.5]
print("cells success/median pairs; columns = Khat/K =", FS)
for n, (sc, tgt) in SCEN.items():
    if sc.get("amp") == "powerlaw": continue
    K = sc["K"]; nut = bk[n]["T2+M2 + cap"]["kw"]["nu"]
    cfgs = {"no cap, nu0clip": lambda k: dict(nu0clip=(0.7, 1.0, 1.4), esc=True),
            f"cap, nu={nut} (tuned)": lambda k: dict(nu=nut, kcap=k),
            "cap + nu0clip(.7,1,1.4)": lambda k: dict(nu0clip=(0.7, 1.0, 1.4), esc=True, kcap=k),
            "cap + nu0clip(.7,.3,1.4)": lambda k: dict(nu0clip=(0.7, 0.3, 1.4), esc=True, kcap=k),
            "cap + nu=1,esc,nu_up1.1": lambda k: dict(nu=1.0, esc=True, nu_up=1.1, kcap=k)}
    print(n)
    for cn, f in cfgs.items():
        print(f"  {cn:26s}", "  ".join(ev(sc, tgt, **f(max(1, int(round(x * K))))) if "no cap" not in cn or x == 1.0 else "      -     " for x in FS), flush=True)
