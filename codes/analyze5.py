import json, sys, numpy as np
ORACLE = dict(A1=0.938, B=0.888, A2=0.938); rng = np.random.default_rng(0)
def ci(d):
    d=np.asarray(d); b=d[rng.integers(0,len(d),(10000,len(d)))].mean(1); return np.percentile(b,[5,95])
M=["batch_t4","prune","sub5","warm5","warm5_r3"]
for tag in sys.argv[1:]:
    R=[json.loads(l) for l in open(f"exp5_{tag}.log")]; n=len(R); thr=.95*ORACLE[tag]
    bt=np.array([r["batch_t4"]["time"] for r in R]); bc=np.array([r["batch_t4"]["car"] for r in R])
    print(f"\n== {tag} ({n} seeds, fail: CAR<{thr:.3f})")
    for k in M:
        c=np.array([r[k]["car"] for r in R]); t=np.array([r[k]["time"] for r in R]); lo,hi=ci(c-bc)
        print(f"{k:10s} CAR {c.mean():.3f} fail {(c<thr).sum():2d}/{n}  t_med {np.median(t):5.2f}s  speedup {np.median(bt/t):4.1f}x  dCAR {np.mean(c-bc):+.3f} [{lo:+.3f},{hi:+.3f}]")
    # exactness of prune
    ex = max(abs(r["prune"]["car"]-r["batch_t4"]["car"]) for r in R); ep = all(r["prune"]["epochs"]==r["batch_t4"]["epochs"] for r in R)
    print(f"prune vs batch: max |dCAR| = {ex:.4f}, same epochs in all seeds: {ep}")
