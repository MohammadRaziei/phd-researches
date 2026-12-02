import json, sys, numpy as np
ORACLE = dict(A1=0.938, B=0.888, A2=0.938)   # tab_oracle (A2 uses A1's setting)
MARGIN = 0.02
rng = np.random.default_rng(0)
def boot_ci(d, lo=5, hi=95, n=10000):
    d = np.asarray(d); idx = rng.integers(0, len(d), (n, len(d)))
    b = d[idx].mean(1); return np.percentile(b, [lo, hi])
def load(tag):
    return [json.loads(l) for l in open(f"exp4_{tag}.log")]
METHODS = ["batch_t4","batch_t3","batch_t2","sub2","sub5","sub10","mb_noema","egraphs"]
def report(tag):
    R = load(tag); thr = 0.95*ORACLE[tag]; n = len(R)
    print(f"\n=== {tag}  ({n} seeds, failure = CAR < {thr:.3f}) ===")
    print(f"{'method':10s} {'CAR':>6s} {'fail':>5s} {'t_med[s]':>9s} {'speedup vs batch_t4':>20s}   {'dCAR vs batch_t4 [90% CI]':>28s}  TOST(±{MARGIN})")
    base_t = np.array([r["batch_t4"]["time"] for r in R]); base_c = np.array([r["batch_t4"]["car"] for r in R])
    for m in METHODS:
        c = np.array([r[m]["car"] for r in R]); t = np.array([r[m]["time"] for r in R])
        fail = int((c < thr).sum()); sp = np.median(base_t/t)
        d = c - base_c; lo, hi = boot_ci(d)
        eq = "equiv" if (lo > -MARGIN and hi < MARGIN) else "inconclusive"
        if m == "batch_t4": eq = "-"
        print(f"{m:10s} {c.mean():6.3f} {fail:2d}/{n:<2d} {np.median(t):9.2f} {sp:19.1f}x   {d.mean():+.3f} [{lo:+.3f},{hi:+.3f}]   {eq}")
    # e-graphs vs best subsample, per-seed time ratio
    for s in ("sub2","sub5","sub10"):
        ts = np.array([r[s]["time"] for r in R]); te = np.array([r["egraphs"]["time"] for r in R])
        print(f"  e-graphs time / {s} time (median per-seed): {np.median(te/ts):.2f}x")
for tag in sys.argv[1:]: report(tag)
