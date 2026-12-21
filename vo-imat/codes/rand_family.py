"""Random problem family -> per-problem best kappa (oracle) vs best fixed kappa.  Step A of the kappa-regression plan.
cost = pairs to 40 dB (failure = MAXIT).  Method: o2f1 + old safeguard, alpha_i = min(0.8, kappa ln(1/rho_i))."""
import sys, json, numpy as np
sys.path.insert(0, "/home/claude/imat/papers/imat-r/codes")
from core import make_problem
import test_pat as T

NP, SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 400, 12345
KAPS = [0.03, 0.05, 0.07, 0.1, 0.14, 0.18, 0.25, 0.35]
MAXIT, N = 200, 1024
rng = np.random.default_rng(SEED); rows = []
for n in range(NP):
    p = float(rng.uniform(0.2, 0.9)); rho = float(rng.uniform(0.05, 0.5)); K = max(5, int(rho * p * N))
    sup = "lowpass" if rng.random() < 0.3 else "random"; amp = "flat" if rng.random() < 0.7 else "geom"; mk = "burst" if (rng.random() < 0.2 and p <= 0.6) else "bernoulli"
    pr = make_problem(N=N, K=K, p=p, amp=amp, support=sup, mask_kind=mk, seed=int(rng.integers(1 << 30)))
    A = lambda c, pr=pr: pr.mask * pr._syn(pr.d * c); AH = lambda r, pr=pr: pr.d * pr._ana(pr.mask * r)
    cost = []
    for k in KAPS:
        with np.errstate(all="ignore"): h = T.run(pr.y, A, AH, pr.p, 0.1, MAXIT, pr.c_true, 40.0, "o2", "f1", f"old kap{k}")[0]
        cost.append(h or MAXIT)
    rows.append(dict(p=pr.p, rho=K / (pr.p * N), K=K, lowpass=int(sup == "lowpass"), geom=int(amp == "geom"), burst=int(mk == "burst"), cost=cost))
json.dump(rows, open("/home/claude/rand_family.json", "w"))
C = np.array([r["cost"] for r in rows], float); print("problems", len(rows))
print("mean pairs by fixed kappa:", {k: round(float(C[:, i].mean()), 1) for i, k in enumerate(KAPS)})
print("success by fixed kappa  :", {k: round(float((C[:, i] < MAXIT).mean()), 3) for i, k in enumerate(KAPS)})
ib = int(np.argmin(C.mean(0))); print(f"best fixed kappa = {KAPS[ib]}  mean {C[:, ib].mean():.1f}  |  oracle per-problem kappa: mean {C.min(1).mean():.1f}  success {(C.min(1) < MAXIT).mean():.3f}")
print("fraction of problems where every kappa fails:", round(float((C.min(1) >= MAXIT).mean()), 3))
