"""Random family (same 400 problems as rand_family.py): cost of fixed alpha values, written to ~/rand_alpha.json (needs test_pat)."""
import sys, json, numpy as np
sys.path.insert(0, "/home/claude/imat/papers/imat-r/codes")
from core import make_problem
import test_pat as T
ALPHAS = [0.05, 0.07, 0.1, 0.14, 0.2, 0.28, 0.4, 0.57, 0.8]
MAXIT, N = 200, 1024
rng = np.random.default_rng(12345); out = []
for n in range(400):                      # identical generator to rand_family.py (same problems)
    p = float(rng.uniform(0.2, 0.9)); rho = float(rng.uniform(0.05, 0.5)); K = max(5, int(rho * p * N))
    sup = "lowpass" if rng.random() < 0.3 else "random"; amp = "flat" if rng.random() < 0.7 else "geom"; mk = "burst" if (rng.random() < 0.2 and p <= 0.6) else "bernoulli"
    pr = make_problem(N=N, K=K, p=p, amp=amp, support=sup, mask_kind=mk, seed=int(rng.integers(1 << 30)))
    A = lambda c, pr=pr: pr.mask * pr._syn(pr.d * c); AH = lambda r, pr=pr: pr.d * pr._ana(pr.mask * r)
    row = []
    for a in ALPHAS:
        with np.errstate(all="ignore"): h = T.run(pr.y, A, AH, pr.p, a, MAXIT, pr.c_true, 40.0, "o2", "f1", "old")[0]
        row.append(h or MAXIT)
    out.append(row)
json.dump(out, open("/home/claude/rand_alpha.json", "w"))
