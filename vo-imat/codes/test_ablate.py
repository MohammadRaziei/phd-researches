"""Ablation on a random problem family (400 problems, noise-free, N=1024) + a residual-based stopping-rule check.
Every variant picks its own free parameters on half A, and is reported on half B."""
import sys, itertools, json, numpy as np
sys.path.insert(0, "/home/claude/imat/papers/imat-r/codes")
from core import make_problem
import test_pat as T
MAXIT, N = 200, 1024
rng = np.random.default_rng(12345); P = []
for n in range(400):
    p = float(rng.uniform(0.2, 0.9)); rho = float(rng.uniform(0.05, 0.5)); K = max(5, int(rho * p * N))
    sup = "lowpass" if rng.random() < 0.3 else "random"; amp = "flat" if rng.random() < 0.7 else "geom"; mk = "burst" if (rng.random() < 0.2 and p <= 0.6) else "bernoulli"
    pr = make_problem(N=N, K=K, p=p, amp=amp, support=sup, mask_kind=mk, seed=int(rng.integers(1 << 30)))
    P.append((pr.y, (lambda c, pr=pr: pr.mask * pr._syn(pr.d * c)), (lambda r, pr=pr: pr.d * pr._ana(pr.mask * r)), pr.p, pr.c_true))
idx = np.random.default_rng(1).permutation(400); IA, IB = idx[:200], idx[200:]
KAPS, ETAS, ALPHAS = (0.07, 0.1, 0.14, 0.18), (0.7, 0.85, 1.0), (0.05, 0.07, 0.1, 0.14, 0.2, 0.28, 0.4, 0.57, 0.8)

def costs(edge, bmap, eta, kap, alpha):
    T.EDGE = edge; sg = f"fix{eta}" + (f" kap{kap}" if kap else ""); out = []
    for y, A, AH, p, c_true in P:
        with np.errstate(all="ignore"): h = T.run(y, A, AH, p, alpha, MAXIT, c_true, 40.0, "o2", bmap, sg)[0]
        out.append(h or MAXIT)
    return np.array(out, float)

VARIANTS = {   # name: (edge, bmap, eta grid, auto-alpha?)
    "full (vo-new)": ("new", "f1", ETAS, True), "- corrected edge b": ("old", "f1", ETAS, True), "- beta/(1+beta)": ("new", "raw", ETAS, True),
    "- eta (eta=1)": ("new", "f1", (1.0,), True), "- auto alpha (fixed alpha)": ("new", "f1", ETAS, False), "o2 as in paper (all four off)": ("old", "raw", (1.0,), False)}
best = {}
for name, (edge, bmap, etas, auto) in VARIANTS.items():
    res = {}
    for eta in etas:
        for par in (KAPS if auto else ALPHAS):
            res[(eta, par)] = costs(edge, bmap, eta, par if auto else None, 0.1 if auto else par)
    k = min(res, key=lambda q: res[q][IA].mean()); c = res[k]
    best[name] = (k, c)
    print(f"{name:32s} chosen(eta,{'kappa' if auto else 'alpha'})={k}   B: mean pairs {c[IB].mean():6.1f}  success {(c[IB] < MAXIT).mean():.3f}   [A: {c[IA].mean():.1f} / {(c[IA] < MAXIT).mean():.3f}]", flush=True)

# --- stopping rule check for the full method with its chosen parameters
(eta, kap), cfull = best["full (vo-new)"]; T.EDGE = "new"; rels, snrs = [], []
for y, A, AH, p, c_true in P:
    with np.errstate(all="ignore"): T.run(y, A, AH, p, 0.1, MAXIT, c_true, 40.0, "o2", "f1", f"fix{eta} kap{kap}")
    h, _, _, snr, _ = T.run(y, A, AH, p, 0.1, MAXIT, c_true, 40.0, "o2", "f1", f"fix{eta} kap{kap}")
    rels.append(list(T.LAST_REL)); snrs.append(snr)
print("\nstopping rule: stop at first k>=1 with ||y-Ac_k||/||y|| < tol.  (oracle = error >= 40 dB vs true c)")
print("tol     triggered  at-stop SNR>=40dB   median pairs(stop)  median pairs(oracle, solved)  false-stop(<30dB)")
solved = cfull < MAXIT
for tol in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3):
    ks = []
    for r in rels:
        k = next((k for k in range(1, len(r)) if r[k] < tol), None); ks.append(k)
    trig = np.array([k is not None for k in ks]); s_at = np.array([snrs[i][k - 1] if k is not None else np.nan for i, k in enumerate(ks)])
    ok = trig & (s_at >= 40); bad = trig & (s_at < 30)
    print(f"{tol:6.0e}  {trig.mean():.3f}      {ok.sum()/max(trig.sum(),1):.3f}               {np.median([k for k in ks if k is not None]) if trig.any() else float('nan'):6.1f}              {np.median(cfull[solved]):6.1f}                        {bad.sum()/max(trig.sum(),1):.3f}")
