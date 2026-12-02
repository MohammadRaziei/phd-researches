"""Post-stop pruning by backward elimination (no sigma, no K).

After IMAT/RESCUE has stopped with support S (it usually holds all K true coefficients plus a few false ones), remove the weakest
coefficient |c_j| one at a time, refit by CG on the smaller support (warm start) and look at how much the residual grows:

    RSS_s   = ||y - A_S x_S||^2 on the current support (s = |S| coefficients),  sigma_hat^2 = RSS_s / (m - s)
    F_j     = (RSS_{s-1} - RSS_s) / sigma_hat^2          (~ chi^2_1 if the removed coefficient was pure noise, huge if it was signal)

The path stops at the first removal with F > thr (thr is a global constant, tuned once, like 2 ln N ~ 14); the support before that removal is
returned.  RSS needs no extra transform: for any x with CG residual r = b_S - F_S x   (b = A^T y),   RSS = ||y||^2 - x.b_S - x.r  (w = 1).
Every transform pair is counted in prob.pairs (1 for b, 1 per residual refresh, 1 per CG iteration).

prune_path() computes the whole path once up to fmax, so that several thresholds can be read off it with select().
"""
import numpy as np
from imat_accel import cg_support


def prune_path(prob, c, fmax=60.0, tol=1e-9, ncg=80):
    assert np.all(prob.w == 1.0), "RSS shortcut assumes unweighted samples"
    idx = np.flatnonzero(c)
    steps = []
    if len(idx) < 2: return steps
    b = prob.At(prob.y); yy = float(prob.y @ prob.y)

    def fit(idx, x):
        bS = b[idx]; r = bS - prob.Fmv(idx, x)
        x, r, _ = cg_support(prob, idx, x, r, None, tol, ncg, max(np.linalg.norm(bS), 1e-300))
        return x, float(yy - x @ bS - x @ r)

    x, rss = fit(idx, c[idx].copy())
    steps.append(dict(idx=idx.copy(), x=x.copy(), F=None, pairs=prob.pairs, rss=rss))
    while len(idx) > 1:
        j = int(np.argmin(np.abs(x))); keep = np.arange(len(idx)) != j
        idx2, x2 = idx[keep], x[keep]
        sig2 = rss / max(prob.m - len(idx), 1)
        x2, rss2 = fit(idx2, x2)
        F = (rss2 - rss) / sig2 if sig2 > 0 else np.inf
        steps[-1]["F"] = F                          # statistic of the removal that leads from steps[-1] to the next state
        steps.append(dict(idx=idx2.copy(), x=x2.copy(), F=None, pairs=prob.pairs, rss=rss2))
        idx, x, rss = idx2, x2, rss2
        if F > fmax: break
    return steps


def select(steps, thr, N):
    """State (support, coefficients) before the first removal with F > thr, and the total pairs spent (run + path up to and including that rejected removal)."""
    k = 0
    while k < len(steps) - 1 and steps[k]["F"] is not None and steps[k]["F"] <= thr: k += 1
    s = steps[k]; c = np.zeros(N); c[s["idx"]] = s["x"]
    spent = steps[k + 1]["pairs"] if k + 1 < len(steps) else s["pairs"]      # the rejected removal had to be fitted too
    return c, spent, k


def prune(prob, c, thr, **kw):
    """Convenience: path + select; returns (c_pruned, n_removed).  Pairs are added to prob.pairs."""
    steps = prune_path(prob, c, fmax=thr, **kw)
    if not steps: return c, 0
    c2, _, k = select(steps, thr, prob.N); return c2, k
