"""Shared evaluation harness: same scenarios and success/pair protocol as check_vs_repo.py, with cached problems.

Success = SNR reaches the scenario target within MAXIT transform pairs (oracle stop, noise-free, DCT, 1-D).
One iteration costs one pair.  Scenarios: the 7 of scenarios.SCEN plus the two dense ones of exp_accel.EXTRA.
"""
import os, sys
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "papers", "imat-r", "codes"))
sys.path.insert(0, REPO)
from scenarios import SCEN, TUNE                       # noqa: E402
import exp_accel as X                                  # noqa: E402
from core import make_problem                          # noqa: E402
from vo_imat_ext import solve_ext                      # noqa: E402

ALL = {**SCEN, **X.EXTRA}
ALPHAS = X.ALPHAS
MAXIT = 200
_cache = {}


def problem(scn, seed):
    key = (scn, seed)
    if key not in _cache:
        kw, tgt = ALL[scn]
        pr = make_problem(seed=seed, **kw)
        A = lambda c, pr=pr: pr.mask * pr._syn(pr.d * c)
        AH = lambda r, pr=pr: pr.d * pr._ana(pr.mask * r)
        _cache[key] = (pr.y, A, AH, pr.p, pr.c_true, tgt)
    return _cache[key]


def run(scn, seed, alpha, **cfg):
    """pairs needed to reach the target (None = failure within MAXIT)."""
    y, A, AH, p, c_true, tgt = problem(scn, seed)
    with np.errstate(all="ignore"):
        _, hit = solve_ext(y, A, AH, p, alpha, MAXIT, c_true=c_true, target=tgt, **cfg)
    return hit


def run_repo_rule(scn, seed, alpha, rule):
    """'1/p+safe' / 'HB+safe' from exp_accel (a residual safeguard on a closed-form step, no ramps)."""
    kw, tgt = ALL[scn]
    h, pairs = X.solve(make_problem(seed=seed, **kw), rule, alpha, True, maxit=MAXIT, target=tgt)
    return int(pairs) if h and h[-1] >= tgt else None


def score(results):
    """results: list of hit-or-None -> (success rate, mean pairs with failure = MAXIT, median pairs of successes)"""
    ok = [x for x in results if x is not None]
    return (len(ok) / len(results), float(np.mean([x if x is not None else MAXIT for x in results])),
            float(np.median(ok)) if ok else float("nan"))


def tune_alpha(scn, runner):
    """as in check_vs_repo.tuned_alpha: best success, then fewest mean pairs of successes, on the TUNE seeds."""
    best = None
    for al in ALPHAS:
        v = [runner(scn, sd, al) for sd in TUNE]
        key = (-np.mean([x is not None for x in v]), np.mean([x if x is not None else MAXIT for x in v]))
        if best is None or key < best[0]:
            best = (key, al)
    return best[1]
