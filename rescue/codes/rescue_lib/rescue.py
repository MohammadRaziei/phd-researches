"""RESCUE and its two reduced forms.

    RESCUE-C   core iteration only: threshold proportional to the residual norm, conjugate gradients on the
               support when it repeats, stop on the relative change of the coefficients      (Section III)
    RESCUE-1P  one pass = core + stepwise refinement (backward elimination with an F-test, forward growth) (Section IV)
    RESCUE     two passes: the unexplained fraction rho of pass 1 sets, through a smooth step, how far the
               threshold of a second pass is lowered                                          (Section V)

None of them needs the sparsity K or the noise level; all constants are in :class:`RescueConfig` and are the same
in every experiment.  Cost is counted in transform pairs (see :mod:`rescue_lib.problem`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cg import cg_on_support
from .problem import Problem, Result


@dataclass(frozen=True)
class RescueConfig:
    # core iteration (Section III)
    nu: float = 1.0                 # threshold constant: tau = step * kappa_nu * beta * ||r||
    step: float = 1.0               # data-step size lambda
    stop_tol: float = 0.01          # stop when ||dc|| / (||y|| / sqrt(p)) < stop_tol
    max_iter: int = 150             # per pass
    core_cg_steps: int = 30         # CG steps when the support repeats
    core_cg_tol: float = 1e-3       # relative residual of those CG steps
    use_cg: bool = True             # False: threshold + stop only (ablation)
    # stepwise refinement (Section IV)
    level: float = 5.0              # F-test level  a ln(N / s)
    fit_cg_steps: int = 80          # CG steps of every least-squares fit in the refinement
    fit_cg_tol: float = 1e-3        # relative residual of those fits (also the floor of sigma-hat)
    batch_rounds: int = 10
    gate: float = 5.0               # exact backward step is skipped if the weakest coefficient has F > gate * level
    f_cap: float = 60.0             # cap of the exact-step level
    growth_rounds: int = 3
    # second pass (Section V)
    beta_min: float = 0.5           # lowest threshold factor
    rho_lo: float = 0.3             # beta* = 1 below this unexplained fraction
    rho_hi: float = 0.6             # beta* = beta_min above this one
    ramp: float | None = 0.1        # second-pass decay exp(-ramp (i-1)) down to beta*; None: no ramp (ablation)
    support_cap: float = 0.5        # in a lowered pass the support is limited to support_cap * m coefficients


# ---------------------------------------------------------------------------------------------------------
# Section III: the core iteration
# ---------------------------------------------------------------------------------------------------------
def threshold_constant(prob: Problem, nu: float = 1.0) -> float:
    """kappa_nu = nu sqrt(2 ln N) sqrt((1 - p) / N); for p > 0.5, sqrt(1 - p) is replaced by sqrt(0.7)."""
    kappa = nu * np.sqrt(2 * np.log(prob.N)) * np.sqrt((1 - prob.p) / prob.N)
    if 0.5 < prob.p < 1:
        kappa *= np.sqrt(0.7 / (1 - prob.p))
    return kappa


def run_core(prob: Problem, beta_star: float, cfg: RescueConfig, history=None):
    """One pass of the residual-scaled threshold iteration.  Returns ``(c, stopped)``.

    beta_star = 1 is the first pass (tau_i = lambda kappa ||r||).  For beta_star < 1 the pass is *lowered*:
    beta_i = max(beta_star, exp(-ramp (i-1))), the support is capped at support_cap * m coefficients and the
    stop is only checked once beta_i has reached beta_star.
    """
    n, m = prob.N, prob.m
    c = np.zeros(n)
    support = np.zeros(n, bool)
    stable, solved, rhs, stopped = 0, False, None, False
    kappa = threshold_constant(prob, cfg.nu)
    cap = int(m * cfg.support_cap)
    lowered = beta_star < 1.0
    y_scale = np.linalg.norm(prob.y) / np.sqrt(prob.p)
    for k in range(1, cfg.max_iter + 1):
        g, r = prob.gradient(c)
        u = c + cfg.step * g
        if not lowered:
            beta = 1.0
        elif cfg.ramp:
            beta = max(beta_star, np.exp(-cfg.ramp * (k - 1)))
        else:
            beta = beta_star
        keep = np.abs(u) > cfg.step * kappa * beta * np.linalg.norm(r)
        if lowered and keep.sum() > cap:
            keep = np.zeros(n, bool)
            keep[np.argpartition(-np.abs(u), cap)[:cap]] = True
        c_new = np.where(keep, u, 0.0)
        if not np.isfinite(u).all():
            break
        new_support = c_new != 0
        if (new_support != support).any():
            stable, solved = 0, False
        else:
            stable += 1
        c_prev, c, support = c, c_new, new_support
        idx = np.flatnonzero(support)
        if cfg.use_cg and stable >= 1 and len(idx) and not solved:
            g, _ = prob.gradient(c)
            if rhs is None:
                rhs = prob.adjoint(prob.y)
            callback = None
            if history is not None:
                def callback(x, idx=idx):
                    full = np.zeros(n)
                    full[idx] = x
                    history.append((prob.pairs, prob.snr(full)))
            x, _, _ = cg_on_support(prob, idx, c[idx], g[idx], cfg.core_cg_tol, cfg.core_cg_steps,
                                    np.linalg.norm(rhs[idx]), callback)
            c[idx] = x
            solved = True
        if history is not None:
            history.append((prob.pairs, prob.snr(c)))
        if (not lowered or beta <= beta_star + 1e-12) and np.linalg.norm(c - c_prev) / y_scale < cfg.stop_tol:
            stopped = True
            break
        if np.linalg.norm(r) <= 1e-12 * np.linalg.norm(prob.y):
            break
    return c, stopped


# ---------------------------------------------------------------------------------------------------------
# Section IV: stepwise refinement (least-squares refit, backward elimination, forward growth)
# ---------------------------------------------------------------------------------------------------------
def _make_fit(prob: Problem, cfg: RescueConfig):
    """Least-squares fit on a support by CG.  Returns ``fit(idx, x0) -> (x, rss)``; RSS = ||y||^2 - x.b - x.r needs no
    extra transform (b = A_S^T y, r = CG residual)."""
    b = prob.adjoint(prob.y)
    yy = float(prob.y @ prob.y)

    def fit(idx, x0):
        b_s = b[idx]
        r = b_s - prob.gram_apply(idx, x0)
        x, r, _ = cg_on_support(prob, idx, x0, r, cfg.fit_cg_tol, cfg.fit_cg_steps, max(np.linalg.norm(b_s), 1e-300))
        return x, float(yy - x @ b_s - x @ r)

    return fit


def _backward_batch(prob, fit, idx, x, rss, floor, cfg):
    """Repeatedly drop every coefficient whose (approximate) F-statistic is below the level, then refit."""
    n, m = prob.N, prob.m
    for _ in range(cfg.batch_rounds):
        s = len(idx)
        sigma2 = max(rss, floor) / max(m - s, 1)
        if sigma2 <= 0:
            break
        drop = m / n * x ** 2 / sigma2 <= cfg.level * np.log(n / s)
        if not drop.any() or drop.all():
            break
        idx, x = idx[~drop], x[~drop]
        x, rss = fit(idx, x)
    return idx, x, rss


def _backward_exact(prob, fit, idx, x, rss, floor, cfg):
    """Remove the weakest coefficient, refit and test the exact F-statistic; stop at the first rejected removal."""
    n, m = prob.N, prob.m
    s = len(idx)
    sigma2 = max(rss, floor) / max(m - s, 1)
    if s < 2 or sigma2 <= 0:
        return idx, x, rss
    if (m / n * x ** 2 / sigma2).min() / (cfg.level * np.log(n / s)) > cfg.gate:
        return idx, x, rss          # the weakest coefficient is clearly significant: nothing to test
    while len(idx) > 1:
        level = cfg.level * np.log(n / len(idx))
        weakest = int(np.argmin(np.abs(x)))
        keep = np.arange(len(idx)) != weakest
        idx2, x2 = idx[keep], x[keep]
        sigma2 = max(rss, floor) / max(m - len(idx), 1)
        x2, rss2 = fit(idx2, x2)
        f_stat = (rss2 - rss) / sigma2 if sigma2 > 0 else np.inf
        if f_stat > min(level, cfg.f_cap):
            break
        idx, x, rss = idx2, x2, rss2
    return idx, x, rss


def refine(prob: Problem, c0, beta_star: float, cfg: RescueConfig):
    """Stepwise refinement of a support: LS refit, backward elimination (batch, then exact), forward growth.

    Growth adds every excluded coefficient with |(A^T r)_j| > beta_star * kappa * ||r|| and repeats the elimination;
    at most ``growth_rounds`` rounds.  Returns ``(c, rss)``.
    """
    n = prob.N
    fit = _make_fit(prob, cfg)
    floor = (cfg.fit_cg_tol * np.linalg.norm(prob.y)) ** 2
    kappa = threshold_constant(prob, cfg.nu) * beta_star
    idx = np.flatnonzero(c0)
    x, rss = fit(idx, c0[idx].copy())
    idx, x, rss = _backward_batch(prob, fit, idx, x, rss, floor, cfg)
    idx, x, rss = _backward_exact(prob, fit, idx, x, rss, floor, cfg)
    for _ in range(cfg.growth_rounds):
        c = np.zeros(n)
        c[idx] = x
        g, r = prob.gradient(c)
        candidates = np.flatnonzero((np.abs(g) > kappa * np.linalg.norm(r)) & (c == 0))
        if len(candidates) == 0:
            break
        idx2 = np.concatenate([idx, candidates])
        x2 = np.concatenate([x, g[candidates]])
        x2, rss2 = fit(idx2, x2)
        idx2, x2, rss2 = _backward_batch(prob, fit, idx2, x2, rss2, floor, cfg)
        idx2, x2, rss2 = _backward_exact(prob, fit, idx2, x2, rss2, floor, cfg)
        unchanged = np.array_equal(np.sort(idx2), np.sort(idx))
        idx, x, rss = idx2, x2, rss2
        if unchanged:
            break
    c = np.zeros(n)
    c[idx] = x
    return c, rss


# ---------------------------------------------------------------------------------------------------------
# Section V: the unexplained fraction, f and beta*
# ---------------------------------------------------------------------------------------------------------
def smoothstep(t: float) -> float:
    """f(t) = 3 t^2 - 2 t^3 on [0, 1] (0 below, 1 above): continuous with a continuous derivative."""
    t = min(max(t, 0.0), 1.0)
    return 3 * t * t - 2 * t ** 3


def beta_star(rho: float, cfg: RescueConfig = RescueConfig()) -> float:
    """beta*(rho) = 1 - (1 - beta_min) f((rho - rho_lo) / (rho_hi - rho_lo))."""
    return 1.0 - (1.0 - cfg.beta_min) * smoothstep((rho - cfg.rho_lo) / (cfg.rho_hi - cfg.rho_lo))


# ---------------------------------------------------------------------------------------------------------
# The three algorithms
# ---------------------------------------------------------------------------------------------------------
def _pass(prob: Problem, beta: float, cfg: RescueConfig, need_rss: bool):
    """Core iteration + refinement.  Returns ``(c, rss, stopped)`` (rss is None unless need_rss)."""
    c0, stopped = run_core(prob, beta, cfg)
    if np.count_nonzero(c0) >= 2:
        c, rss = refine(prob, c0, beta, cfg)
    else:                                   # nothing to refine: report the data misfit of the core output
        c = c0
        rss = float(np.sum((prob.y - prob.forward(c0)) ** 2)) if need_rss else None
    return c, rss, stopped


def rescue_c(prob: Problem, cfg: RescueConfig = RescueConfig(), history=None) -> Result:
    """RESCUE-C: the core iteration only (no refinement, no second pass)."""
    prob.reset_cost()
    c, stopped = run_core(prob, 1.0, cfg, history)
    return Result(c=c, stopped=stopped, pairs=prob.pairs)


def rescue_1p(prob: Problem, cfg: RescueConfig = RescueConfig()) -> Result:
    """RESCUE-1P: one pass of the core iteration followed by the stepwise refinement."""
    prob.reset_cost()
    c, rss, stopped = _pass(prob, 1.0, cfg, need_rss=True)
    rho = min(max(rss / float(prob.y @ prob.y), 0.0), 1.0)
    return Result(c=c, stopped=stopped, pairs=prob.pairs, info=dict(rho=rho, second_pass=False))


def rescue(prob: Problem, cfg: RescueConfig = RescueConfig()) -> Result:
    """RESCUE: two passes.  The second pass runs only if rho = RSS / ||y||^2 of pass 1 is above ``rho_lo``."""
    prob.reset_cost()
    c, rss, stopped = _pass(prob, 1.0, cfg, need_rss=True)
    rho = min(max(rss / float(prob.y @ prob.y), 0.0), 1.0)
    beta = beta_star(rho, cfg)
    second = 1.0 - beta >= 1e-3
    if second:
        c, _, stopped = _pass(prob, beta, cfg, need_rss=False)
    return Result(c=c, stopped=stopped, pairs=prob.pairs, info=dict(rho=rho, beta_star=beta, second_pass=second))
