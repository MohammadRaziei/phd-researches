"""Parametrised VO-IMAT, plus control rules that replace the heuristic ramps by analytic quantities.

solve_ext() reproduces vo_imat.vo_imat(method='vo') when called with its defaults (checked by selftest()).

Constants of the article's controller and their names here
    0.1  delta            q = clip((1+delta-rho)/delta, 0, 1)            (residual-growth tolerance)
    0.5  rate             theta <- theta + rate (q - theta)
    0.5  shrink           eta   <- min(1, eta (shrink + (grow-shrink) q))  (0.5 + 0.7 q  ==  shrink 0.5, grow 1.2)
    0.7  grow - shrink
    0.8  gate_end         momentum gate kappa(s) reaches 0 at s = gate_end * p; also the cap of s in beta_2
    0.4  gate_end*(1-gate_start_frac)   width of the gate ramp (gate_start_frac = 0.5 gives 0.4)
    0.9  t0frac           T0 = t0frac * max|u_1|          (not in the article's list, but a constant all the same)

Alternative rules (all free: they use only vectors that the iteration already has)
    momentum = 'ramp'            the article's theta * kappa(s) * beta_2
               'restart'         kappa(s) * beta_2 * 1[<g, c_{i-1}-c_{i-2}> >= 0]   (gradient restart, O'Donoghue-Candes)
               'restart_nogate'  beta_2(min(s, gate_end p)) * 1[...]                  (no kappa ramp)
               'none'            beta = 0
    gate_t = (t0, t1)  replaces the s-gate by a ramp on t = sqrt(beta_2) = predicted heavy-ball rate (kappa = 1 for t <= t0, 0 for t >= t1)
    sym = True           (with gate_t) Jacobi law also for s > p: momentum stays available when the support is denser than the sampling
    fade = 'step' | 'step_eta'   gamma (and eta) -> 1 as kappa -> 0: with the gate closed the iteration IS plain IMAT (step 1, no momentum)
    step_one = True      first-order step 1 (plain IMAT) instead of the Richardson step 1/(p+s-2ps); momentum / eta unchanged
    eta_rule = 'ramp'            the article's eta
               'none'            eta = 1
               'spectral'        eta = min(1, (a+b) / qhat),   qhat = max of the last two Rayleigh quotients
                                 ||A d||^2/||d||^2,  d = c_{i-1}-c_{i-2},  A d = r_{i-2} - r_{i-1}  (no extra transform)
                                 and a+b = 2(p+s-2ps).  Stability of the heavy ball needs lambda_max < (a+b)/eta.
"""
import numpy as np


def solve_ext(y, A, AH, p, alpha, n_iter, *, momentum="ramp", eta_rule="ramp",
              delta=0.1, rate=0.5, shrink=0.5, grow=1.2, gate_end=0.8, gate_start_frac=0.5,
              t0frac=0.9, s_cap=0.95, gate_t=None, sym=False, fade=None, step_one=False, step_mix=None, rich_iters=None, c_true=None, target=None, trace=None):
    """Returns (c, hit).  hit = number of iterations (= transform pairs) after which SNR >= target, or None.
    If c_true and target are given the run stops there (oracle stop, as in check_vs_repo.py)."""
    N = AH(y).size
    c = prev = np.zeros(N)
    r_old, eta, theta, T0 = np.inf, 1.0, 0.0, None
    r_pp, rq_last = None, None
    start = gate_start_frac * gate_end
    ctn = None if c_true is None else np.linalg.norm(c_true)
    need_q = momentum == "ramp" or eta_rule == "ramp"

    for i in range(1, n_iter + 1):
        r = y - A(c)
        g = AH(r)
        s = np.count_nonzero(c) / N
        d = c - prev

        rq = None                                   # Rayleigh quotient of A^H A on the last move, free of charge
        if r_pp is not None:
            dd = float(d @ d)
            if dd > 0:
                dr = r_pp - r
                rq = float(dr @ dr) / dd
        qhat = None if rq is None else (rq if rq_last is None else max(rq, rq_last))
        rq_last = rq if rq is not None else rq_last
        r_pp = r

        # --- the article's ramps -------------------------------------------------
        if need_q:
            r_norm = np.linalg.norm(r)
            q = 1.0 if not np.isfinite(r_old) else float(np.clip((1 + delta - r_norm / r_old) / delta, 0.0, 1.0))
            r_old = r_norm
            eta_ramp = min(1.0, eta * (shrink + (grow - shrink) * q))
            theta += rate * (q - theta)
        else:
            eta_ramp = 1.0

        # --- momentum ---------------------------------------------------------------
        if gate_t is None:
            s_t = min(s, gate_end * p)
            b2 = s_t * (1 - p) / (p * (1 - s_t))
            kappa = float(np.clip((gate_end * p - s) / ((gate_end - start) * p), 0.0, 1.0))
        else:                                       # gate on the predicted heavy-ball rate rho_2 = t = sqrt(beta_2): p-free
            t0, t1 = gate_t
            if sym:                                 # Jacobi law for s > p too: t = min(u,v)/max(u,v), u^2 = p(1-s), v^2 = s(1-p)
                u_, v_ = np.sqrt(p * (1 - min(s, 0.999))), np.sqrt(min(s, 0.999) * (1 - p))
                t = min(u_, v_) / max(u_, v_)
                b2 = t * t
            else:
                b2 = s * (1 - p) / (p * (1 - s)) if s < p else np.inf
                t = np.sqrt(b2)
            kappa = float(np.clip((t1 - t) / (t1 - t0), 0.0, 1.0))
            b2 = min(b2, t1 ** 2)
        if momentum == "ramp":
            beta = theta * kappa * b2
        elif momentum == "restart":
            beta = kappa * b2 * (1.0 if float(g @ d) >= 0 else 0.0)
        elif momentum == "restart_nogate":
            beta = b2 * (1.0 if float(g @ d) >= 0 else 0.0)
        else:
            beta = 0.0

        # --- step safety factor -----------------------------------------------------
        sc = min(s, s_cap)
        ab = 2 * (p + sc - 2 * p * sc)              # a + b of the Jacobi law
        if eta_rule == "ramp":
            eta = eta_ramp
        elif eta_rule == "spectral":
            eta = 1.0 if qhat is None or qhat <= 0 else min(1.0, ab / qhat)
        else:
            eta = 1.0

        g1 = 1.0 / (p + sc - 2 * p * sc)
        if step_mix is not None:                    # interpolate between plain IMAT (w=0) and the Richardson step (w=1)
            g1 = 1.0 + step_mix * (g1 - 1.0)
        if rich_iters is not None and i > rich_iters:   # accelerated start, then plain IMAT (step 1, no momentum)
            g1, beta = 1.0, 0.0
        gamma = (1 + beta) * (1.0 if step_one else g1)
        if fade is not None:                        # 'step' / 'step_eta': pull the step (and eta) towards the plain IMAT step 1 as kappa -> 0
            gamma = 1.0 + kappa * (gamma - 1.0)
            if fade == "step_eta":
                eta = 1.0 + kappa * (eta - 1.0)
        u = c + eta * gamma * g + beta * d
        if not np.isfinite(u).all():
            return c, None
        if T0 is None:
            T0 = t0frac * np.abs(u).max()
        prev, c = c, np.where(np.abs(u) > T0 * np.exp(-alpha * (i - 1)), u, 0.0)
        if trace is not None:
            trace.append((i, s, beta, eta, rq))
        if target is not None:
            e = np.linalg.norm(c - c_true)
            if e == 0 or 20 * np.log10(ctn / e) >= target:
                return c, i
    return c, None


def selftest():
    """solve_ext with defaults == vo_imat(method='vo')  (needs vo_imat.py next to this file)."""
    from scipy.fft import dct, idct
    from vo_imat import vo_imat
    rng = np.random.default_rng(0)
    N, K = 1024, 30
    c_true = np.zeros(N)
    c_true[rng.choice(N, K, replace=False)] = rng.choice([-1, 1], K) * rng.uniform(1, 2, K)
    mask = rng.random(N) < 0.3
    A = lambda c: mask * idct(c, norm="ortho")
    AH = lambda r: dct(mask * r, norm="ortho")
    y = A(c_true)
    for alpha in (0.1, 0.2, 0.4):
        c1 = vo_imat(y, A, AH, mask.mean(), alpha, 60, method="vo")
        c2, _ = solve_ext(y, A, AH, mask.mean(), alpha, 60)
        assert np.allclose(c1, c2, rtol=1e-10, atol=1e-12), (alpha, np.abs(c1 - c2).max())
    print("selftest ok: solve_ext defaults == vo_imat(method='vo')")


if __name__ == "__main__":
    selftest()
