"""Correctness checks for the implementation (run: python tests.py)."""
import numpy as np
from imat_accel import *

def t_adjoint():
    pr = make_problem(seed=1, cutoff=0.4, weighted=True); rng = np.random.default_rng(0)
    c, r = rng.normal(size=pr.N), rng.normal(size=pr.N)
    err = abs((pr.A(c) * r).sum() - (c * pr.At(r)).sum()) / abs((pr.A(c) * r).sum())
    assert err < 1e-12, err; print("adjoint test            OK  rel.err=%.1e" % err)

def t_fixed_support():
    """Prop.1-3 on a fixed support: plain vs Chebyshev vs CG, with error bound (6)."""
    pr = make_problem(N=1024, K=60, p=0.3, seed=2); idx = np.flatnonzero(pr.c_true)
    a, b = measure_kappa(pr, idx); rho = (b - a) / (b + a); sig = (np.sqrt(b) - np.sqrt(a)) / (np.sqrt(b) + np.sqrt(a))
    gam = 2 / (a + b); bS = (pr.At(pr.w * pr.y))[idx]; x_star = pr.c_true[idx]
    err = lambda x: np.linalg.norm(x - x_star) / np.linalg.norm(x_star)
    # plain Richardson
    x = np.zeros(len(idx)); n_pl = 0
    while err(x) > 1e-6 and n_pl < 5000: x = x + gam * (bS - pr.Fmv(idx, x)); n_pl += 1
    # Chebyshev, recursion (4)-(5)
    h0 = np.zeros(len(idx)); h1 = h0 + gam * (bS - pr.Fmv(idx, h0)); cc = 2.0; n_ch = 1; ok = True
    e0 = err(h0); errs = [e0, err(h1)]
    while err(h1) > 1e-6 and n_ch < 5000:
        cc = 1 / (1 - rho ** 2 * cc / 4)
        h2 = h1 + (cc - 1) * (h1 - h0) + cc * gam * (bS - pr.Fmv(idx, h1)); h0, h1 = h1, h2; n_ch += 1; errs.append(err(h1))
        ok &= errs[-1] <= 2 * sig ** n_ch / (1 + sig ** (2 * n_ch)) * e0 * (1 + 1e-9) + 1e-14
    # CG
    x, r, its = cg_support(pr, idx, np.zeros(len(idx)), bS, None, 1e-9, 500, np.linalg.norm(bS))
    xls = np.linalg.lstsq(np.column_stack([pr.At(pr.w * pr.A(e))[idx] for e in np.eye(pr.N)[idx]]), bS, rcond=None)[0]
    print(f"fixed support |S|=60 kappa={b/a:.1f}: plain {n_pl} it, Chebyshev {n_ch} it, CG {its} it | bound (6) holds: {ok}")
    assert ok and n_ch < n_pl and err(x) < 1e-6 and np.allclose(x, xls, atol=1e-6)

def t_end_to_end():
    for amp in ("flat", "geom"):
        pr = make_problem(amp=amp, seed=3)
        for m in ("plain", "cheb", "cg"):
            R = run(pr, m, alpha=0.2, target_db=40, maxit=300); print(f"  {amp:5s} {m:5s} -> {R.pairs_to(40):6.1f} pairs  final SNR {R.hist[-1][1]:.1f} dB  restarts {R.info['restarts']}")
        R = run_m5(pr, target_db=40); print(f"  {amp:5s} M5    -> {R.pairs_to(40):6.1f} pairs  final SNR {R.hist[-1][1]:.1f} dB  outer {R.info['outer']}")

def t_baselines():
    """Literature baselines (baselines.py): exact recovery noise-free, CG least squares = lstsq, pair counting."""
    from baselines import run_baseline, _cg_ls
    pr = make_problem(N=256, K=10, p=0.5, seed=4)
    for name, kw in [("niht", dict(K=10)), ("htp", dict(K=10)), ("cgiht", dict(K=10)), ("cgiht_r", dict(K=10)), ("amp", dict(theta=1.5))]:
        pr = make_problem(N=256, K=10, p=0.5, seed=4); R = run_baseline(name, pr, target_db=60, maxit=300, **kw)
        assert R.pairs_to(60) < np.inf, (name, R.hist[-1]); print(f"  baseline {name:8s} -> {R.pairs_to(60):5.1f} pairs to 60 dB")
    pr = make_problem(N=256, K=10, p=0.5, seed=5); T = np.sort(np.flatnonzero(pr.c_true)); b = pr.At(pr.y)
    x = _cg_ls(pr, T, b, np.zeros(pr.N), 200, 1e-10)
    xls = np.linalg.lstsq(np.column_stack([pr.A(e) for e in np.eye(pr.N)[:, T].T]), pr.y, rcond=None)[0]
    assert np.allclose(x[T], xls, atol=1e-7); pr.pairs = 0.0; pr.At(pr.y); pr.A(b); assert pr.pairs == 1.0
    print("baselines test          OK  (CG least squares = lstsq, pair counting)")

def t_mad():
    """mad_scale calibration (leakage regime and noise regime) and a smoke run of RESCUE-MAD / the MAD stop."""
    ratios = []
    for sd in range(5):                                       # leakage: c = 0, so r = y;  T2 takes sd(g_j) = sqrt((1-p)/N) ||r||
        pr = make_problem(N=1024, K=30, p=0.3, seed=10 + sd); g, r = pr.grad(np.zeros(pr.N))
        ratios.append(mad_scale(pr, g, np.zeros(pr.N, bool)) / (np.sqrt((1 - pr.p) / pr.N) * np.linalg.norm(r)))
    rl = float(np.median(ratios)); assert 0.7 < rl < 1.4, ratios
    ratios = []
    for sd in range(5):                                       # noise: LS fit on the true support leaves ~ white noise, sigma_hat = mad/sqrt(p)
        pr = make_problem(N=1024, K=30, p=0.3, seed=20 + sd, noise_snr_db=30); idx = np.flatnonzero(pr.c_true)
        F = np.column_stack([pr.Fmv(idx, e) for e in np.eye(len(idx))]); c = np.zeros(pr.N); c[idx] = np.linalg.solve(F, pr.At(pr.w * pr.y)[idx])
        g, r = pr.grad(c); S = np.zeros(pr.N, bool); S[idx] = True
        ratios.append(mad_scale(pr, g, S) / np.sqrt(pr.p) / pr.sigma)
    rn = float(np.median(ratios)); assert 0.8 < rn < 1.25, ratios
    print(f"mad_scale test          OK  leakage ratio to T2 scale {rl:.2f}, noise sigma_hat/sigma {rn:.2f}")
    pr = make_problem(seed=3)
    R = run(pr, "cg", "mad", nu=1.0, lam=1.8, target_db=40, maxit=300); print(f"  RESCUE-MAD noise-free: {R.pairs_to(40):6.1f} pairs to 40 dB  final SNR {R.hist[-1][1]:.1f} dB")
    pr = make_problem(seed=3, noise_snr_db=30)
    for sch in ("residual", "mad"):
        R = run(pr, "cg", sch, nu=1.0, lam=1.8, stop_mad=1.1, rec_t=True, maxit=150)
        print(f"  {sch:8s} + MAD stop (30 dB noise): stopped={R.info['stopped']} after {R.info['stop_pairs']:.1f} pairs, final SNR {R.hist[-1][1]:.1f} dB, last T {R.info['T'][-1]:.2f}")

def t_auto():
    """stall escape / churn feedback: off by default (identical iterates), the escape removes a stall at nu = 2, the feedback acts under burst losses."""
    pr = make_problem(seed=4); kw = dict(method="cg", schedule="residual", lam=1.8, nu=1.0, maxit=60)
    pr2 = make_problem(seed=4); a = run(pr, **kw); b = run(pr2, esc=False, nu_up=None, nu0clip=None, **kw)
    assert np.allclose(a.c, b.c) and pr.pairs == pr2.pairs, "options off must not change the iteration"
    ok_plain = ok_esc = 0
    for sd in range(6):
        for esc in (False, True):
            R = run(make_problem(seed=sd), method="cg", schedule="residual", lam=1.8, nu=2.0, esc=esc, maxit=300, target_db=40)
            if np.isfinite(R.pairs_to(40)): ok_esc += esc; ok_plain += (not esc)
    assert ok_esc >= 5 and ok_plain <= 2, (ok_plain, ok_esc)
    up = [run(make_problem(seed=sd, K=30, p=0.4, mask_kind="burst", burst=16), method="cg", schedule="residual", lam=1.8, nu=1.0, esc=True, nu_up=1.2, maxit=80).info.get("up", 0) for sd in range(6)]
    assert max(up) >= 1, up
    R = run(make_problem(seed=1), method="cg", schedule="residual", lam=1.8, nu0clip=(0.7, 1.0, 1.4), esc=True, maxit=5); assert 1.0 <= 1.4 and "nu0" in R.info
    print(f"auto nu test            OK  nu=2 stall: {ok_plain}/6 without, {ok_esc}/6 with escape; churn increases on burst 16: {up}")


if __name__ == "__main__":
    t_adjoint(); t_fixed_support(); t_baselines(); t_mad(); t_auto(); print("end-to-end (N=1024,K=30,p=0.3, noise-free, target 40 dB):"); t_end_to_end()
