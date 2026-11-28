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

if __name__ == "__main__":
    t_adjoint(); t_fixed_support(); t_baselines(); print("end-to-end (N=1024,K=30,p=0.3, noise-free, target 40 dB):"); t_end_to_end()
