"""Numerical checks of Theorem A (stationary points of T2), Proposition B (one-step false-inclusion bound) and the DCT identity for w_j.
Run from imat_accel/:  python theory_checks.py      -> results/theory_checks.json  (+ printed summary)
Setting: G = M Psi (Psi = orthonormal DCT-II synthesis matrix, columns idct(e_j)), T2 threshold tau = nu sqrt(2 ln N) lam sqrt((1-p)/N) ||r||."""
import json, os, numpy as np
from scipy.fft import idct
from imat_accel import make_problem, run

N, P = 1024, 0.3
PSI = idct(np.eye(N), axis=0, norm="ortho")          # Psi[:, j] = j-th DCT-II basis vector (synthesis), orthonormal
kappa1 = np.sqrt(2 * (1 - P) * np.log(N) / N)         # kappa_nu = nu * kappa1


# ------------------------------------------------------------------ (3) DCT identity  w_j = 1 + sum_t e_t^2 cos(pi j (2t+1)/N) / ||e||^2  (j >= 1), w_0 = 1
def check_identity(rng, trials=20):
    t = np.arange(N); worst = 0.0; mu_max = 0.0
    for _ in range(trials):
        e = rng.normal(size=N) * rng.uniform(0.2, 2, N) ** rng.integers(1, 4)           # random energy profile
        w = N * (PSI ** 2).T @ (e ** 2) / (e @ e)                                       # w_j = N sum_t psi_j(t)^2 e_t^2 / ||e||^2
        cosm = np.cos(np.pi * np.outer(np.arange(1, N), 2 * t + 1) / N)
        w_formula = np.concatenate([[1.0], 1 + cosm @ (e ** 2) / (e @ e)])
        worst = max(worst, np.abs(w - w_formula).max()); mu_max = max(mu_max, w.max())
    return dict(max_abs_error=float(worst), max_w_seen=float(mu_max), mu_Psi=float(N * (PSI ** 2).max()))


# ------------------------------------------------------------------ (1) Monte Carlo coverage of Proposition B
def nu_star(eps, delta=0.05):
    e = PSI @ eps; sig = np.abs(eps) > 0; J = ~sig
    w = N * (PSI ** 2).T @ (e ** 2) / (e @ e); mu_e = w[J].max(); mu_Psi = N * (PSI ** 2).max()
    rho_e = (e @ e) / (np.abs(e).max() ** 2); ell = np.log(4 * N / delta)
    eta = np.sqrt(2 * np.log(2 / delta) / (P * rho_e))
    t1 = np.sqrt(mu_e / (1 - eta)) * np.sqrt(ell / np.log(N))
    t2 = np.sqrt(mu_Psi) * ell / (3 * np.sqrt(2 * P * (1 - P) * (1 - eta) * rho_e * np.log(N)))
    return dict(nu_star=float(t1 + t2), term1=float(t1), term2=float(t2), mu_e=float(mu_e), mu_Psi=float(mu_Psi), rho_e=float(rho_e), eta=float(eta))


def coverage(eps, draws, rng, delta=0.05):
    e = PSI @ eps; J = np.abs(eps) == 0; req = np.empty(draws)
    for i in range(draws):
        m = rng.random(N) < P; r = m * e
        if r @ r == 0: req[i] = np.inf; continue
        req[i] = np.abs(PSI.T @ r)[J].max() / (kappa1 * np.linalg.norm(r))          # smallest nu with no false inclusion in J
    ns = nu_star(eps, delta)
    return dict(ns, req_mean=float(req.mean()), req_q95=float(np.quantile(req, .95)), req_q99=float(np.quantile(req, .99)), req_max=float(req.max()),
                coverage_at_nu_star=float((req <= ns["nu_star"]).mean()), frac_above_1=float((req > 1).mean()), frac_above_sqrt_mu=float((req > np.sqrt(ns["mu_e"])).mean()))


def eps_cases(rng):
    def flat(K, low=False):
        c = np.zeros(N); pos = np.arange(K) if low else rng.choice(N, K, replace=False)
        c[pos] = rng.choice([-1, 1], K) * rng.uniform(1, 2, K); return c
    return {"K=30 random flat (error of c=0 in S1a)": flat(30), "K=60 random flat (S1b)": flat(60), "K=200 random flat": flat(200),
            "K=30 lowpass (S3a-like)": flat(30, True)}


# ------------------------------------------------------------------ (2) Theorem A on stalled runs
def theorem_a_on_run(pr, res, lam, nu):
    c = res.c; S = c != 0; Sig = pr.c_true != 0
    G = pr.mask[:, None] * PSI                                                       # filter-free scenarios only (d = 1)
    r = pr.y - G @ c; Tm = Sig & ~S
    out = dict(S_size=int(S.sum()), T_size=int(Tm.sum()), false_incl=int((S & ~Sig).sum()), snr=float(pr.snr(c)))
    if Tm.sum() == 0 or (S & ~Sig).any() or not Sig.any(): return out
    GS = G[:, Sig]; a = np.linalg.eigvalsh(GS.T @ GS)[0]; kap2 = 2 * nu ** 2 * (1 - pr.p) * np.log(N) / N
    ct = pr.c_true[Tm]; l1l2 = np.abs(ct).sum() / np.linalg.norm(ct)
    gt = G.T @ r; off = ~S
    out.update(a_Sigma=float(a), kappa2_T=float(kap2 * Tm.sum()), kappa2_l1l2sq=float(kap2 * l1l2 ** 2), bound_ok=bool(a <= kap2 * l1l2 ** 2 + 1e-12), chain_ok=bool(a <= kap2 * Tm.sum() + 1e-12),
               stat_on_S=float(np.abs(gt[S]).max() / np.linalg.norm(r)) if S.any() else 0.0,                      # (G^T r)_S ~ 0  (step 1; exact only up to the CG tolerance)
               off_over_kappa=float(np.abs(gt[off]).max() / (np.sqrt(kap2) * np.linalg.norm(r))))     # step 2: <= 1 at a stationary point
    return out


def stalled_runs(scen_list, nus, seeds, lam=1.8):
    rows = []
    for name, kw in scen_list:
        for nu in nus:
            for sd in seeds:
                pr = make_problem(seed=sd, **kw)
                res = run(pr, method="cg", schedule="residual", lam=lam, nu=nu, maxit=300)
                supp = res.info["supp"]; stalled = len(supp) >= 300 and pr.snr(res.c) < 40
                G0 = pr.mask[:, None] * PSI; k1 = np.sqrt(2 * (1 - pr.p) * np.log(N) / N)
                nu0 = float(np.abs(G0.T @ pr.y).max() / (k1 * np.linalg.norm(pr.y)))   # exact: c=0 is T2-stationary  <=>  nu >= nu0 (first-step quantity, no extra transform)
                row = dict(scen=name, nu=nu, seed=sd, stalled=bool(stalled), nu0=nu0)
                if stalled:
                    row.update(theorem_a_on_run(pr, res, lam, nu))
                    G = pr.mask[:, None] * PSI; Sig = pr.c_true != 0
                    row["bound_nu"] = float(np.sqrt(np.linalg.eigvalsh((G[:, Sig]).T @ G[:, Sig])[0] * N / (2 * (1 - pr.p) * Sig.sum() * np.log(N))))
                rows.append(row)
    return rows


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True); rng = np.random.default_rng(1); out = {}
    print("== (3) DCT identity"); out["identity"] = check_identity(rng); print(out["identity"])
    print("\n== (1) Proposition B, Monte Carlo (N=1024, p=0.3, 2000 masks, delta=0.05)"); out["prop_b"] = {}
    for name, eps in eps_cases(rng).items():
        o = coverage(eps, 2000, rng); out["prop_b"][name] = o
        print(f"{name:42s} nu_*={o['nu_star']:.2f} (mu_e={o['mu_e']:.2f})  required nu: mean {o['req_mean']:.2f} q95 {o['req_q95']:.2f} q99 {o['req_q99']:.2f} max {o['req_max']:.2f}  coverage {o['coverage_at_nu_star']:.3f}  P(req>1)={o['frac_above_1']:.2f}")
    print("\n== (2) Theorem A on stalled T2+CG runs (noise-free, lam=1.8)")
    SC = [("S1a K=30", dict(K=30, p=0.3, amp="flat")), ("S1b K=60", dict(K=60, p=0.3, amp="flat")), ("K=90", dict(K=90, p=0.3, amp="flat")), ("K=60 p=0.2", dict(K=60, p=0.2, amp="flat"))]
    rows = stalled_runs(SC, [1.3, 1.5, 1.8, 2.2], range(100, 110)); out["theorem_a"] = rows
    st = [r for r in rows if r["stalled"]]; chk = [r for r in st if "bound_ok" in r]
    print(f"runs {len(rows)}, stalled {len(st)}, with S inside Sigma and T non-empty (theorem applies) {len(chk)}, with a false inclusion (not covered) {sum(r['false_incl']>0 for r in st)}")
    print(f"  a_Sigma <= kappa^2 (||c_T||_1/||c_T||_2)^2 holds in {sum(r['bound_ok'] for r in chk)}/{len(chk)};  a_Sigma <= kappa^2 |T| holds in {sum(r['chain_ok'] for r in chk)}/{len(chk)}")
    z = [r for r in rows if (r["stalled"] and r["S_size"] == 0) == (r["nu"] >= r["nu0"])]
    out["zero_stall_agreement"] = dict(agree=len(z), runs=len(rows), stalled_at_zero=sum(r["stalled"] and r["S_size"] == 0 for r in rows), stalled=len(st))
    print(f"  c=0 is T2-stationary <=> nu >= nu0: agrees with 'stalled with empty support' in {len(z)}/{len(rows)} runs; {out['zero_stall_agreement']['stalled_at_zero']} of {len(st)} stalled runs are at c=0")
    if chk:
        print("  max (a_Sigma / (kappa^2 |T|)) =", max(r['a_Sigma'] / r['kappa2_T'] for r in chk), "  max |(G^T r)_S|/||r|| =", max(r['stat_on_S'] for r in chk))
        print("  sufficient-no-stall nu bound over stalled runs: min", min(r['bound_nu'] for r in st if 'bound_nu' in r), " vs nu used min", min(r['nu'] for r in st))
        print("  stationarity (step 2) max |(G^T r)_j|/(kappa_nu ||r||) over j not in S, all stalled runs:", max(r['off_over_kappa'] for r in chk), "(<= 1 at a stationary point)")
    for sc in SC:
        b = [r["bound_nu"] for r in st if r["scen"] == sc[0] and "bound_nu" in r]; a = [r["a_Sigma"] for r in chk if r["scen"] == sc[0]]
        if b: print(f"  {sc[0]:11s} median a_Sigma {np.median(a):.3f}, sufficient never-stall bound nu < {np.median(b):.2f} (median over stalled runs)")
    for sc in SC:
        for nu in [1.3, 1.5, 1.8, 2.2]:
            sub = [r for r in rows if r["scen"] == sc[0] and r["nu"] == nu]; print(f"  {sc[0]:11s} nu={nu}: stalled {sum(r['stalled'] for r in sub)}/{len(sub)}")
    json.dump(out, open("results/theory_checks.json", "w"), indent=1)
    # ---- tables for the report
    R = ["\\begin{tabular}{lrrrrrrr}\\toprule", "Error vector $\\varepsilon$ & $\\mu_e$ & $\\rho_e$ & $\\eta$ & $\\nu_\\ast$ & required $\\nu$: mean & 95\\,\\% / 99\\,\\% / max & coverage at $\\nu_\\ast$\\\\\\midrule"]
    for name, o in out["prop_b"].items():
        R.append(f"{name} & {o['mu_e']:.2f} & {o['rho_e']:.0f} & {o['eta']:.2f} & {o['nu_star']:.2f} & {o['req_mean']:.2f} & {o['req_q95']:.2f} / {o['req_q99']:.2f} / {o['req_max']:.2f} & {o['coverage_at_nu_star']*100:.1f}\\,\\%\\\\")
    R += ["\\bottomrule", "\\end{tabular}"]; open("../report/results/theory_propb_table.tex", "w").write("\n".join(R) + "\n")
    A = ["\\begin{tabular}{lrrrrrrr}\\toprule", "Scenario & stalled / runs & at $c=0$ & median $\\nu_0$ & median $|T|$ & median $a_\\Sigma$ & max $\\dfrac{a_\\Sigma}{\\kappa_\\nu^2|T|}$ & never-stall bound on $\\nu$\\\\\\midrule"]
    for sc in SC:
        sub = [r for r in rows if r["scen"] == sc[0]]; stl = [r for r in sub if r["stalled"] and "bound_ok" in r]
        if not stl: continue
        A.append(f"{sc[0]} & {sum(r['stalled'] for r in sub)} / {len(sub)} & {sum(r['S_size']==0 for r in stl)} & {np.median([r['nu0'] for r in sub]):.2f} & {np.median([r['T_size'] for r in stl]):.0f} & {np.median([r['a_Sigma'] for r in stl]):.3f} & {max(r['a_Sigma'] / r['kappa2_T'] for r in stl):.2f} & $\\nu<{np.median([r['bound_nu'] for r in stl]):.2f}$\\\\")
    A += ["\\bottomrule", "\\end{tabular}"]; open("../report/results/theory_thma_table.tex", "w").write("\n".join(A) + "\n")
