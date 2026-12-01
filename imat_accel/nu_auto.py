"""Automatic nu for T2+CG (Sec. 11.14): stall escape (esc) + churn feedback (nu_up), against fixed and tuned nu and the nu0 rule.

Protocol: the hyper-parameters of the automatic rules (nu_up, beta) are chosen on the TUNE seeds (pooled over the 13 scenarios), every
number reported is on the TEST seeds. A second set of 52 hold-out cases (new N, p, K/m, burst lengths, seeds 200-211) is not used for any choice.
Noise: discrepancy stop with the true sigma (as in noise_study.py), 4 scenarios x 40/30/20 dB.
A sensitivity table evaluates every candidate nu_up on both sets (reporting only; the choice stays the TUNE one).
Writes results/nu_auto.json, results/nu_auto_table.tex, results/nu_auto_summary_table.tex, results/nu_auto_sens_table.tex, results/nu_auto_noise_table.tex.
    python nu_auto.py"""
import json, os, numpy as np
from imat_accel import *
from config import SCEN, TUNE, TEST

EXTRA = {"E1 burst 4, K=30":  (dict(K=30, p=0.4, amp="flat", mask_kind="burst", burst=4), 40),
         "E2 burst 16, K=30": (dict(K=30, p=0.4, amp="flat", mask_kind="burst", burst=16), 40),
         "E3 N=4096, K=30":   (dict(N=4096, K=30, p=0.3, amp="flat"), 40),
         "E4 p=0.5, K=40":    (dict(K=40, p=0.5, amp="flat"), 40),
         "E5 p=0.2, K=20":    (dict(K=20, p=0.2, amp="flat"), 40),
         "E6 p=0.7, K=40":    (dict(K=40, p=0.7, amp="flat"), 40)}
ALL = dict(SCEN); ALL.update(EXTRA)
SHORT = lambda n: n.split(",")[0] if n.startswith("E") else n.split()[0]
HOLD = {}
for N in (512, 2048, 4096):
    for p in (0.2, 0.3, 0.4, 0.5):
        for fr in (0.06, 0.10, 0.14):                                   # K / m
            K = max(5, int(fr * p * N)); HOLD[f"bern N{N} p{p} K{K}"] = (dict(N=N, K=K, p=p, amp="flat"), 40)
for N in (1024, 2048):
    for b in (4, 8, 16, 32):
        for p in (0.4, 0.6):
            K = int(0.07 * p * N); HOLD[f"burst{b} N{N} p{p} K{K}"] = (dict(N=N, K=K, p=p, amp="flat", mask_kind="burst", burst=b), 40)
HOLD_SEEDS = list(range(200, 212))
NUS = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6]; UPS = [1.1, 1.2, 1.3, 1.5]; BETAS = [0.6, 0.65, 0.7, 0.75]
LEVELS = [40, 30, 20]; GAP_OK = 3.0; ETA = 1.1
SC4 = ["S1a sparse K=30", "S1b sparse K=60", "S3a low-pass support K=40", "S4 filtered (fc=0.35N)"]


def ev(sc, tgt, seeds, **kw):
    v = []
    for s in seeds:
        with np.errstate(all="ignore"):
            r = run(make_problem(seed=s, **sc), method="cg", schedule="residual", lam=1.8, maxit=300, target_db=tgt, **kw)
        v.append(r.pairs_to(tgt))
    v = np.array(v, float); ok = np.isfinite(v)
    return float(ok.mean()), (float(np.median(v[ok])) if ok.any() else None)


def geo_cost(res, names, cfg, ref):
    """geometric mean of median pairs relative to ref, over scenarios where both reach >= 90 %"""
    r = [res[n][cfg][1] / res[n][ref][1] for n in names if res[n][cfg][0] >= 0.9 and res[n][ref][0] >= 0.9]
    return float(np.exp(np.mean(np.log(r)))) if r else float("nan")


def pick(res, names, cands):
    """pooled choice on TUNE: highest mean success, then lowest cost against nu = 1"""
    return min(cands, key=lambda c: (-np.mean([res[n][c][0] for n in names]), geo_cost(res, names, c, "nu1.0"), c))


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    out = {"scenarios": {}, "hold": {}, "noise": {}, "chosen": {}}
    # ---------- choice on TUNE
    tune = {n: {} for n in ALL}
    for n, (sc, tgt) in ALL.items():
        for nu in NUS: tune[n][f"nu{nu}"] = ev(sc, tgt, TUNE, nu=nu)
        for u in UPS: tune[n][f"up{u}"] = ev(sc, tgt, TUNE, nu=1.0, esc=True, nu_up=u)
        for b in BETAS: tune[n][f"b{b}"] = ev(sc, tgt, TUNE, nu0clip=(b, 1.0, 1.4), esc=True)
        print("tune", n, flush=True)
    names = list(ALL)
    U = float(pick(tune, names, [f"up{u}" for u in UPS])[2:]); B = float(pick(tune, names, [f"b{b}" for b in BETAS])[1:])
    nu_tuned = {n: max([f"nu{nu}" for nu in NUS], key=lambda c: (tune[n][c][0], -(tune[n][c][1] or 1e9), -float(c[2:])))[2:] for n in ALL}
    out["chosen"] = {"nu_up": U, "beta": B, "nu_tuned": {n: float(v) for n, v in nu_tuned.items()}, "tune": {n: {k: list(v) for k, v in d.items()} for n, d in tune.items()}}
    print("chosen nu_up =", U, " beta =", B, flush=True)
    CFG = {"fixed": dict(nu=1.0), "tuned": None, "esc": dict(nu=1.0, esc=True), "auto": dict(nu=1.0, esc=True, nu_up=U), "nu0": dict(nu0clip=(B, 1.0, 1.4), esc=True)}
    # ---------- TEST on the 13 scenarios
    for n, (sc, tgt) in ALL.items():
        out["scenarios"][n] = {c: ev(sc, tgt, TEST, **(kw if kw is not None else dict(nu=float(nu_tuned[n])))) for c, kw in CFG.items()}
        print("test", n, {c: v for c, v in out["scenarios"][n].items()}, flush=True)
    # ---------- hold-out
    for n, (sc, tgt) in HOLD.items():
        out["hold"][n] = {c: ev(sc, tgt, HOLD_SEEDS, **kw) for c, kw in CFG.items() if kw is not None}
        print("hold", n, out["hold"][n], flush=True)
    # ---------- sensitivity to nu_up (all candidates, both sets)
    out["sens"] = {}
    for u in UPS:
        kw = dict(nu=1.0, esc=True, nu_up=u)
        out["sens"][str(u)] = {"scen": {n: ev(sc, tgt, TEST, **kw) for n, (sc, tgt) in ALL.items()}, "hold": {n: ev(sc, tgt, HOLD_SEEDS, **kw) for n, (sc, tgt) in HOLD.items()}}
        print("sens", u, flush=True)
    # ---------- noise, discrepancy stop with the true sigma
    def oracle_snr(pr):
        idx = np.flatnonzero(pr.c_true); F = np.column_stack([pr.Fmv(idx, e) for e in np.eye(len(idx))])
        c = np.zeros(pr.N); c[idx] = np.linalg.solve(F, pr.At(pr.w * pr.y)[idx]); return pr.snr(c)
    for sn in SC4:
        sc = dict(SCEN[sn][0]); out["noise"][sn] = {}
        for L in LEVELS:
            row = {}
            for cn in ("fixed", "esc", "auto"):
                G, P, OK = [], [], []
                for sd in TEST:
                    pr = make_problem(seed=sd, noise_snr_db=L, **sc); orc = oracle_snr(pr)
                    with np.errstate(all="ignore"):
                        R = run(pr, method="cg", schedule="residual", lam=1.8, maxit=150, stop_sigma=pr.sigma, eta=ETA, stop_dof=True, **CFG[cn])
                    f = pr.snr(R.c); f = f if np.isfinite(f) else -50.0
                    G.append(orc - f); P.append(R.info["stop_pairs"]); OK.append(bool(R.info["stopped"]) and (orc - f) <= GAP_OK)
                row[cn] = (float(np.mean(OK)), float(np.median(G)), float(np.median(P)))
            out["noise"][sn][str(L)] = row; print("noise", sn, L, row, flush=True)
    json.dump(out, open("results/nu_auto.json", "w"), indent=1)

    # ---------- tables
    def cell(a, b):
        if b is None: return "fail"
        return f"{b:.1f}" + ("" if a >= 0.995 else f"\\,{{\\scriptsize({a:.0%})}}".replace("%", "\\%"))
    head = {"fixed": "$\\nu{=}1$", "tuned": "$\\nu$ tuned", "esc": "$\\nu{=}1$ + esc", "auto": f"auto ($\\times{U:g}$)", "nu0": f"$\\nu_0$ rule ($\\beta{{=}}{B:g}$)"}
    L = ["\\begin{tabular}{l" + "r" * len(CFG) + "}\\toprule", "Scenario & " + " & ".join(head[c] for c in CFG) + "\\\\\\midrule"]
    for n in ALL:
        row = out["scenarios"][n]
        L.append(n.replace("%", "\\%").replace("&", "\\&") + " & " + " & ".join(cell(*row[c]) + (f"\\,{{\\scriptsize[{nu_tuned[n]}]}}" if c == "tuned" else "") for c in CFG) + "\\\\")
    L.append("\\bottomrule\\end{tabular}")
    open("results/nu_auto_table.tex", "w").write("\n".join(L))

    def summ(res, nm, cfgs):
        rows = []
        for c in cfgs:
            s = [res[n][c][0] for n in nm]
            rows.append((c, np.mean(s), sum(x >= 0.9 for x in s), sum(x < 0.5 for x in s), min(s), geo_cost(res, nm, c, "fixed")))
        return rows
    L = ["\\begin{tabular}{llrrrrr}\\toprule", "Set & Method & mean success & cells $\\ge90\\,\\%$ & cells $<50\\,\\%$ & worst cell & cost vs.\\ $\\nu{=}1$\\\\\\midrule"]
    for setname, res, nm, cfgs in (("13 scenarios, TEST seeds", out["scenarios"], list(ALL), list(CFG)), ("52 hold-out cases", out["hold"], list(HOLD), ["fixed", "esc", "auto", "nu0"])):
        for i, (c, m, g, b, w, gc) in enumerate(summ(res, nm, cfgs)):
            L.append(f"{setname if i == 0 else ''} & {head[c]} & ${m:.3f}$ & ${g}/{len(nm)}$ & ${b}$ & ${w:.2f}$ & ${gc:.2f}$\\\\")
        L.append("\\midrule")
    L[-1] = "\\bottomrule\\end{tabular}"
    open("results/nu_auto_summary_table.tex", "w").write("\n".join(L))

    L = ["\\begin{tabular}{lrrrrrr}\\toprule", "$\\nu$ growth factor & \\multicolumn{3}{c}{13 scenarios, TEST seeds} & \\multicolumn{3}{c}{52 hold-out cases}\\\\", "& mean success & cells $\\ge90\\,\\%$ & cost & mean success & cells $\\ge90\\,\\%$ & cost\\\\\\midrule"]
    for u in UPS:
        cols = []
        for key, ref in (("scen", out["scenarios"]), ("hold", out["hold"])):
            d = out["sens"][str(u)][key]; sv = [d[n][0] for n in d]
            rr = [d[n][1] / ref[n]["fixed"][1] for n in d if d[n][0] >= 0.9 and ref[n]["fixed"][0] >= 0.9]
            cols += [f"${np.mean(sv):.3f}$", f"${sum(x >= 0.9 for x in sv)}/{len(sv)}$", f"${np.exp(np.mean(np.log(rr))):.2f}$"]
        L.append(f"$\\times{u:g}$" + (" (chosen)" if u == U else "") + " & " + " & ".join(cols) + "\\\\")
    L.append("\\bottomrule\\end{tabular}")
    open("results/nu_auto_sens_table.tex", "w").write("\n".join(L))

    L = ["\\begin{tabular}{llrrr}\\toprule", "Scenario & SNR & $\\nu{=}1$ & $\\nu{=}1$ + esc & auto\\\\\\midrule"]
    for sn in SC4:
        for i, lv in enumerate(LEVELS):
            row = out["noise"][sn][str(lv)]
            L.append((sn.split()[0] if i == 0 else "") + f" & {lv}\\,dB & " + " & ".join(f"${row[c][0] * 100:.0f}\\,\\%$ / ${row[c][1]:.1f}$ / ${row[c][2]:.0f}$" for c in ("fixed", "esc", "auto")) + "\\\\")
        L.append("\\midrule")
    L[-1] = "\\bottomrule\\end{tabular}"
    open("results/nu_auto_noise_table.tex", "w").write("\n".join(L))
