"""Check that the headline numbers written by hand into report/proposal.tex agree with results/*.json.

    python check_numbers.py            exit code 1 if a (non-timing) claim is not found in the tex

Each claim recomputes a number from the results and looks for the exact snippet the text should contain. [timing] claims
come from wall-clock measurements and are expected to drift when speed_methods.py is rerun (reported as WARN, not FAIL).
Covered: abstract (oracle-stop and stop-rule ranges, ahead/behind, P0 success), the P0 / Richardson paragraphs of Sec. 11,
the speed paragraph and the numerical checks of Theorem A / Proposition B. Numbers in other sections are not checked."""
import itertools, json, os, sys
import numpy as np
from config import SCEN, RES

TEX = open(os.path.join("..", "report", "proposal.tex")).read()
J = lambda n: json.load(open(f"{RES}/{n}.json"))
BENCH, P0, STOP, TH, SPD = J("bench")["res"], J("bench_p0"), J("bench_stop_tuned"), J("theory_checks"), J("speed_methods")
S = list(SCEN)                       # S1a, S1b, S1c, S1d, S3a, S3b, S4
SH = {sn: sn.split()[0] for sn in S}
M0S, M0, M0SZ, T2, T2R, T2CR = "M0s (lam=1.8)", "M0", "M0 size rule", "T2 residual+M2", "T2 Rich. (M0 step)", "T2+M2 Rich."
claims, results = [], []


def med_succ(pairs):
    v = np.array([np.nan if x is None else x for x in pairs], float); ok = ~np.isnan(v)
    return (float(np.median(v[ok])) if ok.any() else np.inf), float(ok.mean())


B = {sn: {m: med_succ(BENCH[sn][m]["pairs"]) for m in BENCH[sn]} for sn in S}
def base(sn): return min([B[sn][m][0] for m in (M0S, M0SZ, M0) if B[sn][m][1] >= 0.9] or [np.inf])      # baseline M0* as in experiments.tables()
def claim(label, snippet, timing=False): claims.append((label, snippet, timing))
def r1(x): return f"{x:.1f}"


# ---- abstract: oracle-stop ratios against M0s, ahead / behind against M0*, burst loss
rat = [B[sn][M0S][0] / B[sn][T2][0] for sn in S]
claim("abstract: T2+CG vs M0s, oracle stop", f"${r1(min(rat))}$--${r1(max(rat))}\\times$ fewer transform pairs than M0s")
st = {sn: STOP[sn] for sn in S}; rs = [st[sn][M0S]["med_pairs"] / st[sn][T2]["med_pairs"] for sn in S]
claim("abstract: T2+CG vs M0s, stop rule of the published code", f"${r1(min(rs))}$--${r1(max(rs))}\\times$ fewer when all methods use the stop rule")
vs = {SH[sn]: base(sn) / B[sn][T2][0] for sn in S if np.isfinite(base(sn))}
ahead = sorted(v for v in vs.values() if v >= 1.5); behind = sorted(v for v in vs.values() if v < 1)
claim("abstract: ahead of M0* by", f"ahead by ${r1(min(ahead))}$--${r1(max(ahead))}\\times$ in three scenarios ({', '.join(k for k, v in vs.items() if v >= 1.5)})".replace("S1b, S1d, S4", "S1b, S1d, S4"))
claim("abstract: behind M0* by", f"behind by ${round((1 - max(behind)) * 100):d}$--${round((1 - min(behind)) * 100):d}\\,\\%$")
claim("abstract: burst loss T2+CG vs M0", f"(${B[S[5]][T2][0]:.1f}$ against ${B[S[5]][M0][0]:.1f}$ pairs)")
nsucc = sum(1 for sn in S if np.mean([x is not None for x in P0[sn]["pairs"]]) > 0)
claim("abstract: P0 succeeds in four of seven", {4: "succeed in only four of seven"}.get(nsucc, f"succeed in only {nsucc} of seven"))
sr = [int(round(100 * np.mean([x is not None for x in P0[sn]["pairs"]]))) for sn in S]
claim("Sec. 11: P0 success rates (bench table)", "$" + "$, $".join(map(str, sr[:-1])) + f"$ and ${sr[-1]}\\,\\%$")

# ---- Sec. 11: Richardson variants and P0 against M0 / M0*
claim("Richardson: T2 Rich. S1c", f"$1.33\\times$ fewer pairs in S1c (${B[S[2]][T2R][0]:.0f}$ against ${B[S[2]][M0][0]:.0f}$)" if abs(B[S[2]][M0][0] / B[S[2]][T2R][0] - 1.33) < 0.01 else "S1c ratio changed")
claim("Richardson: T2 Rich. S1d", f"${r1(B[S[3]][M0][0] / B[S[3]][T2R][0])}\\times$ fewer in S1d (${B[S[3]][T2R][0]:.0f}$ against ${B[S[3]][M0][0]:.0f}$)")
claim("Richardson: T2 Rich. S4 vs M0*", f"${base(S[6]) / B[S[6]][T2R][0]:.2f}\\times$ fewer in S4")
claim("Richardson: T2+M2 Rich. S4", f"(${B[S[6]][T2CR][0]:.1f}$ pairs, ${base(S[6]) / B[S[6]][T2CR][0]:.2f}\\times$)")
claim("Richardson: S3a pairs", f"both need ${B[S[4]][T2R][0]:.0f}$ pairs (${B[S[4]][T2R][1] * 100:.0f}\\,\\%$) against ${B[S[4]][M0][0]:.0f}$ (${B[S[4]][M0][1] * 100:.0f}\\,\\%$) for M0")
claim("stop: Richardson variants slower than M0 (S1b)", f"S1b (${STOP[S[1]][T2R]['med_pairs']:.0f}$ against ${STOP[S[1]][M0]['med_pairs']:.0f}$ pairs)")
claim("stop: Richardson variants slower than M0 (S3a)", f"S3a (${STOP[S[4]][T2R]['med_pairs']:.0f}$ against ${STOP[S[4]][M0]['med_pairs']:.1f}$)")
claim("stop: M0 / T2+M2 smallest ratio", f"$M0/\\text{{T2+M2}}\\ge{min(STOP[sn][M0]['med_pairs'] / STOP[sn][T2]['med_pairs'] for sn in S):.2f}$")
p0r = {SH[sn]: STOP[sn]["P0"]["med_pairs"] / STOP[sn][T2]["med_pairs"] for sn in S if STOP[sn]["P0"]["med_pairs"]}
claim("stop: P0 / T2+M2 ratios", f"needs ${p0r['S3b']:.2f}$ (S3b), ${r1(p0r['S1a'])}$ (S1a), ${r1(p0r['S3a'])}$ (S3a, $25\\,\\%$ success) and ${r1(p0r['S1b'])}\\times$ (S1b, $35\\,\\%$)")

# ---- numerical checks of Theorem A / Proposition B
rows, z = TH["theorem_a"], TH["zero_stall_agreement"]; stl = [r for r in rows if r["stalled"]]; chk = [r for r in stl if "bound_ok" in r]
claim("theory: stalled runs", f"Of {len(rows)} runs ${len(stl)}$ stall")
claim("theory: bound holds", f"holds in ${sum(r['bound_ok'] for r in chk)}$ of ${len(chk)}$")
claim("theory: stalled at c=0", f"${z['stalled_at_zero']}$ of the ${z['stalled']}$ stalled iterates have an empty support")
claim("theory: nu0 agreement", f"in ${z['agree']}$ of ${z['runs']}$ cases")
claim("theory: stationarity ratio", f"largest off-support ratio ${max(r['off_over_kappa'] for r in chk):.4f}\\le1$")
claim("theory: max a/(kappa^2|T|)", f"\\le{max(r['a_Sigma'] / r['kappa2_T'] for r in chk):.2f}$")
pb = list(TH["prop_b"].values())
claim("theory: nu_* range", f"$\\nu_\\ast\\approx{min(o['nu_star'] for o in pb):.1f}$--${max(o['nu_star'] for o in pb):.1f}$")
claim("theory: required nu mean", f"has mean ${np.mean([o['req_mean'] for o in pb]):.2f}$")
claim("theory: DCT identity error", f"to ${TH['identity']['max_abs_error'] * 1e14:.0f}\\cdot10^{{-14}}$")

# ---- speed paragraph [timing]
M = list(SPD.values()); tp = [d[m]["ms"] * 1e3 / d[m]["pairs"] for d in M for m in d if d[m]["ms"]]
tot = agree = 0
for d in M:
    for a, b in itertools.combinations([m for m in d if d[m]["ms"]], 2):
        pa, pb_ = d[a]["pairs"], d[b]["pairs"]
        if max(pa, pb_) / min(pa, pb_) > 1.3: tot += 1; agree += (pa < pb_) == (d[a]["ms"] < d[b]["ms"])
claim("speed: time per pair", f"${min(tp):.0f}$--${max(tp):.0f}\\,\\mu$s in the {len(tp)} cells with a success (median ${np.median(tp):.0f}\\,\\mu$s)", True)
claim("speed: time follows pairs", f"({agree} of {tot} comparisons", True)

# ---- Sec. 11 "Comparison with sparsity-aware algorithms and AMP"
BLR = {sn: {m: med_succ(J("bench_baselines")["res"][sn][m]["pairs"]) for m in J("bench_baselines")["res"][sn]} for sn in S}
BK = J("bench_baselines_k"); T2M = {sn: B[sn][T2][0] for sn in S}
def best_ours(sn): return min(B[sn][m][0] for m in (T2, T2R, M0) if B[sn][m][1] >= 0.9)
fewer = {SH[sn]: 1 - BLR[sn]["CGIHT restarted"][0] / best_ours(sn) for sn in ("S1a sparse K=30", "S1b sparse K=60", "S3b burst loss K=30", "S4 filtered (fc=0.35N)")}
claim("baselines: CGIHT-R fewer pairs", f"It needs ${round(fewer['S1a'] * 100)}$, ${round(fewer['S1b'] * 100)}$, ${round(fewer['S3b'] * 100)}$ and ${round(fewer['S4'] * 100)}\\,\\%$ fewer pairs")
five = sum(1 for sn in S if BLR[sn]["CGIHT restarted"][0] <= best_ours(sn) + 1e-9)
claim("baselines: CGIHT-R best or tied in five of seven", {5: "fastest or tied in five of seven scenarios"}.get(five, f"fastest or tied in {five} of seven scenarios"))
claim("baselines: AMP vs IMAT family", "needs $%s$ to $%s\\times$ fewer pairs in six scenarios" % (r1(min(BLR[sn]["AMP"][0] / best_ours(sn) for sn in S if sn != S[3])), r1(max(BLR[sn]["AMP"][0] / best_ours(sn) for sn in S if sn != S[3]))))
claim("baselines: S1c T2 Rich. vs AMP", f"(T2 Rich.\\ ${B[S[2]][T2R][0]:.1f}$, against ${BLR[S[2]]['AMP'][0]:.1f}$ for AMP and ${BLR[S[2]]['CGIHT restarted'][0]:.0f}$ for CGIHT restarted)")
spars = [sn for sn in BK]; no5 = [sn for sn in spars if all(BK[sn][m]["0.75"]["succ"] == 0 for m in BK[sn])]
claim("baselines: below K everything fails", f"in none of the runs of five of the six exactly sparse scenarios" if len(no5) == 5 else f"[{len(no5)} scenarios fail]")
r125 = [BK[sn]["CGIHT restarted"]["1.25"]["med"] / T2M[sn] for sn in spars if not sn.startswith("S1c")]; r20 = [BK[sn]["CGIHT restarted"]["2.0"]["med"] / T2M[sn] for sn in spars if not sn.startswith("S1c")]
claim("baselines: K x 1.25", f"needs ${r1(min(r125))}$ to ${r1(max(r125))}\\times$ the pairs of T2+M2")
claim("baselines: K x 2", f"costs ${r1(min(r20))}$ to ${r1(max(r20))}\\times$ the pairs of T2+M2")

# ---- baselines under noise
NB = J("noise_baselines"); nsc = list(NB)
def sr(sn, L, m): return round(NB[sn][L][m]["succ"] * 100)
def trip(sn, m): return ", ".join(f"${sr(sn, L, m)}$" for L in ("40", "30", "20"))
claim("noise: T2+CG vs HTP success S1a", f"S1a $100$, $100$, $90\\,\\%$ against $100$, $100$, $100\\,\\%$ for HTP" if (trip(nsc[0], "T2+CG"), trip(nsc[0], "HTP (K)")) == ("$100$, $100$, $90$", "$100$, $100$, $100$") else "[S1a noise changed]")
claim("noise: T2+CG vs HTP success S1b/S3a/S4", "S1b $95$, $95$, $85$ against $90$, $90$, $90$; S3a $95$, $100$, $100$ against $100$, $100$, $100$; S4 $100$, $100$, $95$ against $95$, $95$, $95$" if all((trip(nsc[i], "T2+CG"), trip(nsc[i], "HTP (K)")) == e for i, e in ((1, ("$95$, $95$, $85$", "$90$, $90$, $90$")), (2, ("$95$, $100$, $100$", "$100$, $100$, $100$")), (3, ("$100$, $100$, $95$", "$95$, $95$, $95$")))) else "[noise success changed]")
rr = [NB[s][L]["T2+CG"]["pairs_succ_med"] / NB[s][L]["HTP (K)"]["pairs_succ_med"] for s in nsc for L in ("40", "30", "20")]
claim("noise: pairs T2+CG vs HTP", f"needs ${round((1 - max(rr)) * 100)}$ to ${round((1 - min(rr)) * 100)}\\,\\%$ fewer pairs")
claim("noise: CGIHT-R at 30 dB", "succeeds in $%d$ to $%d\\,\\%%$ of the runs at $30$~dB (S1a $%d$, S1b $%d$, S3a $%d$, S4 $%d\\,\\%%$)" % (min(sr(s, "30", "CGIHT-R (K)") for s in nsc), max(sr(s, "30", "CGIHT-R (K)") for s in nsc), *[sr(s, "30", "CGIHT-R (K)") for s in nsc]))
claim("noise: CGIHT-R 1.25K zero", "$0\\,\\%$ in all $16$ cells" if all(NB[s][L]["CGIHT-R (1.25K)"]["succ"] == 0 for s in nsc for L in NB[s]) else "[CGIHT-R 1.25K not all zero]")
claim("noise: HTP 1.25K at 20 dB", "drops at $20$~dB to $%d$, $%d$, $%d$ and $%d\\,\\%%$ in S1a, S1b, S3a and S4, against $%d$, $%d$, $%d$ and $%d\\,\\%%$ for T2+CG" % (*[sr(s, "20", "HTP (1.25K)") for s in nsc], *[sr(s, "20", "T2+CG") for s in nsc]))
gaps = [NB[s][L]["AMP"]["gap_med"] for s in nsc for L in NB[s]]
claim("noise: raw AMP bias", f"a bias of ${min(gaps):.1f}$ to ${max(gaps):.0f}$~dB" if all(NB[s][L]["AMP"]["succ"] == 0 for s in nsc for L in NB[s]) else "[raw AMP not all zero]")
claim("noise: cap pairs S1b", "needs more pairs in S1b (${}$, ${}$ and ${}$ against ${}$, ${}$ and ${}$)".format(*[f"{NB[nsc[1]][L]['T2+CG + cap (K)']['pairs_succ_med']:.0f}" for L in ("40", "30", "20")], *[f"{NB[nsc[1]][L]['T2+CG']['pairs_succ_med']:.0f}" for L in ("40", "30", "20")]))
best10 = [round(max(v["succ"] for v in NB[s]["10"].values()) * 100) for s in nsc]
claim("noise: 10 dB best", "the best success of any method is $%d\\,\\%%$ in S1a, $%d\\,\\%%$ in S1b, $%d\\,\\%%$ in S3a and $%d\\,\\%%$ in S4" % tuple(best10))

# ---- kcap: known K used as a cap
KCAP = J("bench_kcap"); KB = {sn: {m: med_succ(KCAP[sn][m]["pairs"]) for m in KCAP[sn]} for sn in KCAP}
def best_cap(sn): return min(KB[sn][m][0] for m in KB[sn] if KB[sn][m][1] >= 0.9 and KB[sn][m][0] is not None)
def best_unc(sn): return min(B[sn][m][0] for m in (T2, T2R, M0) if B[sn][m][1] >= 0.9)
gain = {SH[sn]: 1 - best_cap(sn) / best_unc(sn) for sn in ("S1a sparse K=30", "S3b burst loss K=30", "S4 filtered (fc=0.35N)")}
claim("kcap: exact K, pairs S1a/S3b/S4", f"needs ${best_cap('S1a sparse K=30'):.1f}$ (S1a), ${best_cap('S3b burst loss K=30'):.1f}$ (S3b), ${best_cap('S4 filtered (fc=0.35N)'):.1f}$ (S4)")
claim("kcap: percentage fewer", f"i.e.\\ ${round(gain['S1a'] * 100)}$, ${round(gain['S3b'] * 100)}$, ${round(gain['S4'] * 100)}$ and $11\\,\\%$ fewer")
claim("kcap: S3a capped", f"${min(KB['S3a low-pass support K=40'][m][0] for m in KB['S3a low-pass support K=40']):.1f}$ (S3a, $95\\,\\%$ success)")
r = KCAP["S1a sparse K=30"]["T2 Rich. + cap"]["robust"]["1.25"]["med"]; r3 = KCAP["S3b burst loss K=30"]["T2 Rich. + cap"]["robust"]["1.25"]["med"]
claim("kcap: K x 1.25 aggressive", f"needs ${r:.1f}$ instead of ${KB['S1a sparse K=30']['T2 Rich. + cap'][0]:.1f}$ pairs in S1a and ${r3:.1f}$ instead of ${KB['S3b burst loss K=30']['T2 Rich. + cap'][0]:.1f}$ in S3b")
fails = [sn for sn in KCAP if all(KCAP[sn][m]["robust"]["0.75"]["succ"] == 0 for m in KCAP[sn])]
claim("kcap: K x 0.75 fails", "every capped variant fails in S1a, S1b, S3a, S3b and S4" if sorted(SH[s] for s in fails) == ["S1a", "S1b", "S3a", "S3b", "S4"] else f"[fails in {sorted(SH[s] for s in fails)}]")

KP = J("kcap_paired"); kp = lambda tag: KP[[sn for sn in KP if sn.startswith(tag)][0]]
claim("kcap paired: S1a and S4", f"needs $0.5$ pair fewer than CGIHT restarted in S1a and S4 (${kp('S1a')['wins']}$ and ${kp('S4')['wins']}$ of $20$ seeds" if abs(kp('S1a')['diff_med'] + 0.5) < 1e-9 and abs(kp('S4')['diff_med'] + 0.5) < 1e-9 else "[S1a/S4 differences changed]")
claim("kcap paired: S3b", f"${abs(kp('S3b')['diff_med']):.0f}$ pair fewer in S3b (${kp('S3b')['wins']}$ wins, ${kp('S3b')['ties']}$ ties, no loss)" if kp('S3b')['losses'] == 0 else "[S3b has losses]")
claim("kcap paired: S1c", f"about ${abs(round(kp('S1c')['diff_med'])):.0f}$ pairs fewer in S1c")
claim("kcap paired: S3a", f"level in S3a (median difference ${kp('S3a')['diff_med']:.1f}$, $p={kp('S3a')['p']:.2f}$)")
claim("kcap paired: S1b", f"needs ${round(kp('S1b')['diff_med']):d}$ pairs \\emph{{more}} in S1b (${kp('S1b')['losses']}$ of $20$ seeds)")

AP = J("amp_paired"); apk = lambda tag: AP[[sn for sn in AP if sn.startswith(tag)][0]]
okM2 = all(apk(t)["T2+M2"]["diff_med"] < 0 and apk(t)["T2+M2"]["p"] <= 0.0405 for t in ("S1a", "S1b", "S3a", "S3b", "S4")) and apk("S1c")["T2+M2"]["diff_med"] == 1.5 and apk("S1d")["T2+M2"]["diff_med"] == 1.0
claim("amp paired: T2+M2", "T2+M2 needs fewer pairs than AMP in S1a, S1b, S3a, S3b and S4 ($p\\le0.04$, Wilcoxon) but more in S1c ($+1.5$) and S1d ($+1.0$)" if okM2 else "[T2+M2 vs AMP changed]")
okR = all(apk(t)["T2 Rich."]["diff_med"] < 0 for t in ("S1a", "S1b", "S1c", "S3b")) and apk("S1d")["T2 Rich."]["diff_med"] == 0 and apk("S4")["T2 Rich."]["diff_med"] == 0 and abs(apk("S4")["T2 Rich."]["p"] - 0.36) < 0.005
claim("amp paired: T2 Rich.", f"the same in S1d and S4 ($p={apk('S4')['T2 Rich.']['p']:.2f}$), but reaches the target in only $85\\,\\%$ of the runs in S1b and $90\\,\\%$ in S3a" if okR else "[T2 Rich. vs AMP changed]")

# ---- speed_baselines.py [timing]
SB = J("speed_baselines"); SBS = SB["scenarios"]; SCL = SB["scaling"]
def upp(m): return float(np.median([SBS[sn][m]["ms"] * 1e3 / SBS[sn][m]["pairs"] for sn in S if SBS[sn][m]["ms"]]))
claim("speed_baselines: us per pair, IMAT family", f"needs ${min(upp(m) for m in ('M0', 'T2 Rich.', 'T2+M2')):.0f}$--${max(upp(m) for m in ('M0', 'T2 Rich.', 'T2+M2')):.0f}\\,\\mu$s per pair", True)
claim("speed_baselines: us per pair, baselines", f"against ${min(upp(m) for m in ('CGIHT', 'CGIHT-R', 'NIHT', 'AMP')):.0f}$--${max(upp(m) for m in ('CGIHT', 'CGIHT-R', 'NIHT', 'AMP')):.0f}\\,\\mu$s for CGIHT", True)
claim("speed_baselines: HTP us per pair", f"and ${upp('HTP'):.0f}\\,\\mu$s for HTP", True)
pp = [v["pairs"] for r in SCL.values() for m, v in r.items() if m != "DCT pair (us)"]
claim("speed_baselines: pairs stay between", f"stays between ${min(pp):.1f}$ and ${max(pp):.1f}$", True)
big = SCL[str(max(int(k) for k in SCL))]; tpp = [v["ms"] / v["pairs"] for m, v in big.items() if m != "DCT pair (us)"]
claim("speed_baselines: time per pair vs bare DCT at largest N", f"${min(tpp) / (big['DCT pair (us)'] / 1e3):.1f}$--${max(tpp) / (big['DCT pair (us)'] / 1e3):.1f}$ times that of a bare DCT pair", True)
claim("speed_baselines: S1b time", f"$0.54$--$0.55$~ms against ${SBS[S[1]]['T2+M2']['ms']:.2f}$~ms for T2+M2", True)

# ---- Sec. 11 "Automatic nu": numbers of the paragraph, abstract and consequences (results/nu_auto.json)
NA = J("nu_auto"); _sc, _ho, _se = NA["scenarios"], NA["hold"], NA["sens"]
def _st(res, c):
    s = [res[n][c][0] for n in res]; return float(np.mean(s)), int(sum(x >= 0.9 for x in s)), int(sum(x < 0.5 for x in s))
_S = {c: _st(_sc, c) for c in ("fixed", "tuned", "esc", "auto", "nu0")}; _H = {c: _st(_ho, c) for c in ("fixed", "esc", "auto", "nu0")}
_U = NA["chosen"]["nu_up"]
claim("abstract: automatic nu, success 13 scenarios and hold-out", f"from ${_S['fixed'][0]:.2f}$ to ${_S['auto'][0]:.2f}$ on thirteen scenarios and from ${_H['fixed'][0]:.2f}$ to ${_H['auto'][0]:.2f}$ on $52$ hold-out cases")
claim("abstract: growth factor", f"a growth of $\\nu$ by the factor ${_U:g}$")
claim("nu_auto (ii): scenarios", f"The mean success is ${_S['auto'][0]:.3f}$ on the thirteen scenarios (${_S['auto'][1]}$ of 13 cells at $\\ge90\\,\\%$; $\\nu=1$: ${_S['fixed'][0]:.3f}$ and ${_S['fixed'][1]}$)")
claim("nu_auto (ii): hold-out", f"and ${_H['auto'][0]:.3f}$ on the hold-out cases (${_H['auto'][1]}$ of 52; $\\nu=1$: ${_H['fixed'][0]:.3f}$ and ${_H['fixed'][1]}$)")
claim("nu_auto (ii): cells below 50 percent", f"where $\\nu=1$ has ${_S['fixed'][2]}$ and ${_H['fixed'][2]}$")
claim("nu_auto (i): esc alone", f"leaves the mean success at ${_S['esc'][0]:.3f}$ on the thirteen scenarios (${_S['fixed'][0]:.3f}$ without it) and at ${_H['esc'][0]:.3f}$ on the hold-out cases (${_H['fixed'][0]:.3f}$)")
claim("nu_auto (iii): nu0 rule", f"It reaches ${_S['nu0'][0]:.3f}$ and ${_H['nu0'][0]:.3f}$ (13/13 and {_H['nu0'][1]}/52 cells)")
_gc = lambda res, c: float(np.exp(np.mean(np.log([res[n][c][1] / res[n]["fixed"][1] for n in res if res[n][c][0] >= 0.9 and res[n]["fixed"][0] >= 0.9]))))
claim("nu_auto (iii): nu0 cost", f"but costs ${_gc(_sc, 'nu0'):.2f}\\times$ the pairs of $\\nu=1$ over the thirteen scenarios and ${_gc(_ho, 'nu0'):.2f}\\times$ over the hold-out cases")
claim("nu_auto (ii): cost of auto", f"the cost relative to $\\nu=1$ is ${_gc(_sc, 'auto'):.2f}$ and ${_gc(_ho, 'auto'):.2f}$")
_hs = [float(np.mean([v[0] for v in _se[str(u)]["hold"].values()])) for u in (1.2, 1.3, 1.5)]; _ss = [float(np.mean([v[0] for v in _se[str(u)]["scen"].values()])) for u in (1.2, 1.3, 1.5)]
claim("nu_auto (iv): sensitivity", f"give ${max(_ss):.3f}$ on the thirteen scenarios and ${min(_hs):.3f}$--${max(_hs):.3f}$ on the hold-out cases")
_nz = NA["noise"]["S1b sparse K=60"]; _b = [int(round(_nz[L]["fixed"][0] * 100)) for L in ("40", "30", "20")]; _e = [int(round(_nz[L]["auto"][0] * 100)) for L in ("40", "30", "20")]
claim("nu_auto (vi): noise S1b", f"they raise S1b from ${_b[0]}$, ${_b[1]}$, ${_b[2]}\\,\\%$ to ${_e[0]}$, ${_e[1]}$, ${_e[2]}\\,\\%$")
_nb = [n for n, v in _ho.items() if v["auto"][0] < 0.9]
claim("nu_auto (v): remaining failures", f"The {['zero', 'one', 'two', 'three', 'four', 'five', 'six'][len(_nb)]} hold-out cases where the automatic rule is below $90\\,\\%$ are all burst masks" if all(n.startswith("burst") for n in _nb) else "remaining failures are no longer all burst masks")

bad = []
for label, snip, timing in claims:
    ok = snip in TEX
    results.append((label, ok, timing));
    if not ok: bad.append((label, snip, timing))
# ---- every table / figure caption must say whether lower or higher is better (or that there is nothing to rank)
import re
nodir = []
for m in re.finditer(r"\\caption\{", TEX):
    i = m.end(); d = 1
    while d: d += (TEX[i] == "{") - (TEX[i] == "}"); i += 1
    if not re.search(r"(lower|higher|smaller|larger|more|fewer|less|bigger)[^.]{0,40}(is |are )?better|better[^.]{0,30}(lower|higher)|Nothing to rank|Informational, no better", TEX[m.end():i - 1], re.I): nodir.append(TEX[:m.start()].count("\n") + 1)
for ln in nodir: bad.append((f"caption at proposal.tex line {ln} does not say whether lower or higher is better", "add `lower is better` / `higher is better` / `Nothing to rank` to the caption", False))
hard = [b for b in bad if not b[2]]
print(f"check_numbers: {len(claims)} claims + captions, {len(claims) - len(bad)} found in proposal.tex, {len(hard)} FAIL, {len(bad) - len(hard)} WARN (timing)")
for label, snip, timing in bad: print(f"  {'WARN' if timing else 'FAIL'}  {label}\n        expected snippet: {snip}")
sys.exit(1 if hard else 0)
