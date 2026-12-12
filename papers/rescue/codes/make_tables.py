"""Turns results/*.json into the LaTeX tables of the paper (../tables/)."""
import json, numpy as np
M = json.load(open("results/main.json")); G = json.load(open("results/grid.json")); NU = json.load(open("results/nu.json"))
OUT = "../tables/"; allk = list(M)
SN = {"S1a": "S1a sparse", "S1b": "S1b dense sparse", "S1c": "S1c separated", "S3a": "S3a low-pass", "S3b": "S3b burst", "S4 ": "S4 filtered"}
name = lambda k: next(v for s, v in SN.items() if k.startswith(s))


def cell(c, m):
    d = c[m]; mp = "--" if d["med_pairs"] is None else f"{d['med_pairs']:.0f}"
    return f"{100*d['success']:.0f} / {mp}"


def pool(keys, m, gapmax=None):
    rows = [r for k in keys for r in M[k][m]["rows"]]
    ok = np.array([(r["stopped"] and r["gap"] <= gapmax) if gapmax else r["ok"] for r in rows]); P = np.array([r["pairs"] for r in rows])
    return ok.mean(), (np.median(P[ok]) if ok.any() else None)


M2 = json.load(open("results/main2.json")); HD = json.load(open("results/hard.json")); CS = json.load(open("results/cost_scaling.json")); RH = json.load(open("results/rho_hist.json"))
C1 = json.load(open("results/cost_N1024.json"))


def poolD(D, keys, m, gapmax=None):
    rows = [r for k in keys for r in D[k][m]["rows"]]
    ok = np.array([(r["stopped"] and r["gap"] <= gapmax) if gapmax else r["ok"] for r in rows]); P = np.array([r["pairs"] for r in rows])
    return ok.mean(), (np.median(P[ok]) if ok.any() else None)


# T1 main: IMAT, RESCUE-1 (first version), RESCUE (final), CGIHT-R, HTP
L = [r"\begin{tabular}{llccccc}", r"\toprule", r"Scenario & SNR (dB) & IMAT (tuned) & RESCUE-1 & \textbf{RESCUE} & CGIHT-R & HTP \\", r"\midrule"]
for k in allk:
    sn, lv = k.split("|"); c = M[k]
    L.append(f"{name(sn)} & {lv} & {cell(c,'IMAT')} & {cell(c,'RESCUE')} & \\textbf{{{cell(M2[k],'final')}}} & {cell(c,'CGIHT-R')} & {cell(c,'HTP')} \\\\")
    if lv == "10" and not sn.startswith("S4"): L.append(r"\addlinespace")
L += [r"\bottomrule", r"\end{tabular}"]; open(OUT + "main.tex", "w").write("\n".join(L))

# ablation pooled by level
L = [r"\begin{tabular}{lcccccc}", r"\toprule", r"& \multicolumn{2}{c}{40 dB} & \multicolumn{2}{c}{20 dB} & \multicolumn{2}{c}{10 dB} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
     r"Variant & succ. (\%) & pairs & succ. (\%) & pairs & succ. (\%) & pairs \\", r"\midrule"]
for D, m, lab in [(M, "IMAT", r"IMAT (tuned $\alpha$, tol)"), (M, "thr", "threshold + stop"), (M2, "core", "+ CG on the support (core)"), (M2, "core+clean", r"+ clean-up (floor, batch, gated exact)"), (M2, "pass1", "+ grow (one pass)"),
                  (M2, "final", r"+ second pass \textbf{(RESCUE)}"), (M, "RESCUE", r"RESCUE-1 (core + F-test pruning, first version)")]:
    if m == "RESCUE": L.append(r"\midrule")
    s_ = []
    for lv in (40, 20, 10):
        a_, p_ = poolD(D, [k for k in allk if k.endswith(f"|{lv}")], m); s_.append(f"{100*a_:.0f} & {'--' if p_ is None else f'{p_:.0f}'}")
    L.append(lab + " & " + " & ".join(s_) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]; open(OUT + "ablation.tex", "w").write("\n".join(L))

# T3 wrong K
L = [r"\begin{tabular}{lccccc}", r"\toprule", r"Scenario & RESCUE & CGIHT-R $\hat K\!=\!0.75K$ & CGIHT-R $\hat K\!=\!K$ & $1.25K$ & $1.5K$ \\", r"\midrule"]
gp = lambda ks, m: poolD(M2, ks, "final") if m == "RESCUE" else pool(ks, m)
for s in SN:
    ks = [k for k in allk if k.startswith(s)]
    L.append(name(s) + " & " + " & ".join(f"{100*gp(ks, m)[0]:.0f}" for m in ["RESCUE", "CGIHT-R x0.75", "CGIHT-R", "CGIHT-R x1.25", "CGIHT-R x1.5"]) + r" \\")
L.append(r"\midrule"); L.append("All & " + " & ".join(f"{100*gp(allk, m)[0]:.0f}" for m in ["RESCUE", "CGIHT-R x0.75", "CGIHT-R", "CGIHT-R x1.25", "CGIHT-R x1.5"]) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]; open(OUT + "wrongk.tex", "w").write("\n".join(L))

# T4 nu
L = [r"\begin{tabular}{lcccc}", r"\toprule", r"$\nu$ & all & 40 dB & 20 dB & 10 dB \\", r"\midrule"]
for k, v in NU.items(): L.append(f"{float(k):g} & {100*v['success']:.0f} & " + " & ".join(f"{100*v['by_level'][l]:.0f}" for l in ('40', '20', '10')) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]; open(OUT + "nu.tex", "w").write("\n".join(L))

# T5 grid
cols = ["none", "a=3", "a=4", "a=5", "a=6", "a=8"]
L = [r"\begin{tabular}{rr" + "c" * len(cols) + "}", r"\toprule", r"$N$ & $K$ & no pruning & $a\!=\!3$ & $a\!=\!4$ & $a\!=\!5$ & $a\!=\!6$ & $a\!=\!8$ \\", r"\midrule"]
for k, rec in G.items():
    n, K = k.split(","); L.append(f"{n} & {K} & " + " & ".join(f"{100*np.mean([r['ok'] for r in rec[c]]):.0f}" for c in cols) + r" \\")
L.append(r"\midrule"); L.append(r"\multicolumn{2}{c}{pooled} & " + " & ".join(f"{100*np.mean([r['ok'] for p in G.values() for r in p[c]]):.1f}" for c in cols) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]; open(OUT + "grid.tex", "w").write("\n".join(L))


# ---------------------------------------------------------------- hard regime (few measurements per nonzero, dense sampling)
HM = [("RESCUE-1", "RESCUE-1"), ("pass1", "one pass"), ("final", r"\textbf{RESCUE}"), ("CGIHT-R", "CGIHT-R"), ("HTP", "HTP")]
L = [r"\begin{tabular}{llccccc}", r"\toprule", r"Scenario & SNR (dB) & " + " & ".join(l for _, l in HM) + r" \\", r"\midrule"]
for k, c in HD.items():
    sn, lv = k.split("|"); L.append(f"{sn} & {lv} & " + " & ".join((lambda x: f"\\textbf{{{x}}}" if m == "final" else x)(cell(c, m)) for m, _ in HM) + r" \\")
    if lv == "10": L.append(r"\addlinespace")
L += [r"\bottomrule", r"\end{tabular}"]; open(OUT + "hard.tex", "w").write("\n".join(L))

# ---------------------------------------------------------------- other bases and larger N (results/gen_*.json: 30 seeds per cell, 10 for N=4096)
GEN = [("dct", 1024, "dct"), ("dht", 1024, "dht"), ("hadamard", 1024, "hadamard"), ("rand", 1024, "rand"), ("dct4096", 4096, "dct")]
L = [r"\begin{tabular}{llccccc}", r"\toprule", r"Basis & $N$ & $K$ & 40 dB & 20 dB & noise-free & seeds \\", r"\midrule"]
for tag, N, bn in GEN:
    G_ = json.load(open(f"results/gen_{tag}.json")); ns = len(G_["hard|40"]); cells = []
    for lv in ("40", "20", "None"):
        S = G_[f"hard|{lv}"]; kk = "exact" if lv == "None" else "ok"; one_, two_ = 100 * np.mean([d["A"][kk] for d in S]), 100 * np.mean([d["R2"][kk] for d in S])
        h = "--" if lv == "None" else f"{100*np.mean([d['HTP'][kk] for d in S]):.0f}"; cells.append(f"{one_:.0f} / \\textbf{{{two_:.0f}}} / {h}")
    L.append(f"{bn.upper() if bn in ('dct','dht') else bn.capitalize()} & {N} & {'120' if N == 4096 else '30'} & " + " & ".join(cells) + f" & {ns} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]; open(OUT + "gen.tex", "w").write("\n".join(L))

# ---------------------------------------------------------------- cost: scaling with N and basis
L = [r"\begin{tabular}{llrrrrrrr}", r"\toprule", r"Basis & $p$ & $N$ & \multicolumn{3}{c}{time (ms)} & \multicolumn{3}{c}{pairs} \\", r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}", r" & & & one pass & RESCUE & HTP & one pass & RESCUE & HTP \\", r"\midrule"]
for d in CS:
    L.append(f"{d['basis']} & {d['p']:g} & {d['N']} & {d['A_ms']:.1f} & \\textbf{{{d['R2_ms']:.1f}}} & {d['HTP_ms']:.1f} & {d['A_pairs']:.0f} & \\textbf{{{d['R2_pairs']:.0f}}} & {d['HTP_pairs']:.0f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]; open(OUT + "cost.tex", "w").write("\n".join(L))

# ---------------------------------------------------------------- figure data: histogram of rho_A and the smooth step
rho = np.array(RH["rho"]); edges = np.linspace(0, 1, 11); cnt = [int(((rho >= lo) & (rho < hi if hi < 1 else rho <= hi)).sum()) for lo, hi in zip(edges[:-1], edges[1:])]
bstar = lambda r_: 1 - 0.5 * (lambda x: 3 * x * x - 2 * x ** 3)(min(max((r_ - 0.3) / 0.3, 0), 1))
T = [r"\begin{tikzpicture}[x=10cm,y=1cm,>=Stealth,font=\small]",
     r"\fill[orange!12] (0.3,-0.2) rectangle (0.6,7.6); \draw[orange!70!black,dashed] (0.3,-0.2) -- (0.3,7.6) (0.6,-0.2) -- (0.6,7.6);",
     r"\node[font=\scriptsize,orange!60!black] at (0.45,7.35) {transition};"]
hmax = 2.5 / np.log10(1 + max(cnt))
for i, n in enumerate(cnt):
    h = hmax * np.log10(1 + n) if n else 0; x0 = edges[i]
    T.append(f"\\fill[blue!35] ({x0+0.006:.3f},4.9) rectangle ({x0+0.094:.3f},{4.9+h:.2f}); \\node[font=\\scriptsize,anchor=south] at ({x0+0.05:.2f},{4.9+h:.2f}) {{{n}}};")
T += [r"\draw[->] (0,4.9) -- (1.04,4.9); \draw (0,4.9) -- (0,7.6);", r"\node[font=\scriptsize,rotate=90,anchor=south] at (-0.045,6.1) {problems (log scale)};",
      r"\node[anchor=south west,font=\small\bfseries] at (-0.04,7.65) {(a) distribution of $\rho$ after pass 1};"]
pts = " ".join(f"({r_:.3f},{0.2 + 2.6 * (bstar(r_) - 0.4) / 0.6:.3f})" for r_ in np.linspace(0, 1, 101))
T += [r"\draw[->] (0,0.2) -- (1.04,0.2) node[right,font=\scriptsize]{$\rho$}; \draw[->] (0,0.2) -- (0,3.1);",
      r"\foreach \v/\l in {0/0,0.3/0.3,0.6/0.6,1/1} \draw (\v,0.2) -- (\v,0.12) node[below,font=\scriptsize]{$\l$};",
      r"\foreach \b in {0.5,0.75,1} \draw (0,{0.2+2.6*(\b-0.4)/0.6}) -- (-0.008,{0.2+2.6*(\b-0.4)/0.6}) node[left,font=\scriptsize]{$\b$};",
      rf"\draw[very thick,red!70!black] plot[smooth] coordinates {{{pts}}};", r"\node[font=\scriptsize,red!70!black,anchor=south west] at (0.62,{0.2+2.6*(0.5-0.4)/0.6+0.12}) {$\beta^\ast=\beta_{\min}=0.5$};",
      r"\node[font=\scriptsize,red!70!black,anchor=south west] at (0.02,{0.2+2.6*(1-0.4)/0.6+0.12}) {$\beta^\ast=1$: pass 2 is not run};",
      r"\node[rotate=90,anchor=south,font=\scriptsize] at (-0.085,1.5) {$\beta^\ast(\rho)$};", r"\node[anchor=south west,font=\small\bfseries] at (-0.04,3.55) {(b) the smooth step};", r"\end{tikzpicture}"]
open(OUT + "fig_rho.tex", "w").write("\n".join(T))

# bars: success on the hard scenarios
cols = {"RESCUE-1": "gray!55", "pass1": "blue!35", "final": "red!65!black", "CGIHT-R": "green!45!black", "HTP": "orange!75"}
groups = [(sn, lv) for sn in HARD_NAMES for lv in ("40", "20")] if (HARD_NAMES := [k.split("|")[0] for k in HD][::3]) else []
T = [r"\begin{tikzpicture}[x=1cm,y=0.03cm,>=Stealth,font=\small]"]; bw, gw = 0.44, 2.7
for gi, (sn, lv) in enumerate(groups):
    c = HD[f"{sn}|{lv}"]; x0 = gi * gw
    for mi, (m, _) in enumerate(HM):
        v = 100 * c[m]["success"]; xx = x0 + mi * bw
        T.append(f"\\fill[{cols[m]}] ({xx:.2f},0) rectangle ({xx+bw-0.03:.2f},{v:.1f}); " + (f"\\node[font=\\tiny,anchor=south] at ({xx+bw/2-0.015:.2f},{v:.1f}) {{{v:.0f}}};" if v > 0 else f"\\node[font=\\tiny,anchor=south] at ({xx+bw/2-0.015:.2f},0) {{0}};"))
    T.append(f"\\node[font=\\scriptsize,align=center,anchor=north] at ({x0+2.5*bw:.2f},-4) {{{sn.replace(', ', ',\\\\ ')}\\\\{lv}\\,dB}};")
T += [rf"\draw[->] (-0.15,0) -- ({len(groups)*gw-0.1:.2f},0); \draw[->] (-0.15,0) -- (-0.15,108);", r"\foreach \v in {0,25,50,75,100} \draw (-0.15,\v) -- (-0.25,\v) node[left,font=\scriptsize]{\v};",
      r"\node[rotate=90,anchor=south,font=\scriptsize] at (-1.0,50) {success (\%)};"]
for mi, (m, lab) in enumerate(HM): T.append(f"\\fill[{cols[m]}] ({0.2+mi*2.5:.2f},128) rectangle ({0.5+mi*2.5:.2f},138); \\node[anchor=west,font=\\scriptsize] at ({0.55+mi*2.5:.2f},133) {{{lab.replace(chr(92)+'textbf{RESCUE}', 'RESCUE')}}};")
T.append(r"\end{tikzpicture}"); open(OUT + "fig_hard.tex", "w").write("\n".join(T))

# ---------------------------------------------------------------- numbers quoted in the text
LV = {40: "Hi", 20: "Mid", 10: "Lo"}


def pc(x): return f"{100*x:.1f}"
keys3 = allk; nos1c = [k for k in allk if not k.startswith("S1c")]; N_ = {}
for tag, D, m in (("Imat", M, "IMAT"), ("One", M, "RESCUE"), ("Fin", M2, "final"), ("Pass", M2, "pass1"), ("Htp", M, "HTP"), ("Cgiht", M, "CGIHT-R")):
    N_[f"pool{tag}"] = pc(poolD(D, keys3, m)[0]); N_[f"poolNoC{tag}"] = pc(poolD(D, nos1c, m)[0]); N_[f"poolSix{tag}"] = pc(poolD(D, keys3, m, 6)[0])
def paired(m1, D1, m2, D2):
    a = np.array([r["ok"] for k in allk for r in D1[k][m1]["rows"]]); b = np.array([r["ok"] for k in allk for r in D2[k][m2]["rows"]]); return int((a & ~b).sum()), int((~a & b).sum())
for tag, D, m in (("Imat", M, "IMAT"), ("Htp", M, "HTP"), ("Cgiht", M, "CGIHT-R"), ("One", M, "RESCUE"), ("Pass", M2, "pass1")):
    w, l = paired("final", M2, m, D); N_[f"win{tag}"], N_[f"lose{tag}"] = str(w), str(l)
for lv in (40, 20, 10):
    for tag, D, m in (("Core", M2, "core"), ("Clean", M2, "core+clean"), ("Pass", M2, "pass1"), ("Fin", M2, "final"), ("One", M, "RESCUE")):
        a_, p_ = poolD(D, [k for k in allk if k.endswith(f"|{lv}")], m); N_[f"abl{tag}{LV[lv]}"] = f"{100*a_:.1f}"; N_[f"ablP{tag}{LV[lv]}"] = "--" if p_ is None else f"{p_:.0f}"
N_["meanPairsFin"] = f"{np.mean([r['pairs'] for k in allk for r in M2[k]['final']['rows']]):.1f}"; N_["meanPairsPass"] = f"{np.mean([r['pairs'] for k in allk for r in M2[k]['pass1']['rows']]):.1f}"
N_["meanPairsOne"] = f"{np.mean([r['pairs'] for k in allk for r in M['%s' % k]['RESCUE']['rows']]):.1f}"; N_["meanPairsCore"] = f"{np.mean([r['pairs'] for k in allk for r in M2[k]['core']['rows']]):.1f}"
N_["secondShare"] = f"{100*np.mean([r['second'] for k in allk for r in M2[k]['final']['rows']]):.1f}"
N_["rhoN"] = str(len(rho)); N_["rhoMid"] = str(int(((rho >= 0.3) & (rho <= 0.6)).sum())); N_["rhoLow"] = str(int((rho < 0.3).sum())); N_["rhoHigh"] = str(int((rho > 0.6).sum()))
hp = lambda sn, lv, m: f"{100*HD[f'{sn}|{lv}'][m]['success']:.1f}"
for sn, t in (("p=0.15, K=30", "A"), ("p=0.30, K=70", "B"), ("p=0.70, K=30", "C")):
    for lv in (40, 20):
        for m, mt in (("RESCUE-1", "One"), ("pass1", "Pass"), ("final", "Fin"), ("HTP", "Htp"), ("CGIHT-R", "Cgiht")): N_[f"hard{t}{mt}{LV[lv]}"] = hp(sn, lv, m)
N_["hardMeanPairsFin"] = f"{np.mean([r['pairs'] for k in HD for r in HD[k]['final']['rows'] if not k.endswith('|10')]):.0f}"; N_["hardMeanPairsPass"] = f"{np.mean([r['pairs'] for k in HD for r in HD[k]['pass1']['rows'] if not k.endswith('|10')]):.0f}"
N_["hardMeanPairsHtp"] = f"{np.mean([r['pairs'] for k in HD for r in HD[k]['HTP']['rows'] if not k.endswith('|10')]):.0f}"

# timing at N=1024 (results/cost_N1024.json): main = six scenarios + p=0.7, weak = (p=0.15,K=30) and (K=70,p=0.3)
WK = {"p=0.15 K=30", "K=70 p=0.3"}
for tag, sel in (("Main", lambda n: n not in WK), ("Weak", lambda n: n in WK)):
    S_ = [d for k, lst in C1.items() if sel(k.split("|")[0]) for d in lst]; h_ = [d for d in S_ if "HTP" in d]
    N_[f"cost{tag}A"] = f"{1000*np.mean([d['A']['t'] for d in S_]):.2f}"; N_[f"cost{tag}R"] = f"{1000*np.mean([d['R2']['t'] for d in S_]):.2f}"; N_[f"cost{tag}H"] = f"{1000*np.mean([d['HTP']['t'] for d in h_]):.2f}"
    N_[f"cost{tag}PA"] = f"{np.mean([d['A']['pairs'] for d in S_]):.0f}"; N_[f"cost{tag}PR"] = f"{np.mean([d['R2']['pairs'] for d in S_]):.0f}"; N_[f"cost{tag}PH"] = f"{np.mean([d['HTP']['pairs'] for d in h_]):.0f}"
    N_[f"cost{tag}Sec"] = f"{100*np.mean([d['R2']['second'] for d in S_]):.1f}"; N_[f"cost{tag}Ratio"] = f"{np.mean([d['R2']['t'] for d in S_])/np.mean([d['A']['t'] for d in S_]):.2f}"
    N_[f"cost{tag}Max"] = f"{1000*np.max([d['R2']['t'] for d in S_]):.0f}"; N_[f"cost{tag}Med"] = f"{1000*np.median([d['R2']['t'] for d in S_]):.2f}"
open(OUT + "numbers.tex", "w").write("\n".join(f"\\newcommand{{\\nm{k}}}{{{v}}}" for k, v in N_.items()))
print({k: N_[k] for k in ("poolFin", "poolOne", "poolImat", "poolHtp", "poolCgiht", "poolNoCFin", "poolNoCOne", "winImat", "loseImat", "winHtp", "loseHtp", "winOne", "loseOne", "meanPairsFin", "meanPairsOne", "secondShare", "rhoMid")})

for g in (3, 6): print("gap<=", g, {m: round(pool(allk, m, g)[0], 3) for m in ("IMAT", "RESCUE", "CGIHT-R", "HTP")})
print("n runs grid", sum(len(v["none"]) for v in G.values()))
