"""Competitor table: ../report/generated/tab_comp.tex from exp8_*.log"""
import json, numpy as np
def load(tag): return [json.loads(l) for l in open(f"exp8_{tag}.log")]
def merge(base, extra, key):
    B = load(base); E = {r["seed"]: r for r in load(extra)}
    for r in B: r[key] = E[r["seed"]][key]
    return B
NAME = dict(gmm="GMM full cov., 1 init", gmm10="GMM full cov., 10 inits", kg_lts4="K-graphs (LTS4 package)", glmm_lts4="GLMM (LTS4 package)",
            ours_batch="K-graphs batch (ours)", spark="SPARK-graphs ($p{=}5\\%$, $r{=}3$)")
SC = [("m30_N1e4", "$m{=}30$, $N{=}10^4$", ["gmm", "gmm10", "kg_lts4", "glmm_lts4", "ours_batch"]),
      ("m30_N1e5", "$m{=}30$, $N{=}10^5$", ["gmm", "kg_lts4", "glmm_lts4", "ours_batch", "spark"]),
      ("m60_N1e4", "$m{=}60$, $N{=}10^4$", ["gmm10", "kg_lts4", "glmm_lts4", "ours_batch"]),
      ("m60_N1e5", "$m{=}60$, $N{=}10^5$", ["gmm10", "kg_lts4", "ours_batch", "spark"]),
      ("m90_N1e4", "$m{=}90$, $N{=}10^4$", ["gmm10", "kg_lts4", "glmm_lts4", "ours_batch"])]
out = [r"\begin{tabular}{lrrr}\toprule", r"Method & CAR & fail & time [s]\\\midrule"]
for tag, name, ms in SC:
    R = merge("m30_N1e4", "m30_N1e4_g10", "gmm10") if tag == "m30_N1e4" else load(tag)
    n = len(R); orc = np.mean([r["oracle"] for r in R]); thr = .95 * orc
    out.append(rf"\multicolumn{{4}}{{l}}{{\emph{{{name}, {n} seeds, oracle {orc:.3f}}}}}\\")
    for k in ms:
        ok = [r[k] for r in R if r[k]["status"] == "ok"]
        if not ok: out.append(rf"\quad {NAME[k]} & -- & -- & $>{R[0][k]['time']:.0f}$ (timeout)\\"); continue
        c = np.array([r["car"] for r in ok]); t = np.array([r["time"] for r in ok])
        out.append(rf"\quad {NAME[k]} & {c.mean():.3f} & {(c<thr).sum()}/{len(ok)} & {np.median(t):.1f}\\")
    out.append(r"\midrule" if tag != "m90_N1e4" else "")
out.append(r"\bottomrule\end{tabular}"); open("../report/generated/tab_comp.tex", "w").write("\n".join(out) + "\n"); print("\n".join(out))
