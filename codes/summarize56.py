import json, numpy as np
ORACLE = dict(A1=0.938, B=0.888, A2=0.938); rng = np.random.default_rng(0)
def ci(d):
    d=np.asarray(d); b=d[rng.integers(0,len(d),(10000,len(d)))].mean(1); return np.percentile(b,[5,95])
SRC=[("exp5","batch_t4","batch K-graphs (reference)"),("exp5","prune","exact pruning"),("exp5","sub5","5\\% subsample only"),
     ("exp5","warm5","5\\% warm start + pruned refinement"),
     ("exp6","warm2_r3","2\\% subsample, 3 starts, refinement"),("exp6","warm2_r5","2\\% subsample, 5 starts, refinement"),
     ("exp6","warm5_r3","5\\% subsample, 3 starts, refinement")]
SET=[("A1","A1: $N{=}10^5$, $K{=}5$, 15\\,dB"),("B","B: $N{=}2{\\cdot}10^5$, $K{=}8$, 10\\,dB"),("A2","A2: $N{=}10^6$, $K{=}5$, 15\\,dB")]
out=[r"\begin{tabular}{lrrrrr}\toprule", r"Method & CAR & fail & time [s] & speed-up & $\Delta$CAR [90\% CI]\\\midrule"]
for tag,name in SET:
    L={e:[json.loads(l) for l in open(f"{e}_{tag}.log")] for e in ("exp5","exp6")}; n=len(L["exp5"]); thr=.95*ORACLE[tag]
    out.append(rf"\multicolumn{{6}}{{l}}{{\emph{{{name}, {n} seeds}}}}\\")
    for e,k,lab in SRC:
        R=L[e]; bt=np.array([r["batch_t4"]["time"] for r in R]); bc=np.array([r["batch_t4"]["car"] for r in R])
        c=np.array([r[k]["car"] for r in R]); t=np.array([r[k]["time"] for r in R])
        d="--" if k=="batch_t4" else "%+.3f [%+.3f, %+.3f]"%((c-bc).mean(),*ci(c-bc))
        out.append(rf"\quad {lab} & {c.mean():.3f} & {(c<thr).sum()}/{n} & {np.median(t):.2f} & {np.median(bt/t):.1f}$\times$ & {d}\\")
    out.append(r"\midrule" if tag!="A2" else "")
out.append(r"\bottomrule\end{tabular}")
open("../report/generated/tab_fast.tex","w").write("\n".join(out)+"\n")
