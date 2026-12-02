import json, sys, numpy as np
ORACLE = dict(A1=0.938, B=0.888, A2=0.938)
rng = np.random.default_rng(0)
def ci(d):
    d=np.asarray(d); b=d[rng.integers(0,len(d),(10000,len(d)))].mean(1); return np.percentile(b,[5,95])
ROWS=[("batch_t4","batch K-graphs, tol $10^{-4}$ (baseline)"),("batch_t3","batch K-graphs, tol $10^{-3}$"),
      ("batch_t2","batch K-graphs, tol $10^{-2}$"),("sub2","batch on 2\\% subsample"),("sub5","batch on 5\\% subsample"),
      ("sub10","batch on 10\\% subsample"),("mb_noema","mini-batch, no EMA ($\\alpha{=}1$)"),("egraphs","e-graphs ($R{=}2$)")]
SET=[("A1","A1: $N{=}10^5$, $K{=}5$, 15\\,dB"),("B","B: $N{=}2{\\cdot}10^5$, $K{=}8$, 10\\,dB"),("A2","A2: $N{=}10^6$, $K{=}5$, 15\\,dB")]
out=[r"\begin{tabular}{lrrrrr}\toprule", r"Method & CAR & fail & time [s] & speed-up & $\Delta$CAR [90\% CI]\\\midrule"]
for tag,name in SET:
    R=[json.loads(l) for l in open(f"exp4_{tag}.log")]; n=len(R); thr=.95*ORACLE[tag]
    bt=np.array([r["batch_t4"]["time"] for r in R]); bc=np.array([r["batch_t4"]["car"] for r in R])
    out.append(rf"\multicolumn{{6}}{{l}}{{\emph{{{name}, {n} seeds}}}}\\")
    for k,lab in ROWS:
        c=np.array([r[k]["car"] for r in R]); t=np.array([r[k]["time"] for r in R])
        if k=="batch_t4": d="--"
        else:
            lo,hi=ci(c-bc); d=f"{(c-bc).mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
        out.append(rf"\quad {lab} & {c.mean():.3f} & {(c<thr).sum()}/{n} & {np.median(t):.2f} & {np.median(bt/t):.1f}$\times$ & {d}\\")
    out.append(r"\midrule" if tag!="A2" else "")
out.append(r"\bottomrule\end{tabular}")
open("../report/generated/tab_base.tex","w").write("\n".join(out)+"\n")
print("\n".join(out))
