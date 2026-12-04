"""Tables for the m-dependence study: ../report/generated/tab_msc.tex (theory) and tab_m.tex (SPARK vs batch at m=60,90)."""
import json, numpy as np
rng=np.random.default_rng(0)
def ci(d):
    d=np.asarray(d); b=d[rng.integers(0,len(d),(10000,len(d)))].mean(1); return np.percentile(b,[5,95])
# ---------- theory table
files={30:("theory.log",15),60:("theory_m60.log",2),120:("theory_m120.log",-2)}
def per(S,n,k): return np.array([np.median([r[k] for r in s["runs"] if r["n"]==n]) for s in S])
def need(nn,vals,target):
    v=np.maximum(np.asarray(vals),1e-6); ok=np.where(v<=target)[0]
    if len(ok)==0: return None
    i=ok[0]
    return float(nn[0]) if i==0 else float(np.exp(np.interp(np.log(target),[np.log(v[i]),np.log(v[i-1])],[np.log(nn[i]),np.log(nn[i-1])])))
rows=[]
for m,(f,snr) in files.items():
    S=[json.loads(l) for l in open(f)]; NS=sorted({r["n"] for r in S[0]["runs"]}); n=3200
    e,d,D,lam=[np.median(per(S,n,k)) for k in ("eps","delta","D","lam")]; cs=np.median([s["car_star"] for s in S])
    Dm=[np.median(per(S,x,"D")) for x in NS]; Lm=[cs-np.median(per(S,x,"car")) for x in NS]
    nD,nC=need(NS,Dm,0.01),need(NS,Lm,0.005)
    fmt=lambda v: r"$>12800$" if v is None else f"{v:,.0f}".replace(",","\\,")
    rows.append(f"{m} & {snr:g} & {cs:.3f} & {len(S)} & {n*e*e/m:.0f} & {lam:.4f} & {n*d*d/m:.1e} & {D/d:.1f} & {fmt(nD)} & {fmt(nC)}\\\\")
tab=[r"\begin{tabular}{rrrrrrrrrr}\toprule",r"$m$ & SNR [dB] & CAR$^\star$ & draws & $n\epsilon^2/m$ & $\Lambda$ & $n\delta^2/m$ & $D/\delta$ & $n$ for $D\le1\%$ & $n$ for $\Delta$CAR$\le0.005$\\\midrule"]+rows+[r"\bottomrule\end{tabular}"]
open("../report/generated/tab_msc.tex","w").write("\n".join(tab)+"\n"); print("\n".join(rows))
# ---------- SPARK vs batch at larger m
SRC=[("batch_t4","batch K-graphs (reference)"),("prune","exact pruning"),("sub5","5\\% subsample only"),("warm5","warm start ($p{=}5\\%$, $r{=}1$)"),
     ("warm2_r3","\\method{} ($p{=}2\\%$, $r{=}3$)"),("warm5_r3","\\method{} ($p{=}5\\%$, $r{=}3$)")]
out=[r"\begin{tabular}{lrrrrr}\toprule",r"Method & CAR & fail & time [s] & speed-up & $\Delta$CAR [90\% CI]\\\midrule"]
for tag,name in (("m60","$m{=}60$, SNR 2\\,dB"),("m90","$m{=}90$, SNR 0\\,dB"),("m120","$m{=}120$, SNR $-2$\\,dB")):
    R=[json.loads(l) for l in open(f"exp7_{tag}.log")]; n=len(R); orc=np.mean([r["oracle"] for r in R]); thr=.95*orc
    bt=np.array([r["batch_t4"]["time"] for r in R]); bc=np.array([r["batch_t4"]["car"] for r in R])
    out.append(rf"\multicolumn{{6}}{{l}}{{\emph{{{name}, $N{{=}}10^5$, $K{{=}}5$, {n} seeds, oracle {orc:.3f}}}}}\\")
    for k,lab in SRC:
        c=np.array([r[k]["car"] for r in R]); t=np.array([r[k]["time"] for r in R])
        d="--" if k=="batch_t4" else "%+.3f [%+.3f, %+.3f]"%((c-bc).mean(),*ci(c-bc))
        out.append(rf"\quad {lab} & {c.mean():.3f} & {(c<thr).sum()}/{n} & {np.median(t):.2f} & {np.median(bt/t):.1f}$\times$ & {d}\\")
    out.append(r"\midrule" if tag!="m120" else "")
out.append(r"\bottomrule\end{tabular}"); open("../report/generated/tab_m.tex","w").write("\n".join(out)+"\n")
