"""Speed of all implemented methods: outer iterations, transform pairs and wall-clock time to the target SNR (Sec. 11.13).
Parameters = those tuned in bench.py (results/bench.json); 20 test seeds; N = 1024; oracle stop at the target (SNR tracking on for all
methods, so timings include the same bookkeeping); wall-clock = min of 7 interleaved repetitions after a warm-up per seed, median over the successful seeds.
Writes results/speed_methods.json and results/speed_methods_table.tex.      python speed_methods.py"""
import json, time, numpy as np
from imat_accel import *
from config import SCEN, TEST
from bench import run_cfg as _run_cfg
def run_cfg(kind, kw, pr, tgt):
    if kind == "p0":
        with np.errstate(all="ignore"): return run_p0(pr, target_db=tgt)
    return _run_cfg(kind, kw, pr, tgt)
B = json.load(open("results/bench.json"))["res"]
METHODS = [("P0", None), ("M0s", "M0s (lam=1.8)"), ("M0", "M0"), ("M1", "M1 Chebyshev"), ("M2", "M2 CG"), ("M2+M4", "M2+M4 precond."),
           ("T2+M2", "T2 residual+M2"), ("T2 Rich.", "T2 Rich. (M0 step)"), ("T2+M2 Rich.", "T2+M2 Rich."), ("T3+M2", "T3 growth+M2"), ("M5", "M5 event-driven")]
def scenario(scen, tgt, reps=7):
    """Interleaved timing: for every seed the methods are run round-robin `reps` times, so slow drift of the machine hits all methods alike."""
    cfg = {short: (("p0", {}) if key is None else (B_sn[key]["kind"], B_sn[key]["kw"])) for short, key in METHODS}   # P0: own rules, nothing tuned, stopped at the target like the others
    for short, (kind, kw) in cfg.items():
        for _ in range(3): run_cfg(kind, kw, make_problem(seed=0, **scen), tgt)      # warm-up
    best = {m: [np.inf] * len(TEST) for m in cfg}; R_ = {m: [None] * len(TEST) for m in cfg}
    for i, sd in enumerate(TEST):
        for _ in range(reps):
            for m, (kind, kw) in cfg.items():
                pr = make_problem(seed=sd, **scen)
                t = time.perf_counter(); R = run_cfg(kind, kw, pr, tgt); dt = time.perf_counter() - t
                best[m][i] = min(best[m][i], dt); R_[m][i] = R
    out = {}
    for m, (kind, kw) in cfg.items():
        T, P, IT, OK = [], [], [], []
        for i in range(len(TEST)):
            R = R_[m][i]; p = R.pairs_to(tgt); OK.append(np.isfinite(p))
            if np.isfinite(p): T.append(best[m][i] * 1e3); P.append(p); IT.append(R.info["outer"] if kind == "m5" else R.info["iters"] if kind == "p0" else len(R.info["supp"]))
        f = lambda v: float(np.median(v)) if v else None
        out[m] = dict(ms=f(T), pairs=f(P), its=f(IT), succ=float(np.mean(OK)))
    return out
res = {}
for sn, (scen, tgt) in SCEN.items():
    B_sn = B[sn]; res[sn] = scenario(scen, tgt)
    for short, r in res[sn].items(): print(f"{sn[:22]:22s} {short:6s} its {r['its']} pairs {r['pairs']} ms {r['ms'] and round(r['ms'],2)} succ {r['succ']:.0%}", flush=True)
json.dump(res, open("results/speed_methods.json", "w"), indent=1)
scn = list(SCEN); ids = [s.split()[0] for s in scn]
def cell(r, k, best, fmt):
    if r[k] is None: return "--"
    t = fmt(r[k]) + ("" if r["succ"] >= 0.995 else f"\\,{{\\scriptsize({100*r['succ']:.0f}\\%)}}")
    return f"\\textbf{{{t}}}" if best else t
L = ["\\begin{tabular}{l" + "r" * len(scn) + "}\\toprule", "Method & " + " & ".join(ids) + "\\\\"]
for k, title, fmt in [("its", "Outer iterations (threshold steps)", lambda x: f"{x:.0f}"), ("pairs", "Transform pairs to the target", lambda x: f"{x:.1f}"),
                      ("ms", "Wall-clock time (ms)", lambda x: f"{x:.2f}")]:
    L.append(f"\\midrule\\multicolumn{{{len(scn)+1}}}{{l}}{{\\textit{{{title}}}}}\\\\")
    best = {sn: min([res[sn][m][k] for m, _ in METHODS if res[sn][m][k] is not None and res[sn][m]["succ"] >= 0.9] or [None]) for sn in scn}
    for m, _ in METHODS:
        L.append(m.replace("+", "{+}") + " & " + " & ".join(cell(res[sn][m], k, best[sn] is not None and res[sn][m][k] == best[sn] and res[sn][m]["succ"] >= 0.9, fmt) for sn in scn) + "\\\\")
L.append("\\bottomrule\\end{tabular}")
open("results/speed_methods_table.tex", "w").write("\n".join(L))
