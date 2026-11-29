"""Speed and computational cost of the literature baselines against the IMAT family (Sec. 11.12).
Part A: iterations, transform pairs and wall-clock time to the target on the 7 scenarios, same protocol as speed_methods.py (20 test seeds, N = 1024,
        oracle stop, SNR tracking on for all, min of 7 interleaved repetitions after warm-up, median over the successful seeds). Parameters: those tuned in
        bench.py / bench_baselines.py.
Part B: scaling with N (K = 0.03 N, p = 0.3, flat amplitudes, 4 seeds, min of 3 repetitions): time per run, pairs, time per pair and the time of a bare
        DCT pair (idct + dct), which is the O(N log N) building block of every method.
Writes results/speed_baselines.json, results/speed_baselines_table.tex, results/complexity_table.tex, results/scaling_table.tex.   python speed_baselines.py   [timing]"""
import json, time
import numpy as np
from scipy.fft import dct, idct
from config import SCEN, TEST
from imat_accel import make_problem
from bench import run_cfg as _run_cfg
from baselines import run_baseline

B = json.load(open("results/bench.json"))["res"]; BL = json.load(open("results/bench_baselines.json"))["res"]
METHODS = [("CGIHT-R", "b", "CGIHT restarted"), ("CGIHT", "b", "CGIHT"), ("NIHT", "b", "NIHT"), ("HTP", "b", "HTP"), ("AMP", "b", "AMP"),
           ("M0", "o", "M0"), ("T2 Rich.", "o", "T2 Rich. (M0 step)"), ("T2+M2", "o", "T2 residual+M2")]


def go(src, kind, kw, pr, tgt):
    if src == "b": return run_baseline(kind, pr, target_db=tgt, **kw)
    return _run_cfg(kind, kw, pr, tgt)


def iters(src, kind, R): return len(R.hist) if src == "b" else len(R.info["supp"])


def scenario(sn, scen, tgt, reps=7):
    cfg = {m: (src, (BL[sn][key] if src == "b" else B[sn][key])["kind"], (BL[sn][key] if src == "b" else B[sn][key])["kw"]) for m, src, key in METHODS}
    for m, (src, kind, kw) in cfg.items():
        for _ in range(3): go(src, kind, kw, make_problem(seed=0, **scen), tgt)                       # warm-up
    best = {m: [np.inf] * len(TEST) for m in cfg}; R_ = {m: [None] * len(TEST) for m in cfg}
    for i, sd in enumerate(TEST):
        for _ in range(reps):
            for m, (src, kind, kw) in cfg.items():
                pr = make_problem(seed=sd, **scen); t = time.perf_counter(); R = go(src, kind, kw, pr, tgt); dt = time.perf_counter() - t
                best[m][i] = min(best[m][i], dt); R_[m][i] = R
    out = {}
    for m, (src, kind, kw) in cfg.items():
        T, P, IT, OK = [], [], [], []
        for i in range(len(TEST)):
            R = R_[m][i]; p = R.pairs_to(tgt); OK.append(np.isfinite(p))
            if np.isfinite(p): T.append(best[m][i] * 1e3); P.append(p); IT.append(iters(src, kind, R))
        f = lambda v: float(np.median(v)) if v else None
        out[m] = dict(ms=f(T), pairs=f(P), its=f(IT), succ=float(np.mean(OK)))
    return out


def scaling(sizes=(1024, 4096, 16384, 65536), seeds=(0, 1, 2, 3), reps=3):
    ref = B["S1a sparse K=30"]; res = {}                                           # IMAT parameters tuned at N = 1024 on S1a (K = 30)
    cfgs = {"CGIHT-R": ("b", "cgiht_r", None), "NIHT": ("b", "niht", None), "AMP": ("b", "amp", dict(theta=1.8)), "M0": ("o", ref["M0"]["kind"], ref["M0"]["kw"]),
            "T2+M2": ("o", ref["T2 residual+M2"]["kind"], ref["T2 residual+M2"]["kw"])}
    for N in sizes:
        scen = dict(N=N, K=int(0.03 * N), p=0.3, amp="flat"); x = np.random.default_rng(0).normal(size=N)
        t = min(_time(lambda: dct(idct(x, norm="ortho"), norm="ortho")) for _ in range(20)); res[N] = {"DCT pair (us)": t * 1e6}
        for m, (src, kind, kw) in cfgs.items():
            kw = dict(K=scen["K"]) if m in ("CGIHT-R", "NIHT") else kw
            ts, ps, its = [], [], []
            for sd in seeds:
                best = np.inf
                for _ in range(reps):
                    pr = make_problem(seed=sd, **scen); t0 = time.perf_counter(); R = go(src, kind, kw, pr, 40); best = min(best, time.perf_counter() - t0)
                p = R.pairs_to(40)
                if np.isfinite(p): ts.append(best * 1e3); ps.append(p); its.append(iters(src, kind, R))
            res[N][m] = dict(ms=float(np.median(ts)) if ts else None, pairs=float(np.median(ps)) if ps else None, its=float(np.median(its)) if its else None, succ=len(ts) / len(seeds))
            print(f"N={N:6d} {m:8s} ms {res[N][m]['ms']} pairs {res[N][m]['pairs']} succ {res[N][m]['succ']:.0%}", flush=True)
    return res


def _time(f):
    t = time.perf_counter(); f(); return time.perf_counter() - t


if __name__ == "__main__":
    res = {}
    for sn, (scen, tgt) in SCEN.items():
        res[sn] = scenario(sn, scen, tgt)
        for m, r in res[sn].items(): print(f"{sn[:22]:22s} {m:8s} its {r['its']} pairs {r['pairs']} ms {r['ms'] and round(r['ms'], 2)} succ {r['succ']:.0%}", flush=True)
    sc = scaling(); json.dump(dict(scenarios=res, scaling={str(k): v for k, v in sc.items()}), open("results/speed_baselines.json", "w"), indent=1)

    scn = list(SCEN); ids = [s.split()[0] for s in scn]
    def cell(r, k, best, fmt):
        if r[k] is None: return "--"
        t = fmt(r[k]) + ("" if r["succ"] >= 0.995 else f"\\,{{\\scriptsize({100 * r['succ']:.0f}\\%)}}")
        return f"\\textbf{{{t}}}" if best else t
    L = ["\\begin{tabular}{l" + "r" * len(scn) + "}\\toprule", "Method & " + " & ".join(ids) + "\\\\"]
    for k, title, fmt in [("its", "Outer iterations", lambda x: f"{x:.0f}"), ("pairs", "Transform pairs to the target", lambda x: f"{x:.1f}"), ("ms", "Wall-clock time (ms)", lambda x: f"{x:.2f}")]:
        L.append(f"\\midrule\\multicolumn{{{len(scn) + 1}}}{{l}}{{\\textit{{{title}}}}}\\\\")
        best = {sn: min([res[sn][m][k] for m, _, _ in METHODS if res[sn][m][k] is not None and res[sn][m]["succ"] >= 0.9] or [None]) for sn in scn}
        for m, _, _ in METHODS:
            L.append(m.replace("+", "{+}") + " & " + " & ".join(cell(res[sn][m], k, best[sn] is not None and res[sn][m][k] == best[sn] and res[sn][m]["succ"] >= 0.9, fmt) for sn in scn) + "\\\\")
    L.append("\\bottomrule\\end{tabular}"); open("results/speed_baselines_table.tex", "w").write("\n".join(L))

    # complexity table: analytic cost per outer iteration (counted from the code) + measured pairs / iteration and microseconds per pair
    ANALYTIC = {"NIHT": ("1.5", "$A x$, $A^\\top r$, $A P_T r$", "top-$K$ selection"), "CGIHT-R": ("1.5", "$A x$, $A^\\top r$, $A P_T p$", "top-$K$, support test"),
                "CGIHT": ("2.0", "$A x$, $A^\\top r$, $A P_T r$, $A P_T p_{\\rm prev}$", "top-$K$"), "HTP": ("$1.5+(1+n_{\\rm CG})$", "NIHT step + CG on $F_T$ (1 pair per mat-vec, $n_{\\rm CG}\\le30$)", "top-$K$"),
                "AMP": ("1.0", "$A x$, $A^\\top z$", "soft threshold, $\\lVert z\\rVert$"), "M0": ("1.0", "$A c$, $A^\\top r$", "hard threshold"),
                "T2 Rich.": ("1.0", "$A c$, $A^\\top r$", "hard threshold, $\\lVert r\\rVert$"), "T2+M2": ("$1.0+n_{\\rm CG}$", "plain step, then CG on the stable support (1 pair per mat-vec, $n_{\\rm CG}\\le30$)", "hard threshold, $\\lVert r\\rVert$")}
    C = ["\\begin{tabular}{llllrr}\\toprule", "Method & pairs / iteration (code) & transforms & non-transform work & measured pairs / it. & measured $\\mu$s / pair\\\\\\midrule"]
    for m, _, _ in METHODS:
        ppi = float(np.median([res[sn][m]["pairs"] / res[sn][m]["its"] for sn in scn if res[sn][m]["its"]])) if any(res[sn][m]["its"] for sn in scn) else None
        upp = float(np.median([res[sn][m]["ms"] * 1e3 / res[sn][m]["pairs"] for sn in scn if res[sn][m]["ms"]])) if any(res[sn][m]["ms"] for sn in scn) else None
        a = ANALYTIC[m]; C.append(f"{m.replace('+', '{+}')} & {a[0]} & {a[1]} & {a[2]} & {ppi:.2f} & {upp:.0f}\\\\")
    C.append("\\bottomrule\\end{tabular}"); open("results/complexity_table.tex", "w").write("\n".join(C))

    S = ["\\begin{tabular}{rrrrrrr}\\toprule", "$N$ & DCT pair ($\\mu$s) & " + " & ".join(f"{m} (ms / pairs)" for m in ["CGIHT-R", "NIHT", "AMP", "M0", "T2+M2"]) + "\\\\\\midrule"]
    S[1] = "$N$ & DCT pair ($\\mu$s) & CGIHT-R & NIHT & AMP & M0 & T2+M2\\\\\\midrule"
    for N, r in sc.items():
        cells = [("--" if r[m]["ms"] is None else f"{r[m]['ms']:.1f} / {r[m]['pairs']:.1f}" + ("" if r[m]["succ"] >= 1 else f" ({100 * r[m]['succ']:.0f}\\%)")) for m in ["CGIHT-R", "NIHT", "AMP", "M0", "T2+M2"]]
        S.append(f"{N} & {r['DCT pair (us)']:.1f} & " + " & ".join(cells) + "\\\\")
    S.append("\\bottomrule\\end{tabular}"); open("results/scaling_table.tex", "w").write("\n".join(S))
