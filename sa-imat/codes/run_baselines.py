"""IMAT and SA-IMAT against methods that do not need K (FISTA with continuation, AMP, SL0).
Every parameter of IMAT, FISTA-C, AMP and SL0 is tuned per scenario on TUNE_SEEDS (mean pairs to the target, failure = 200); SA-IMAT has none.
python run_baselines.py [scenario ...]  ->  results_baselines.md / .csv / _table.tex
"""
import csv, itertools, os, sys
import numpy as np
from sa_imat import solve
from baselines import fista_c, amp, sl0, solve_gen
from scenarios import SCENARIOS, TUNE_SEEDS, TEST_SEEDS, make

MAXIT, REPEATS = 200, 3
HERE = os.path.dirname(os.path.abspath(__file__))
GRIDS = {
    "IMAT": [dict(alpha=a) for a in (0.05, 0.07, 0.1, 0.14, 0.2, 0.28, 0.4, 0.57, 0.8)],
    "FISTA-C": [dict(q=q, f=f) for q in (0.7, 0.8, 0.9, 0.95) for f in (1e-4, 1e-3, 1e-2, 1e-1)],
    "AMP": [dict(theta=t) for t in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5)],
    "SL0": [dict(c=c, sigma_min=s) for c in (0.5, 0.7, 0.85, 0.95) for s in (1e-3, 1e-2, 1e-1)],
    "SA-IMAT": [dict()],
}


def run_one(method, prm, prob, target, min_pairs):
    if method == "IMAT":
        r = solve("imat", prob, prm["alpha"], MAXIT, target, min_it=min_pairs)
        return dict(hit=r["hit"], snr60=r["snr"][59] if len(r["snr"]) >= 60 else r["snr"][-1], t_hit=r["t_hit"], t_all=r["t_all"])
    if method == "SA-IMAT":
        r = solve("sa", prob, None, MAXIT, target, min_it=min_pairs)
        return dict(hit=r["hit"], snr60=r["snr"][59] if len(r["snr"]) >= 60 else r["snr"][-1], t_hit=r["t_hit"], t_all=r["t_all"])
    gen = {"FISTA-C": lambda: fista_c(prob, **prm), "AMP": lambda: amp(prob, **prm), "SL0": lambda: sl0(prob, **prm)}[method]()
    return solve_gen(gen, prob, target, MAXIT, min_pairs)


def tune(method, scn):
    best = None
    for prm in GRIDS[method]:
        v = []
        for sd in TUNE_SEEDS:
            prob, tgt = make(scn, sd)
            h = run_one(method, prm, prob, tgt, 0)["hit"]
            v.append(h if h else MAXIT)
        if best is None or np.mean(v) < best[0]: best = (np.mean(v), prm)
    return best[1]


def evaluate(method, scn, prm):
    R = []
    for sd in TEST_SEEDS:
        prob, tgt = make(scn, sd)
        r = run_one(method, prm, prob, tgt, 60)
        for _ in range(REPEATS - 1):
            q = run_one(method, prm, make(scn, sd)[0], tgt, 60)
            r["t_all"] = min(r["t_all"], q["t_all"])
            if r["t_hit"] is not None: r["t_hit"] = min(r["t_hit"], q["t_hit"])
        R.append(r)
    ok = [r["hit"] for r in R if r["hit"]]
    return dict(pairs=np.mean([r["hit"] if r["hit"] else MAXIT for r in R]), succ=100 * len(ok) / len(R),
                median=float(np.median(ok)) if ok else float("nan"),
                ms=1e3 * np.mean([r["t_hit"] if r["t_hit"] is not None else r["t_all"] for r in R]),
                snr60=np.mean([min(r["snr60"], 100) for r in R]))


if __name__ == "__main__":
    scns = sys.argv[1:] or list(SCENARIOS)
    rows = []
    for scn in scns:
        for m in GRIDS:
            prm = tune(m, scn); e = evaluate(m, scn, prm)
            rows.append(dict(scenario=scn, method=m, params=" ".join(f"{k}={v:g}" for k, v in prm.items()), **e))
            print(f"{scn:4s} {m:8s} {rows[-1]['params']:22s} pairs={e['pairs']:6.1f} succ={e['succ']:4.0f}% ms={e['ms']:6.1f} snr60={e['snr60']:6.1f}", flush=True)
    keys = ["scenario", "method", "params", "pairs", "median", "succ", "ms", "snr60"]
    with open(os.path.join(HERE, "results_baselines.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(keys)
        for r in rows: w.writerow([round(r[k], 4) if isinstance(r[k], float) else r[k] for k in keys])
    with open(os.path.join(HERE, "results_baselines.md"), "w") as f:
        f.write("| scenario | " + " | ".join(GRIDS) + " |\n|---|" + "---|" * len(GRIDS) + "\n")
        for scn in scns:
            f.write(f"| {scn} | " + " | ".join("{:.0f} / {:.0f}% / {:.0f} / {:.0f}".format(*[next(r for r in rows if r['scenario'] == scn and r['method'] == m)[k] for k in ("pairs", "succ", "ms", "snr60")]) for m in GRIDS) + " |\n")
        f.write("\nCell: pairs to the target (failure = 200) / success % / ms to the target / SNR after 60 pairs (dB). Tuned parameters are in results_baselines.csv.\n")
    with open(os.path.join(HERE, "results_baselines_table.tex"), "w") as f:
        f.write("\\begin{tabular}{llrrrr}\n\\toprule\nscenario & method & pairs & success \\% & ms & SNR$_{60}$ (dB)\\\\\n\\midrule\n")
        for k, scn in enumerate(scns):
            rs = [next(r for r in rows if r["scenario"] == scn and r["method"] == m) for m in GRIDS]
            best = min(r["pairs"] for r in rs)
            for j, r in enumerate(rs):
                p_ = f"{r['pairs']:.0f}"; p_ = f"\\textbf{{{p_}}}" if r["pairs"] == best else p_
                f.write(f"{scn if j == 0 else ''} & {r['method']} & {p_} & {r['succ']:.0f} & {r['ms']:.1f} & {r['snr60']:.0f}\\\\\n")
            if k < len(scns) - 1: f.write("\\midrule\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
