"""Comparison table: IMAT, Richardson-1, Richardson-2, Chebyshev (alpha tuned per scenario on TUNE_SEEDS) and SA-IMAT (nothing tuned per scenario).

python run_table.py            -> results.md, results.csv, results_table.tex in this folder
Metrics per scenario and method, averaged over the 40 test seeds:
  iters  mean iterations to the target (failure counts as MAXIT = 200); one iteration = one transform pair
  pairs  transform pairs actually executed up to the target (counted calls / 2)
  succ   percentage of runs that reach the target within MAXIT
  ms     mean wall time of the iteration loop until the target (all MAXIT if it fails), without SNR bookkeeping;
         fastest of 3 identical runs per problem
  ms/it  mean wall time per iteration
  snr60  SNR (dB, clipped at 100) after 60 iterations
"""
import csv, os, sys
import numpy as np
from sa_imat import solve
from scenarios import SCENARIOS, TUNE_SEEDS, TEST_SEEDS, make

MAXIT = 200
REPEATS = 3                                  # timing: fastest of 3 identical runs
ALPHAS = [0.05, 0.07, 0.1, 0.14, 0.2, 0.28, 0.4, 0.57, 0.8]
NAMES = {"imat": "IMAT", "order1": "Richardson-1", "order2": "Richardson-2", "cheb": "Chebyshev", "sa": "SA-IMAT"}
HERE = os.path.dirname(os.path.abspath(__file__))


def tune_alpha(method, scn):
    score = []
    for a in ALPHAS:
        v = []
        for sd in TUNE_SEEDS:
            prob, tgt = make(scn, sd)
            h = solve(method, prob, a, MAXIT, tgt, min_it=0)["hit"]
            v.append(h if h else MAXIT)
        score.append(np.mean(v))
    return ALPHAS[int(np.argmin(score))]


def evaluate(method, scn, alpha):
    R = []
    for sd in TEST_SEEDS:
        prob, tgt = make(scn, sd)
        r = solve(method, prob, alpha, MAXIT, tgt, min_it=60)
        for _ in range(REPEATS - 1):                     # deterministic run, only the timing changes: keep the fastest
            q = solve(method, make(scn, sd)[0], alpha, MAXIT, tgt, min_it=60)
            r["t_all"] = min(r["t_all"], q["t_all"])
            if r["t_hit"] is not None: r["t_hit"] = min(r["t_hit"], q["t_hit"])
        R.append((r, prob.calls))
    hit = [r["hit"] for r, _ in R]
    ok = [h for h in hit if h]
    out = dict(
        iters=np.mean([h if h else MAXIT for h in hit]),
        pairs=None,                                          # filled below: iterations x measured pairs per iteration
        succ=100 * len(ok) / len(hit),
        median=float(np.median(ok)) if ok else float("nan"),
        ms=1e3 * np.mean([r["t_hit"] if r["t_hit"] is not None else r["t_all"] for r, _ in R]),
        ms_it=1e3 * np.mean([r["t_all"] / r["iters"] for r, _ in R]),
        snr60=np.mean([min(r["snr"][59], 100) for r, _ in R]),
        pairs_per_iter=np.mean([r["pairs"] / r["iters"] for r, _ in R]),
    )
    out["pairs"] = out["iters"] * out["pairs_per_iter"]   # counted calls of A and AH per iteration, divided by 2
    return out


if __name__ == "__main__":
    scns = sys.argv[1:] or list(SCENARIOS)
    rows = []
    for scn in scns:
        for m in NAMES:
            al = None if m == "sa" else tune_alpha(m, scn)
            e = evaluate(m, scn, al)
            assert abs(e["pairs_per_iter"] - 1) < 1e-9, "one iteration must be one pair"
            rows.append(dict(scenario=scn, method=NAMES[m], alpha=al, **e))
            print(f"{scn:4s} {NAMES[m]:8s} alpha={al}  iters={e['iters']:6.1f}  succ={e['succ']:4.0f}%  ms={e['ms']:6.1f}  snr60={e['snr60']:6.1f}", flush=True)
    keys = ["scenario", "method", "alpha", "iters", "pairs", "median", "succ", "ms", "ms_it", "snr60"]
    with open(os.path.join(HERE, "results.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(keys)
        for r in rows: w.writerow([r[k] if not isinstance(r[k], float) else round(r[k], 4) for k in keys])
    fmt = lambda r: f"{r['iters']:.0f} / {r['succ']:.0f}% / {r['ms']:.0f} / {r['snr60']:.0f}"
    with open(os.path.join(HERE, "results.md"), "w") as f:
        f.write("| scenario | " + " | ".join(NAMES.values()) + " |\n|---|" + "---|" * len(NAMES) + "\n")
        for scn in scns:
            f.write(f"| {scn} | " + " | ".join(fmt(next(r for r in rows if r['scenario'] == scn and r['method'] == NAMES[m])) for m in NAMES) + " |\n")
        f.write("\nCell: iterations (= transform pairs) to the target, failures count as 200 / success % / ms to the target / SNR after 60 iterations (dB).\n")
        f.write("alpha chosen on the tune seeds: " + ", ".join(f"{r['scenario']} {r['method']}={r['alpha']}" for r in rows if r['alpha'] is not None) + "\n")

    with open(os.path.join(HERE, "results_table.tex"), "w") as f:
        f.write("\\begin{tabular}{llrrrrr}\n\\toprule\n")
        f.write("scenario & method & $\\alpha$ & iterations & success \\% & ms & SNR$_{60}$ (dB)\\\\\n\\midrule\n")
        for k, scn in enumerate(scns):
            rs = [next(r for r in rows if r["scenario"] == scn and r["method"] == NAMES[m]) for m in NAMES]
            best = min(r["iters"] for r in rs)
            for j, r in enumerate(rs):
                it = f"{r['iters']:.0f}"; it = f"\\textbf{{{it}}}" if r["iters"] == best else it
                al = "--" if r["alpha"] is None else f"{r['alpha']:g}"
                f.write(f"{scn if j == 0 else ''} & {r['method']} & {al} & {it} & {r['succ']:.0f} & {r['ms']:.1f} & {r['snr60']:.0f}\\\\\n")
            if k < len(scns) - 1: f.write("\\midrule\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
