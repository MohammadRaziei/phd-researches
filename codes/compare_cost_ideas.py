"""Test two cost-reduction ideas on emulated QOMP and QHTP.

Usage (from the project root):
    python codes/compare_cost_ideas.py            # 20 trials per point
    python codes/compare_cost_ideas.py --quick

Ideas
    fixed eps_f : norm estimates use a fixed relative error (default 0.1) instead of
                  eps_i / 10. Removes most of the 1/eps_f term from the query count.
    growth      : QHTP target sparsity grows over the first iterations
                  ([s/2, s] or [s/4, s/2, s]) so early projections use a smaller support.

Algorithms (all emulated, Grover top-s accounting for QHTP):
    QOMP                eps_f = eps_i / 10
    QOMP  ef=fixed
    QHTP-G              eps_f = eps_i / 10
    QHTP-G ef=fixed
    QHTP-G ef=fixed, grow s/2->s
    QHTP-G ef=fixed, grow s/4->s/2->s

Query model as in compare_qomp.py, with s replaced by the target sparsity of each
iteration for QHTP. Outputs (results/): ideas.csv, ideas_summary.csv, ideas.png,
ideas_cost.png.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from algorithms import debias, htp, omp, snr_db
from problems import make_problem
from qsim import ErrorModel, QuantumEmulator

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
N_ATOMS, S = 700, 40
SQ_M = np.sqrt(N_ATOMS)
EF_FIXED = 0.1

ALGS = ["QOMP", "QOMP ef=fixed", "QHTP-G", "QHTP-G ef=fixed",
        "QHTP-G ef=fixed grow s/2", "QHTP-G ef=fixed grow s/4"]


def metrics(x_true, support, Phi, y):
    ts = set(np.flatnonzero(x_true))
    return (len(ts & set(int(j) for j in support)) / len(ts),
            snr_db(x_true, debias(Phi, y, support)))


def q_qomp(emu, hist, eps_f):
    return sum((SQ_M / e + 1.0 / eps_f) * (1.0 + np.sqrt(k)) / g
               for k, (e, g) in enumerate(zip(emu.sweep_eps, hist["gamma"])))


def q_qhtp(emu, hist, eps_f):
    return sum((np.sqrt(su * N_ATOMS) / e + 3.0 / eps_f) * (1.0 + np.sqrt(sz)) / g
               for e, g, sz, su in zip(emu.sweep_eps, hist["gamma"], hist["size"], hist["s_used"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--trials", type=int, default=20)
    args = ap.parse_args()
    if args.quick:
        args.trials = 3
    RESULTS.mkdir(exist_ok=True)

    settings = [200, 150]
    eps_grid = [1e-3, 1e-2, 3e-2, 1e-1]
    rows = []

    def add(n_meas, alg, mode, eps, t, m, q, iters):
        rows.append(dict(n_meas=n_meas, algorithm=alg, mode=mode, eps_i=eps, trial=t,
                         support_frac=m[0], snr_debiased=m[1], queries=q, iters=iters))

    for n_meas in settings:
        for t in range(args.trials):
            Phi, y, x = make_problem(n_meas, N_ATOMS, S, seed=t)
            ynorm = float(np.linalg.norm(y))
            for mode in ("absolute", "relative"):
                for e in eps_grid:
                    def mk(ef, seed):
                        return QuantumEmulator(ErrorModel(eps_i=e, eps_f=ef, mode=mode, seed=seed), y_norm=ynorm)
                    for name, ef in (("QOMP", e / 10), ("QOMP ef=fixed", EF_FIXED)):
                        emu = mk(ef, 1000 + t)
                        _, h = omp(Phi, y, S, emu=emu)
                        add(n_meas, name, mode, e, t, metrics(x, h["support"], Phi, y),
                            q_qomp(emu, h, ef), h["iterations"])
                    for name, ef, sched in (("QHTP-G", e / 10, None),
                                            ("QHTP-G ef=fixed", EF_FIXED, None),
                                            ("QHTP-G ef=fixed grow s/2", EF_FIXED, [S // 2, S]),
                                            ("QHTP-G ef=fixed grow s/4", EF_FIXED, [S // 4, S // 2, S])):
                        emu = mk(ef, 4000 + t)
                        _, h = htp(Phi, y, S, iters=300, emu=emu, patience=3, s_schedule=sched)
                        add(n_meas, name, mode, e, t, metrics(x, h["support"], Phi, y),
                            q_qhtp(emu, h, ef), h["iterations"])

    with open(RESULTS / "ideas.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def sel(n_meas, alg, mode, e):
        return [r for r in rows if r["n_meas"] == n_meas and r["algorithm"] == alg
                and r["mode"] == mode and r["eps_i"] == e]

    with open(RESULTS / "ideas_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n_meas", "mode", "eps_i", "algorithm", "support_frac_mean", "iters_median", "queries_median"])
        for n_meas in settings:
            for mode in ("absolute", "relative"):
                for e in eps_grid:
                    for alg in ALGS:
                        ss = sel(n_meas, alg, mode, e)
                        w.writerow([n_meas, mode, e, alg, f"{np.mean([r['support_frac'] for r in ss]):.3f}",
                                    int(np.median([r["iters"] for r in ss])),
                                    f"{np.median([r['queries'] for r in ss]):.3e}"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {"QOMP": ("C0", "o", "-"), "QOMP ef=fixed": ("C0", "o", "--"),
             "QHTP-G": ("C3", "D", "-"), "QHTP-G ef=fixed": ("C3", "D", "--"),
             "QHTP-G ef=fixed grow s/2": ("C1", "^", "--"), "QHTP-G ef=fixed grow s/4": ("C2", "v", "--")}
    for fname, field, ylabel, logy in (("ideas.png", "support_frac", "mean fraction of true support", False),
                                       ("ideas_cost.png", "queries", "median queries (illustrative)", True)):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=(not logy))
        for i, mode in enumerate(("absolute", "relative")):
            for j, n_meas in enumerate(settings):
                ax = axes[i][j]
                for alg in ALGS:
                    c, mk_, ls = style[alg]
                    f = np.median if logy else np.mean
                    ys = [f([r[field] for r in sel(n_meas, alg, mode, e)]) for e in eps_grid]
                    (ax.loglog if logy else ax.semilogx)(eps_grid, ys, marker=mk_, color=c, ls=ls, label=alg)
                ax.set_title(f"{n_meas} meas., {mode}", fontsize=10)
                ax.grid(alpha=0.3)
                if i == 1:
                    ax.set_xlabel(r"$\epsilon_i$")
                if j == 0:
                    ax.set_ylabel(ylabel)
        axes[0][0].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(RESULTS / fname, dpi=150)
    print("done ->", RESULTS)


if __name__ == "__main__":
    main()
