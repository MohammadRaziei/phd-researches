"""Compare emulated QOMP with QNIHT and its improved variants.

Usage (from the project root):
    python codes/compare_qomp.py            # 20 trials per point
    python codes/compare_qomp.py --quick

Algorithms
    OMP / NIHT / HTP (classical)  reference, no noise
    QOMP            emulated, error-resetting, one max finding per iteration
    QNIHT (orig)    NIHT, top-s by s rounds of max finding, no early stop (cap 300)
    QNIHT-G         NIHT + top-s by Grover with unknown number of marked items
                    (cost sqrt(m*s) instead of s*sqrt(m)) + stop when the support is
                    unchanged for 3 iterations                           [improvements 2, 3]
    QHTP-G          normalized HTP (exact least-squares on the support every iteration,
                    i.e. the QSVT projection) + Grover top-s + stagnation stop
                                                                         [improvements 1, 2, 3]

Error modes (see qsim.py)
    absolute : fixed precision eps_i for every sweep
    relative : adaptive precision, eps_eff = eps_i * ||r|| / ||y||; costs are charged
               with the eps_eff of every sweep

Illustrative query counts (constants and polylog dropped), per iteration k:
    QOMP     (sqrt(m)/eps_eff + 1/eps_f) * (1 + sqrt|Lambda_k|) / gamma_k
    QNIHT    top / eps_eff + (norm estimates) / eps_f,  top = s*sqrt(m) or sqrt(m*s)
    QHTP-G   (sqrt(m*s)/eps_eff + 3/eps_f) * (1 + sqrt|S_k|) / gamma_k
QOMP's coefficient-estimation stage is not counted (coefficients are exact least squares
here for QOMP and, for the "debiased" metric, for all algorithms). QNIHT's LCU overhead for
preparing Phi x_k is not counted either.

Outputs (results/): compare.csv, compare_summary.csv, compare.png (support recovery),
compare_cost.png (queries)
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from algorithms import debias, htp, niht, omp, snr_db
from problems import make_problem
from qsim import ErrorModel, QuantumEmulator

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
N_ATOMS, S = 700, 40
SQ_M = np.sqrt(N_ATOMS)

QUANTUM = ["QOMP", "QNIHT (orig)", "QNIHT-G", "QHTP-G"]
CLASSICAL = ["OMP", "NIHT", "HTP"]


def metrics(x_true, support, Phi, y):
    ts = set(np.flatnonzero(x_true))
    frac = len(ts & set(int(j) for j in support)) / len(ts)
    return frac, snr_db(x_true, debias(Phi, y, support))


def q_qomp(emu, hist, eps_f):
    return sum((SQ_M / e + 1.0 / eps_f) * (1.0 + np.sqrt(k)) / g
               for k, (e, g) in enumerate(zip(emu.sweep_eps, hist["gamma"])))


def q_qniht(emu, eps_f, top):
    return sum(top / e for e in emu.sweep_eps) + emu.n_norm / eps_f


def q_qhtp(emu, hist, eps_f):
    return sum((np.sqrt(S) * SQ_M / e + 3.0 / eps_f) * (1.0 + np.sqrt(sz)) / g
               for e, g, sz in zip(emu.sweep_eps, hist["gamma"], hist["size"]))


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
            xo, h = omp(Phi, y, S)
            add(n_meas, "OMP", "-", 0.0, t, metrics(x, h["support"], Phi, y), float("nan"), h["iterations"])
            xn, h = niht(Phi, y, S, iters=300)
            add(n_meas, "NIHT", "-", 0.0, t, metrics(x, h["support"], Phi, y), float("nan"), len(h["residual"]))
            xh, h = htp(Phi, y, S, iters=300)
            add(n_meas, "HTP", "-", 0.0, t, metrics(x, h["support"], Phi, y), float("nan"), h["iterations"])

            for mode in ("absolute", "relative"):
                for e in eps_grid:
                    ef = e / 10
                    mk = lambda seed: QuantumEmulator(ErrorModel(eps_i=e, eps_f=ef, mode=mode, seed=seed),
                                                      y_norm=float(np.linalg.norm(y)))
                    emu = mk(1000 + t)
                    _, h = omp(Phi, y, S, emu=emu)
                    add(n_meas, "QOMP", mode, e, t, metrics(x, h["support"], Phi, y),
                        q_qomp(emu, h, ef), h["iterations"])

                    emu = mk(2000 + t)
                    _, h = niht(Phi, y, S, iters=300, emu=emu)
                    add(n_meas, "QNIHT (orig)", mode, e, t, metrics(x, h["support"], Phi, y),
                        q_qniht(emu, ef, S * SQ_M), len(h["residual"]))

                    emu = mk(3000 + t)
                    _, h = niht(Phi, y, S, iters=300, emu=emu, patience=3)
                    add(n_meas, "QNIHT-G", mode, e, t, metrics(x, h["support"], Phi, y),
                        q_qniht(emu, ef, np.sqrt(S) * SQ_M), len(h["residual"]))

                    emu = mk(4000 + t)
                    _, h = htp(Phi, y, S, iters=300, emu=emu, patience=3)
                    add(n_meas, "QHTP-G", mode, e, t, metrics(x, h["support"], Phi, y),
                        q_qhtp(emu, h, ef), h["iterations"])

    with open(RESULTS / "compare.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def sel(n_meas, alg, mode, e):
        return [r for r in rows if r["n_meas"] == n_meas and r["algorithm"] == alg
                and r["mode"] == mode and r["eps_i"] == e]

    # ---- summary
    keys = sorted({(r["n_meas"], r["algorithm"], r["mode"], r["eps_i"]) for r in rows},
                  key=lambda k: (-k[0], k[2], k[3], (CLASSICAL + QUANTUM).index(k[1])))
    with open(RESULTS / "compare_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n_meas", "algorithm", "mode", "eps_i", "support_frac_mean", "snr_debiased_median",
                    "iters_median", "queries_median"])
        for k in keys:
            ss = sel(*k)
            q = np.median([r["queries"] for r in ss])
            w.writerow([k[0], k[1], k[2], k[3], f"{np.mean([r['support_frac'] for r in ss]):.3f}",
                        f"{np.median([r['snr_debiased'] for r in ss]):.1f}",
                        int(np.median([r["iters"] for r in ss])), "" if np.isnan(q) else f"{q:.3e}"])

    # ---- plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"QOMP": "C0", "QNIHT (orig)": "C1", "QNIHT-G": "C2", "QHTP-G": "C3"}
    marks = {"QOMP": "o", "QNIHT (orig)": "s", "QNIHT-G": "^", "QHTP-G": "D"}
    for fname, field, ylabel, logy in (("compare.png", "support_frac", "mean fraction of true support", False),
                                       ("compare_cost.png", "queries", "median queries (illustrative)", True)):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=(not logy))
        for i, mode in enumerate(("absolute", "relative")):
            for j, n_meas in enumerate(settings):
                ax = axes[i][j]
                for alg in QUANTUM:
                    f = np.median if logy else np.mean
                    ys = [f([r[field] for r in sel(n_meas, alg, mode, e)]) for e in eps_grid]
                    (ax.loglog if logy else ax.semilogx)(eps_grid, ys, marker=marks[alg], color=colors[alg], label=alg)
                if not logy:
                    for alg, col in (("OMP", "C0"), ("NIHT", "C1"), ("HTP", "C3")):
                        v = np.mean([r[field] for r in rows if r["n_meas"] == n_meas and r["algorithm"] == alg])
                        ax.axhline(v, color=col, ls=":", lw=1)
                ax.set_title(f"{n_meas} meas., {mode}", fontsize=10)
                ax.grid(alpha=0.3)
                if i == 1:
                    ax.set_xlabel(r"$\epsilon_i$")
                if j == 0:
                    ax.set_ylabel(ylabel)
        axes[0][0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(RESULTS / fname, dpi=150)
    print("done ->", RESULTS)


if __name__ == "__main__":
    main()
