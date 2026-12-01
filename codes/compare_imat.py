"""Emulated QIMAT versus QOMP and QHTP-G.

Usage (from the project root):
    python codes/compare_imat.py            # 20 trials per point
    python codes/compare_imat.py --quick

QIMAT (sparse-state form, see algorithms.imat): x_{k+1} = T_{thr_k}(x_k + lam * Phi^T (y - Phi x_k)),
thr_k = thr_0 * exp(-beta k), support capped at s. Hyper-parameters lam = 0.5, beta = 0.1 were chosen
on separate seeds (100-109) and are used for both measurement counts. The controller stores x_k
classically (it is sparse); the quantum part is the sweep plus a threshold-marking search.

Query model (constants and polylog dropped; eps_f = 0.1 fixed, as in compare_cost_ideas.py):
    QIMAT   sum over sweeps of sqrt(m * marked_k) / eps_eff,k   (Grover, unknown number of marked
            entries; marked_k = entries passing the threshold) + (norm estimates) / eps_f
    QOMP, QHTP-G: as in compare_cost_ideas.py
Not counted: estimating the values of the marked entries, the cost of preparing Phi x_k
(LCU), and QOMP's coefficient-estimation stage.

Variants of the stopping rule for QIMAT: "QIMAT" stops when the support has its full size s and has been
unchanged for 5 iterations; "QIMAT (no stop)" runs until the residual tolerance or 150 iterations.

Outputs (results/): imat.csv, imat_summary.csv, imat.png, imat_cost.png
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from algorithms import debias, htp, imat, niht, omp, snr_db
from compare_cost_ideas import q_qhtp, q_qomp
from problems import make_problem
from qsim import ErrorModel, QuantumEmulator

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
N_ATOMS, S = 700, 40
EF = 0.1
LAM, BETA = 0.5, 0.1

QUANTUM = ["QOMP", "QHTP-G", "QIMAT", "QIMAT (no stop)"]
CLASSICAL = ["OMP", "NIHT", "HTP", "IMAT"]


def metrics(x_true, support, Phi, y):
    ts = set(np.flatnonzero(x_true))
    return (len(ts & set(int(j) for j in support)) / len(ts),
            snr_db(x_true, debias(Phi, y, support)))


def q_qimat(emu, hist):
    return (sum(np.sqrt(N_ATOMS * max(1, mk)) / e for e, mk in zip(emu.sweep_eps, hist["marked"]))
            + emu.n_norm / EF)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--trials", type=int, default=20)
    args = ap.parse_args()
    if args.quick:
        args.trials = 3
    RESULTS.mkdir(exist_ok=True)

    n_meas_list = [200, 150]
    eps_grid = [1e-3, 1e-2, 3e-2, 1e-1]
    noise_points = [("absolute", 1e-3), ("relative", 0.1)]
    noise_snrs = [20, 40]
    rows = []

    def add(part, n_meas, snr_in, alg, mode, eps, t, m, q, iters):
        rows.append(dict(part=part, n_meas=n_meas, input_snr_db=snr_in, algorithm=alg, mode=mode, eps_i=eps,
                         trial=t, support_frac=m[0], snr_debiased=m[1], queries=q, iters=iters))

    def run_point(part, n_meas, snr_in, t, Phi, y, x, mode, e):
        ynorm = float(np.linalg.norm(y))
        mk = lambda seed: QuantumEmulator(ErrorModel(eps_i=e, eps_f=EF, mode=mode, seed=seed), y_norm=ynorm)
        emu = mk(1000 + t)
        _, h = omp(Phi, y, S, emu=emu)
        add(part, n_meas, snr_in, "QOMP", mode, e, t, metrics(x, h["support"], Phi, y), q_qomp(emu, h, EF), h["iterations"])
        emu = mk(4000 + t)
        _, h = htp(Phi, y, S, iters=300, emu=emu, patience=3)
        add(part, n_meas, snr_in, "QHTP-G", mode, e, t, metrics(x, h["support"], Phi, y), q_qhtp(emu, h, EF), h["iterations"])
        emu = mk(5000 + t)
        _, h = imat(Phi, y, S, lam=LAM, beta=BETA, emu=emu, patience=5)
        add(part, n_meas, snr_in, "QIMAT", mode, e, t, metrics(x, h["support"], Phi, y), q_qimat(emu, h), h["iterations"])
        emu = mk(6000 + t)
        _, h = imat(Phi, y, S, lam=LAM, beta=BETA, emu=emu)
        add(part, n_meas, snr_in, "QIMAT (no stop)", mode, e, t, metrics(x, h["support"], Phi, y), q_qimat(emu, h), h["iterations"])

    def run_classical(part, n_meas, snr_in, t, Phi, y, x):
        _, h = omp(Phi, y, S)
        add(part, n_meas, snr_in, "OMP", "-", 0.0, t, metrics(x, h["support"], Phi, y), float("nan"), h["iterations"])
        _, h = niht(Phi, y, S, iters=300, patience=3 if snr_in else None)
        add(part, n_meas, snr_in, "NIHT", "-", 0.0, t, metrics(x, h["support"], Phi, y), float("nan"), len(h["residual"]))
        _, h = htp(Phi, y, S, iters=300, patience=3 if snr_in else None)
        add(part, n_meas, snr_in, "HTP", "-", 0.0, t, metrics(x, h["support"], Phi, y), float("nan"), h["iterations"])
        _, h = imat(Phi, y, S, lam=LAM, beta=BETA)
        add(part, n_meas, snr_in, "IMAT", "-", 0.0, t, metrics(x, h["support"], Phi, y), float("nan"), h["iterations"])

    for n_meas in n_meas_list:
        for t in range(args.trials):
            Phi, y, x = make_problem(n_meas, N_ATOMS, S, seed=t)
            run_classical("noiseless", n_meas, 0, t, Phi, y, x)
            for mode in ("absolute", "relative"):
                for e in eps_grid:
                    run_point("noiseless", n_meas, 0, t, Phi, y, x, mode, e)
        for snr_in in noise_snrs:
            for t in range(args.trials):
                Phi, y, x = make_problem(n_meas, N_ATOMS, S, seed=t, input_snr_db=snr_in)
                run_classical("noisy", n_meas, snr_in, t, Phi, y, x)
                for mode, e in noise_points:
                    run_point("noisy", n_meas, snr_in, t, Phi, y, x, mode, e)

    with open(RESULTS / "imat.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def sel(part, n_meas, snr_in, alg, mode, e):
        return [r for r in rows if r["part"] == part and r["n_meas"] == n_meas and r["input_snr_db"] == snr_in
                and r["algorithm"] == alg and r["mode"] == mode and r["eps_i"] == e]

    keys = sorted({(r["part"], r["n_meas"], r["input_snr_db"], r["algorithm"], r["mode"], r["eps_i"]) for r in rows},
                  key=lambda k: (k[0] != "noiseless", -k[1], k[2], k[4], k[5], (CLASSICAL + QUANTUM).index(k[3])))
    with open(RESULTS / "imat_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["part", "n_meas", "input_snr_db", "mode", "eps_i", "algorithm", "support_frac_mean",
                    "snr_debiased_median", "iters_median", "queries_median"])
        for k in keys:
            ss = sel(k[0], k[1], k[2], k[3], k[4], k[5])
            q = np.median([r["queries"] for r in ss])
            w.writerow([k[0], k[1], k[2], k[4], k[5], k[3], f"{np.mean([r['support_frac'] for r in ss]):.3f}",
                        f"{np.median([r['snr_debiased'] for r in ss]):.1f}",
                        int(np.median([r["iters"] for r in ss])), "" if np.isnan(q) else f"{q:.3e}"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"QOMP": "C0", "QHTP-G": "C3", "QIMAT": "C2", "QIMAT (no stop)": "C4"}
    marks = {"QOMP": "o", "QHTP-G": "D", "QIMAT": "^", "QIMAT (no stop)": "v"}
    for fname, field, ylabel, logy in (("imat.png", "support_frac", "mean fraction of true support", False),
                                       ("imat_cost.png", "queries", "median queries (illustrative)", True)):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=(not logy))
        for i, mode in enumerate(("absolute", "relative")):
            for j, n_meas in enumerate(n_meas_list):
                ax = axes[i][j]
                for alg in QUANTUM:
                    f = np.median if logy else np.mean
                    ys = [f([r[field] for r in sel("noiseless", n_meas, 0, alg, mode, e)]) for e in eps_grid]
                    (ax.loglog if logy else ax.semilogx)(eps_grid, ys, marker=marks[alg], color=colors[alg], label=alg)
                if not logy:
                    for alg, col in (("OMP", "C0"), ("IMAT", "C2"), ("HTP", "C3")):
                        v = np.mean([r[field] for r in sel("noiseless", n_meas, 0, alg, "-", 0.0)])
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
