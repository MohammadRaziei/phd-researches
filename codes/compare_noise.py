"""Noisy measurements: y = Phi x + e with white Gaussian e at a given input SNR.

Usage (from the project root):
    python codes/compare_noise.py            # 20 trials per point
    python codes/compare_noise.py --quick

Compares classical OMP / NIHT / HTP, emulated QOMP, QHTP-G and QHTP-G with support growth
(s/4 -> s/2 -> s), all with fixed eps_f = 0.1, at three oracle operating points:
    absolute eps_i = 1e-3, absolute eps_i = 1e-2, relative eps_i = 0.1.
Also reports an "oracle LS" reference: exact least squares on the TRUE support, which is the
noise-limited best possible estimate for a given problem.

Metrics: support fraction found, SNR of the debiased estimate (exact least squares on the
recovered support), and illustrative queries (same model as compare_cost_ideas.py).
QOMP runs exactly s iterations (no residual tolerance can be met with noise); QHTP-G
stops on three unchanged supports.

Outputs (results/): noise.csv, noise_summary.csv, noise.png
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from algorithms import debias, htp, niht, omp, snr_db
from compare_cost_ideas import q_qhtp, q_qomp
from problems import make_problem
from qsim import ErrorModel, QuantumEmulator

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
N_ATOMS, S = 700, 40
EF = 0.1


def metrics(x_true, support, Phi, y):
    ts = set(np.flatnonzero(x_true))
    return (len(ts & set(int(j) for j in support)) / len(ts),
            snr_db(x_true, debias(Phi, y, support)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--trials", type=int, default=20)
    args = ap.parse_args()
    if args.quick:
        args.trials = 3
    RESULTS.mkdir(exist_ok=True)

    snrs = [10, 20, 30, 40]
    settings = [200, 150]
    points = [("absolute", 1e-3), ("absolute", 1e-2), ("relative", 0.1)]
    rows = []

    def add(n_meas, snr_in, alg, mode, eps, t, m, q, iters):
        rows.append(dict(n_meas=n_meas, input_snr_db=snr_in, algorithm=alg, mode=mode, eps_i=eps, trial=t,
                         support_frac=m[0], snr_debiased=m[1], queries=q, iters=iters))

    for n_meas in settings:
        for snr_in in snrs:
            for t in range(args.trials):
                Phi, y, x = make_problem(n_meas, N_ATOMS, S, seed=t, input_snr_db=snr_in)
                ynorm = float(np.linalg.norm(y))
                true_supp = np.flatnonzero(x)
                add(n_meas, snr_in, "oracle LS", "-", 0.0, t, metrics(x, true_supp, Phi, y), float("nan"), 0)
                _, h = omp(Phi, y, S)
                add(n_meas, snr_in, "OMP", "-", 0.0, t, metrics(x, h["support"], Phi, y), float("nan"), h["iterations"])
                _, h = niht(Phi, y, S, iters=300, patience=3)
                add(n_meas, snr_in, "NIHT", "-", 0.0, t, metrics(x, h["support"], Phi, y), float("nan"), len(h["residual"]))
                _, h = htp(Phi, y, S, iters=300, patience=3)
                add(n_meas, snr_in, "HTP", "-", 0.0, t, metrics(x, h["support"], Phi, y), float("nan"), h["iterations"])
                for mode, e in points:
                    def mk(seed):
                        return QuantumEmulator(ErrorModel(eps_i=e, eps_f=EF, mode=mode, seed=seed), y_norm=ynorm)
                    emu = mk(1000 + t)
                    _, h = omp(Phi, y, S, emu=emu)
                    add(n_meas, snr_in, "QOMP", mode, e, t, metrics(x, h["support"], Phi, y),
                        q_qomp(emu, h, EF), h["iterations"])
                    for name, sched in (("QHTP-G", None), ("QHTP-G grow s/4", [S // 4, S // 2, S])):
                        emu = mk(4000 + t)
                        _, h = htp(Phi, y, S, iters=300, emu=emu, patience=3, s_schedule=sched)
                        add(n_meas, snr_in, name, mode, e, t, metrics(x, h["support"], Phi, y),
                            q_qhtp(emu, h, EF), h["iterations"])

    with open(RESULTS / "noise.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def sel(n_meas, snr_in, alg, mode, e):
        return [r for r in rows if r["n_meas"] == n_meas and r["input_snr_db"] == snr_in
                and r["algorithm"] == alg and r["mode"] == mode and r["eps_i"] == e]

    algs_q = ["QOMP", "QHTP-G", "QHTP-G grow s/4"]
    algs_c = ["oracle LS", "OMP", "NIHT", "HTP"]
    with open(RESULTS / "noise_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n_meas", "input_snr_db", "mode", "eps_i", "algorithm", "support_frac_mean",
                    "snr_debiased_median", "iters_median", "queries_median"])
        for n_meas in settings:
            for snr_in in snrs:
                for a in algs_c:
                    ss = sel(n_meas, snr_in, a, "-", 0.0)
                    w.writerow([n_meas, snr_in, "-", 0.0, a, f"{np.mean([r['support_frac'] for r in ss]):.3f}",
                                f"{np.median([r['snr_debiased'] for r in ss]):.1f}",
                                int(np.median([r['iters'] for r in ss])), ""])
                for mode, e in points:
                    for a in algs_q:
                        ss = sel(n_meas, snr_in, a, mode, e)
                        w.writerow([n_meas, snr_in, mode, e, a, f"{np.mean([r['support_frac'] for r in ss]):.3f}",
                                    f"{np.median([r['snr_debiased'] for r in ss]):.1f}",
                                    int(np.median([r['iters'] for r in ss])),
                                    f"{np.median([r['queries'] for r in ss]):.3e}"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for j, n_meas in enumerate(settings):
        for i, (field, ylabel) in enumerate((("support_frac", "mean fraction of true support"),
                                             ("snr_debiased", "median output SNR (dB)"))):
            ax = axes[i][j]
            f = np.mean if field == "support_frac" else np.median
            for a, c, ls in (("OMP", "k", ":"), ("HTP", "gray", ":"), ("oracle LS", "k", "-")):
                if i == 0 and a == "oracle LS":
                    continue
                ax.plot(snrs, [f([r[field] for r in sel(n_meas, s_, a, "-", 0.0)]) for s_ in snrs],
                        color=c, ls=ls, label=f"{a} (classical)" if a != "oracle LS" else "oracle LS (true support)")
            for (mode, e), mk_ in zip(points, ("o", "s", "^")):
                for a, c in (("QOMP", "C0"), ("QHTP-G", "C3")):
                    ax.plot(snrs, [f([r[field] for r in sel(n_meas, s_, a, mode, e)]) for s_ in snrs],
                            marker=mk_, color=c, ls="--", ms=4, label=f"{a} {mode[:3]} {e:g}")
            ax.set_title(f"{n_meas} measurements", fontsize=10)
            ax.set_xlabel("input SNR (dB)")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(RESULTS / "noise.png", dpi=150)
    print("done ->", RESULTS)


if __name__ == "__main__":
    main()
