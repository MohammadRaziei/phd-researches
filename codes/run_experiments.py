"""Sweep the inner-product error eps_i for QNIHT under two error models.

Usage (from the project root):
    python codes/run_experiments.py            # full run (20 trials per point)
    python codes/run_experiments.py --quick    # fast smoke run

Outputs (in results/):
    eps_sweep.csv   one row per (mode, eps_i, trial)
    eps_sweep.png   median output SNR vs eps_i, both modes, plus classical NIHT
    cost_model.csv  illustrative classical-vs-quantum operation counts
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from algorithms import niht, snr_db
from problems import make_problem
from qsim import ErrorModel, QuantumEmulator, cost_model

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--n_meas", type=int, default=200)
    ap.add_argument("--n_atoms", type=int, default=700)
    ap.add_argument("--s", type=int, default=40)
    args = ap.parse_args()
    if args.quick:
        args.trials = 3
    RESULTS.mkdir(exist_ok=True)

    eps_grid = [1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1]
    rows = []

    # classical baseline
    base = []
    for t in range(args.trials):
        Phi, y, x = make_problem(args.n_meas, args.n_atoms, args.s, seed=t)
        xh, h = niht(Phi, y, args.s, iters=args.iters)
        base.append(snr_db(x, xh))
        rows.append(dict(mode="classical", eps_i=0.0, trial=t, snr_db=base[-1],
                         iters=len(h["residual"]), sweeps=len(h["residual"]), norms=0, inv_eps_sum=0.0))

    for mode in ("relative", "absolute"):
        for e in eps_grid:
            for t in range(args.trials):
                Phi, y, x = make_problem(args.n_meas, args.n_atoms, args.s, seed=t)
                emu = QuantumEmulator(ErrorModel(eps_i=e, eps_f=e / 10, mode=mode, seed=1000 + t),
                                      y_norm=float(np.linalg.norm(y)))
                xh, h = niht(Phi, y, args.s, iters=args.iters, emu=emu)
                rows.append(dict(mode=mode, eps_i=e, trial=t, snr_db=snr_db(x, xh),
                                 iters=len(h["residual"]), sweeps=emu.n_sweeps, norms=emu.n_norm,
                                 inv_eps_sum=float(sum(1.0 / e_ for e_ in emu.sweep_eps))))

    with open(RESULTS / "eps_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for mode, style in (("relative", "o-"), ("absolute", "s--")):
        med = [np.median([r["snr_db"] for r in rows if r["mode"] == mode and r["eps_i"] == e])
               for e in eps_grid]
        ax.semilogx(eps_grid, med, style, label=f"QNIHT emulated, {mode} error")
    ax.axhline(np.median(base), color="k", ls=":", label="classical NIHT")
    ax.set_xlabel(r"inner-product error $\epsilon_i$")
    ax.set_ylabel("median output SNR (dB)")
    ax.set_title(f"n={args.n_meas}, m={args.n_atoms}, s={args.s}, {args.trials} trials")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "eps_sweep.png", dpi=150)

    # ---- cost model (illustrative scaling only)
    eps = 1e-2
    sel = [r for r in rows if r["mode"] == "relative" and r["eps_i"] == eps]
    sweeps = int(np.median([r["sweeps"] for r in sel]))
    norms = int(np.median([r["norms"] for r in sel]))
    inv_eps_sum = float(np.median([r["inv_eps_sum"] for r in sel]))
    with open(RESULTS / "cost_model.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n_meas", "n_atoms", "s", "eps_i", "sweeps", "norm_estimates", "sum_inv_eps_eff", "classical_flops",
                    "quantum_queries", "ratio_classical_over_quantum"])
        for n_meas, n_atoms, s in [(200, 700, 40), (2_000, 100_000, 100), (20_000, 10_000_000, 1_000),
                                   (200_000, 1_000_000_000, 10_000)]:
            c = cost_model(inv_eps_sum, sweeps, norms, n_meas, n_atoms, s, eps / 10)
            w.writerow([n_meas, n_atoms, s, eps, sweeps, norms, f"{inv_eps_sum:.3e}", f"{c['classical_flops']:.3e}",
                        f"{c['quantum_queries']:.3e}",
                        f"{c['classical_flops'] / c['quantum_queries']:.2f}"])
    print("done ->", RESULTS)


if __name__ == "__main__":
    main()
