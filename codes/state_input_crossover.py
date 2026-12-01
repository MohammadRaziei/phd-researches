"""State-input regime: the signal y is available only as copies of a quantum state |y>.

Usage (from the project root):
    python codes/state_input_crossover.py            # 10 trials per point
    python codes/state_input_crossover.py --quick

Two ways to get the support of x from copies of |y> (y = Phi x, x s-sparse, n = 6 s measurements,
m = 700 atoms, white Gaussian dictionary):

  classical : learn y by pure-state tomography to relative l2 error delta, which needs about n / delta^2
              copies (constant 1, collective measurements: an OPTIMISTIC bound for the classical
              side), then run classical OMP or IMAT on the reconstructed y. The tomography error acts
              as measurement noise at input SNR = -20 log10(delta).
  quantum   : QOMP / QHTP-G / QIMAT with coherent access to |y>. Cost = the illustrative query model of
              the other scripts (queries ~ uses of the state-preparation unitary, constants and polylog
              dropped, eps_f = 0.1). Includes the support quality actually reached under oracle noise.

For a target support quality tau the script reports the cheapest cost on each side (classical copies
and classical flops; quantum queries) and the break-even exchange rate flops / queries: the quantum
algorithm wins in total operations only if one query costs less than that many classical flops.
Log-log slopes against s are shown in the plot. With only four values of s (10, 20, 40, 80) and m fixed, extrapolation is weak.
Stronger classical strategies (compressed tomography, dequantized algorithms with sample access)
are not modelled.

Outputs (results/): state_input.csv (all rows), state_input_summary.csv, state_input.png
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from algorithms import htp, imat, omp
from compare_cost_ideas import q_qhtp, q_qomp
from compare_imat import q_qimat
from problems import make_problem
from qsim import ErrorModel, QuantumEmulator

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
M_ATOMS = 700
EF = 0.1
LAM, BETA = 0.5, 0.1
S_VALUES = (10, 20, 40, 80)
DELTAS = [0.3, 0.1, 0.05, 0.03, 0.01, 0.003, 0.001]
EPS_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
TAUS = (0.9, 0.95)


def support_frac(x, support):
    return len(set(np.flatnonzero(x)) & set(int(j) for j in support)) / len(np.flatnonzero(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--trials", type=int, default=10)
    args = ap.parse_args()
    if args.quick:
        args.trials = 3
    RESULTS.mkdir(exist_ok=True)
    rows = []

    for s in S_VALUES:
        n = 6 * s
        for t in range(args.trials):
            # classical: tomography to error delta, then classical recovery
            for d in DELTAS:
                snr = -20 * np.log10(d)
                Phi, y, x = make_problem(n, M_ATOMS, s, seed=t, input_snr_db=snr)
                for name, run in (("OMP", lambda: omp(Phi, y, s)),
                                  ("IMAT", lambda: imat(Phi, y, s, lam=LAM, beta=BETA, patience=5))):
                    _, h = run()
                    rows.append(dict(s=s, n=n, side="classical", alg=name, mode="-", eps=0.0, delta=d, trial=t,
                                     support=support_frac(x, h["support"]), cost=n / d ** 2))
            # quantum: exact |y>, oracle noise eps
            Phi, y, x = make_problem(n, M_ATOMS, s, seed=t)
            ynorm = float(np.linalg.norm(y))
            for mode in ("absolute", "relative"):
                for e in EPS_GRID:
                    mk = lambda seed: QuantumEmulator(ErrorModel(eps_i=e, eps_f=EF, mode=mode, seed=seed), y_norm=ynorm)
                    emu = mk(1000 + t)
                    _, h = omp(Phi, y, s, emu=emu)
                    rows.append(dict(s=s, n=n, side="quantum", alg="QOMP", mode=mode, eps=e, delta=0.0, trial=t,
                                     support=support_frac(x, h["support"]), cost=q_qomp(emu, h, EF)))
                    emu = mk(4000 + t)
                    _, h = htp(Phi, y, s, iters=300, emu=emu, patience=3)
                    rows.append(dict(s=s, n=n, side="quantum", alg="QHTP-G", mode=mode, eps=e, delta=0.0, trial=t,
                                     support=support_frac(x, h["support"]), cost=q_qhtp(emu, h, EF)))
                    emu = mk(5000 + t)
                    _, h = imat(Phi, y, s, lam=LAM, beta=BETA, emu=emu, patience=5)
                    rows.append(dict(s=s, n=n, side="quantum", alg="QIMAT", mode=mode, eps=e, delta=0.0, trial=t,
                                     support=support_frac(x, h["support"]), cost=q_qimat(emu, h)))

    with open(RESULTS / "state_input.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # aggregate per configuration
    groups = {}
    for r in rows:
        groups.setdefault((r["s"], r["side"], r["alg"], r["mode"], r["eps"], r["delta"]), []).append(r)
    agg = [dict(s=k[0], side=k[1], alg=k[2], mode=k[3], eps=k[4], delta=k[5],
                support=float(np.mean([r["support"] for r in v])), cost=float(np.median([r["cost"] for r in v])))
           for k, v in groups.items()]

    summary = []
    for tau in TAUS:
        for s in S_VALUES:
            row = dict(tau=tau, s=s)
            for side in ("classical", "quantum"):
                ok = [a for a in agg if a["s"] == s and a["side"] == side and a["support"] >= tau]
                if ok:
                    b = min(ok, key=lambda a: a["cost"])
                    row[side + "_cost"] = b["cost"]
                    row[side + "_best"] = (f"{b['alg']} delta={b['delta']:g}" if side == "classical"
                                           else f"{b['alg']} {b['mode'][:3]} eps={b['eps']:g}")
                else:
                    row[side + "_cost"] = float("nan")
                    row[side + "_best"] = "target not reached"
            summary.append(row)
    with open(RESULTS / "state_input_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tau", "s", "n", "classical_copies", "classical_best", "classical_flops", "quantum_queries",
                    "quantum_best", "copies_over_queries", "breakeven_flops_per_query"])
        for r in summary:
            c, q = r["classical_cost"], r["quantum_cost"]
            n = 6 * r["s"]
            alg = r["classical_best"].split()[0]
            flops = n * M_ATOMS * r["s"] if alg == "OMP" else 110 * n * M_ATOMS      # OMP: s sweeps; IMAT: ~110
            ok = np.isfinite(c) and np.isfinite(q)
            w.writerow([r["tau"], r["s"], n, f"{c:.3e}", r["classical_best"], f"{flops:.3e}", f"{q:.3e}",
                        r["quantum_best"], f"{c / q:.3g}" if ok else "", f"{flops / q:.3g}" if ok else ""])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(TAUS), figsize=(10, 4), sharey=True)
    for ax, tau in zip(axes, TAUS):
        sel = [r for r in summary if r["tau"] == tau]
        ss = np.array([r["s"] for r in sel], float)
        for key, lab, col, mk in (("classical_cost", "classical: tomography + OMP/IMAT (copies)", "k", "s"),
                                  ("quantum_cost", "quantum: best of QOMP/QHTP-G/QIMAT (queries)", "C0", "o")):
            c = np.array([r[key] for r in sel], float)
            good = np.isfinite(c)
            ax.loglog(ss[good], c[good], marker=mk, color=col, label=lab)
            if good.sum() >= 2:
                sl = np.polyfit(np.log(ss[good]), np.log(c[good]), 1)[0]
                ax.annotate(f"slope {sl:.2f}", (ss[good][-1], c[good][-1]), textcoords="offset points",
                            xytext=(-30, 6 if key == "quantum_cost" else -14), fontsize=8, color=col)
        ax.set_title(f"cheapest cost to reach support >= {tau}")
        ax.set_xlabel("sparsity s (n = 6 s, m = 700)")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("cost (illustrative units)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / "state_input.png", dpi=150)
    print("done ->", RESULTS)


if __name__ == "__main__":
    main()
