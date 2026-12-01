"""How does the state-input break-even change with the number of atoms m?

Usage (from the project root):
    python codes/m_scaling.py            # 6 trials per point
    python codes/m_scaling.py --quick

Same comparison as state_input_crossover.py, with s = 20 fixed and m varied from 350 to 44800.
The number of measurements grows as n = round(2 s ln(m / s)) so that classical OMP and IMAT keep
recovering the support (checked in the script: classical support is reported).

  classical : tomography of y to relative error delta (n / delta^2 copies, constant 1) + classical
              OMP/IMAT on the noisy reconstruction (OMP flops n m s).
  quantum   : QOMP, QHTP-G, QIMAT with coherent access to |y>, query model with the actual m:
      QOMP    sum_k (sqrt(m)/eps_eff + 1/eps_f)(1 + sqrt|L_k|)/gamma_k
      QHTP-G  sum_k (sqrt(s_k m)/eps_eff + 3/eps_f)(1 + sqrt|S_k|)/gamma_k
      QIMAT   sum_k sqrt(m max(1, marked_k))/eps_eff + norms/eps_f
    (constants and polylog dropped; eps_f = 0.1).

Outputs (results/): m_scaling.csv (all rows), m_scaling_summary.csv, m_scaling.png
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from algorithms import htp, imat, omp
from problems import make_problem
from qsim import ErrorModel, QuantumEmulator

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
S = 20
EF = 0.1
LAM, BETA = 0.5, 0.1
M_VALUES = [350, 700, 1400, 2800, 5600, 11200, 22400, 44800]
DELTAS = [0.3, 0.1, 0.05, 0.03, 0.01, 0.003, 0.001]
EPS_GRID = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
TAU = 0.9


def n_for(m):
    return int(round(2 * S * np.log(m / S)))


def support_frac(x, support):
    return len(set(np.flatnonzero(x)) & set(int(j) for j in support)) / len(np.flatnonzero(x))


def q_qomp(emu, h, m):
    return sum((np.sqrt(m) / e + 1.0 / EF) * (1.0 + np.sqrt(k)) / g
               for k, (e, g) in enumerate(zip(emu.sweep_eps, h["gamma"])))


def q_qhtp(emu, h, m):
    return sum((np.sqrt(su * m) / e + 3.0 / EF) * (1.0 + np.sqrt(sz)) / g
               for e, g, sz, su in zip(emu.sweep_eps, h["gamma"], h["size"], h["s_used"]))


def q_qimat(emu, h, m):
    return sum(np.sqrt(m * max(1, mk)) / e for e, mk in zip(emu.sweep_eps, h["marked"])) + emu.n_norm / EF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--trials", type=int, default=6)
    ap.add_argument("--m-values", type=int, nargs="*", default=None, help="subset of m to run (resumable)")
    ap.add_argument("--resume", action="store_true", help="keep rows already in results/m_scaling.csv")
    ap.add_argument("--summarize-only", action="store_true", help="only rebuild the summary and plot")
    args = ap.parse_args()
    if args.quick:
        args.trials = 2
    RESULTS.mkdir(exist_ok=True)
    rows = []
    csv_path = RESULTS / "m_scaling.csv"
    if (args.resume or args.summarize_only) and csv_path.exists():
        with open(csv_path) as f:
            for r in csv.DictReader(f):
                rows.append(dict(m=int(r["m"]), n=int(r["n"]), side=r["side"], alg=r["alg"], mode=r["mode"],
                                 eps=float(r["eps"]), delta=float(r["delta"]), trial=int(r["trial"]),
                                 support=float(r["support"]), cost=float(r["cost"])))
    done_m = {r["m"] for r in rows}
    todo = [] if args.summarize_only else [m for m in (args.m_values or M_VALUES) if m not in done_m]
    for m in todo:
        n = n_for(m)
        for t in range(args.trials):
            Phi0, y0, x0 = make_problem(n, m, S, seed=t)
            _, h = omp(Phi0, y0, S)
            rows.append(dict(m=m, n=n, side="classical-noiseless", alg="OMP", mode="-", eps=0.0, delta=0.0, trial=t,
                             support=support_frac(x0, h["support"]), cost=0.0))
            for d in DELTAS:
                Phi, y, x = make_problem(n, m, S, seed=t, input_snr_db=-20 * np.log10(d))
                for name, run in (("OMP", lambda: omp(Phi, y, S)),
                                  ("IMAT", lambda: imat(Phi, y, S, lam=LAM, beta=BETA, patience=5))):
                    _, h = run()
                    rows.append(dict(m=m, n=n, side="classical", alg=name, mode="-", eps=0.0, delta=d, trial=t,
                                     support=support_frac(x, h["support"]), cost=n / d ** 2))
            ynorm = float(np.linalg.norm(y0))
            for mode in ("absolute", "relative"):
                for e in EPS_GRID:
                    mk = lambda seed: QuantumEmulator(ErrorModel(eps_i=e, eps_f=EF, mode=mode, seed=seed), y_norm=ynorm)
                    emu = mk(1000 + t)
                    _, h = omp(Phi0, y0, S, emu=emu)
                    rows.append(dict(m=m, n=n, side="quantum", alg="QOMP", mode=mode, eps=e, delta=0.0, trial=t,
                                     support=support_frac(x0, h["support"]), cost=q_qomp(emu, h, m)))
                    emu = mk(4000 + t)
                    _, h = htp(Phi0, y0, S, iters=300, emu=emu, patience=3)
                    rows.append(dict(m=m, n=n, side="quantum", alg="QHTP-G", mode=mode, eps=e, delta=0.0, trial=t,
                                     support=support_frac(x0, h["support"]), cost=q_qhtp(emu, h, m)))
                    emu = mk(5000 + t)
                    _, h = imat(Phi0, y0, S, lam=LAM, beta=BETA, emu=emu, patience=5)
                    rows.append(dict(m=m, n=n, side="quantum", alg="QIMAT", mode=mode, eps=e, delta=0.0, trial=t,
                                     support=support_frac(x0, h["support"]), cost=q_qimat(emu, h, m)))
        print("m =", m, "done", flush=True)
        with open(csv_path, "w", newline="") as f:          # persist after every m
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    groups = {}
    for r in rows:
        groups.setdefault((r["m"], r["side"], r["alg"], r["mode"], r["eps"], r["delta"]), []).append(r)
    agg = [dict(m=k[0], side=k[1], alg=k[2], mode=k[3], eps=k[4], delta=k[5],
                support=float(np.mean([r["support"] for r in v])), cost=float(np.median([r["cost"] for r in v])))
           for k, v in groups.items()]

    summary = []
    for m in sorted({r["m"] for r in rows}):
        n = n_for(m)
        base = [a for a in agg if a["m"] == m and a["side"] == "classical-noiseless"][0]["support"]
        row = dict(m=m, n=n, classical_noiseless_support=base)
        for side in ("classical", "quantum"):
            ok = [a for a in agg if a["m"] == m and a["side"] == side and a["support"] >= TAU]
            if ok:
                b = min(ok, key=lambda a: a["cost"])
                row[side + "_cost"] = b["cost"]
                row[side + "_best"] = (f"{b['alg']} delta={b['delta']:g}" if side == "classical"
                                       else f"{b['alg']} {b['mode'][:3]} eps={b['eps']:g}")
            else:
                row[side + "_cost"], row[side + "_best"] = float("nan"), "target not reached"
        row["flops"] = n * m * S
        summary.append(row)
    with open(RESULTS / "m_scaling_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["m", "n", "classical_noiseless_support", "classical_copies", "classical_best", "classical_flops",
                    "quantum_queries", "quantum_best", "copies_over_queries", "breakeven_flops_per_query"])
        for r in summary:
            c, q = r["classical_cost"], r["quantum_cost"]
            ok = np.isfinite(c) and np.isfinite(q)
            w.writerow([r["m"], r["n"], f"{r['classical_noiseless_support']:.2f}", f"{c:.3e}", r["classical_best"],
                        f"{r['flops']:.3e}", f"{q:.3e}", r["quantum_best"],
                        f"{c / q:.3g}" if ok else "", f"{r['flops'] / q:.3g}" if ok else ""])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ms = np.array([r["m"] for r in summary], float)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    series = [("classical_cost", "classical copies (tomography)", "k", "s"),
              ("quantum_cost", "quantum queries (best)", "C0", "o")]
    for key, lab, col, mk in series:
        v = np.array([r[key] for r in summary], float)
        good = np.isfinite(v)
        axes[0].loglog(ms[good], v[good], marker=mk, color=col, label=lab)
    axes[0].loglog(ms, [r["flops"] for r in summary], marker="^", color="C3", label="classical flops (n m s)")
    axes[0].set_xlabel("number of atoms m")
    axes[0].set_ylabel("cost (illustrative units)")
    axes[0].set_title(f"s = {S}, target support >= {TAU}")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3, which="both")
    be = np.array([r["flops"] / r["quantum_cost"] for r in summary], float)
    good = np.isfinite(be)
    axes[1].loglog(ms[good], be[good], marker="o", color="C1")
    if good.sum() >= 2:
        sl = np.polyfit(np.log(ms[good]), np.log(be[good]), 1)[0]
        axes[1].set_title(f"break-even flops per query (slope {sl:.2f})")
    axes[1].set_xlabel("number of atoms m")
    axes[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(RESULTS / "m_scaling.png", dpi=150)
    print("done ->", RESULTS)


if __name__ == "__main__":
    main()
