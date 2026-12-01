"""Compare two scaling predictions of the perturbation bound with the emulation.

The bound (reports/draft.tex) predicts, for NIHT-type iterations with an inexact sweep:
  (a) fixed precision eps: error floor of order sqrt(s) * eps * ||y||  -> relative floor grows with s
  (b) adaptive precision: linear convergence if eps < (1 - 2 d_3s) / (2 sqrt(2 s (1 + d_2s)))
      -> tolerated eps shrinks like 1/sqrt(s).
The bound's constants do not apply here (6s measurements is far from d_3s < 1/2), so only the
direction and rough exponent of the scaling are compared. Coarse: four values of s.

Usage:  python codes/check_scaling.py        -> results/scaling.csv
"""
import csv
import warnings
from pathlib import Path

import numpy as np

from algorithms import niht, snr_db
from problems import make_problem
from qsim import ErrorModel, QuantumEmulator

RESULTS = Path(__file__).resolve().parent.parent / "results"
S_VALUES = (10, 20, 40, 80)
RATIO, M_ATOMS = 6, 700          # measurements = 6 s


def median_snr(s, eps, mode, trials, iters=300):
    out = []
    for t in range(trials):
        Phi, y, x = make_problem(RATIO * s, M_ATOMS, s, seed=t)
        emu = QuantumEmulator(ErrorModel(eps_i=eps, eps_f=eps / 10, mode=mode, seed=500 + t),
                              y_norm=float(np.linalg.norm(y)))
        try:
            with np.errstate(all="ignore"):
                xh, _ = niht(Phi, y, s, iters=iters, emu=emu)
            v = snr_db(x, xh)
            out.append(v if np.isfinite(v) else -100.0)
        except (OverflowError, FloatingPointError):
            out.append(-100.0)       # diverged
    return float(np.median(out))


def main():
    warnings.filterwarnings("ignore")
    grid = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
    rows = []
    for s in S_VALUES:
        floor = 10 ** (-median_snr(s, 1e-3, "absolute", 12) / 20)
        ok = [e for e in grid if median_snr(s, e, "relative", 8) > 40]
        rows.append(dict(s=s, rel_error_floor_abs_eps1em3=floor, eps_star_relative=max(ok) if ok else 0.0))
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "scaling.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    ss = np.array([r["s"] for r in rows], float)
    sl_floor = np.polyfit(np.log(ss), np.log([r["rel_error_floor_abs_eps1em3"] for r in rows]), 1)[0]
    sl_thr = np.polyfit(np.log(ss), np.log([r["eps_star_relative"] for r in rows]), 1)[0]
    for r in rows:
        print(r)
    print(f"slope of floor vs s: {sl_floor:.2f} (bound: at most 0.5); "
          f"slope of eps* vs s: {sl_thr:.2f} (sufficient condition: -0.5)")


if __name__ == "__main__":
    main()
