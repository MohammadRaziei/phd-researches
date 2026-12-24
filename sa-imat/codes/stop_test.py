"""Stopping rule of SA-IMAT (solve(..., stop=True)) on 200 seeds not used to choose its form or thresholds. Run from codes/.

For every scenario, and again with Gaussian instead of uniform nonzero amplitudes:
  it       mean iteration at which the rule stops
  correct  among runs that reach the target within 200 iterations, the share whose SNR at the stop is at least target - 3 dB
"""
import numpy as np
from sa_imat import solve
from scenarios import SCENARIOS, make

SEEDS = range(950000, 950200)


def problem(scn, seed, gaussian):
    prob, target = make(scn, seed)
    if gaussian:  # same support and mask, new amplitudes; noise is kept
        noise = prob.y - prob.A(prob.c_true)
        S = np.flatnonzero(prob.c_true)
        prob.c_true = np.zeros(prob.N)
        prob.c_true[S] = np.random.default_rng(seed + 1).standard_normal(len(S))
        prob.y = prob.A(prob.c_true) + noise
    return prob, target


for gaussian in (False, True):
    print("Gaussian amplitudes" if gaussian else "uniform amplitudes (as in the article)")
    for scn in SCENARIOS:
        its, ok = [], []
        for seed in SEEDS:
            prob, target = problem(scn, seed, gaussian)
            full = solve("sa", prob, None, 200, target, min_it=0)
            r = solve("sa", problem(scn, seed, gaussian)[0], None, 200, stop=True)
            its.append(r["iters"])
            if full["hit"] is not None:
                ok.append(r["snr"][-1] >= target - 3)
        print(f"{scn:4s} it={np.mean(its):5.1f}  correct={100 * np.mean(ok) if ok else float('nan'):5.1f}%  reach={100 * len(ok) / len(its):5.1f}%", flush=True)
