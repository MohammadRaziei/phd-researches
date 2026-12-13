"""One-at-a-time sweeps and ablations of the VO-IMAT controller with alpha RE-TUNED per scenario (TUNE seeds), as in check_vs_repo.py.

    cd papers/imat-r/codes && PYTHONPATH=.:../../../vo-imat/codes python3 ../../../vo-imat/codes/oat.py <noise|sweep|ablate>

Reported on 24 fresh seeds per scenario (seeds 132000+): mean success over the 9 scenarios, mean pairs (failure = MAXIT), success on X2.
Morris (sensitivity.py) kept alpha fixed; here a constant only counts if it matters AFTER alpha has been tuned.
"""
import sys, json, os
import numpy as np
import harness as H
from sensitivity import NOMINAL, OUT

SEEDS = list(range(132000, 132024))
SWEEP = {"delta": [0.02, 0.05, 0.1, 0.2, 0.5], "rate": [0.1, 0.25, 0.5, 0.75, 1.0], "shrink": [0.2, 0.35, 0.5, 0.7, 0.9],
         "grow": [1.0, 1.1, 1.2, 1.35, 1.5], "gate_end": [0.5, 0.65, 0.8, 0.95], "gate_start_frac": [0.0, 0.25, 0.5, 0.75, 0.95],
         "t0frac": [0.5, 0.7, 0.9, 1.0]}
BASE = {k: v for k, v in NOMINAL.items() if k != "alpha"}


def tuned_eval(seeds=SEEDS, momentum="ramp", eta_rule="ramp", **over):
    cfg = {**BASE, **over}
    succ, pairs, alphas = [], [], []
    for scn in H.ALL:
        rn = lambda s, sd, al: H.run(s, sd, al, momentum=momentum, eta_rule=eta_rule, **cfg)
        al = H.tune_alpha(scn, rn); alphas.append(al)
        r = [rn(scn, sd, al) for sd in seeds]
        succ.append(np.mean([x is not None for x in r])); pairs.append(np.mean([x if x is not None else H.MAXIT for x in r]))
    k = list(H.ALL).index("X2 dense K=80 p=0.3")
    return dict(succ=float(np.mean(succ)), pairs=float(np.mean(pairs)), hard=float(succ[k]), alphas=alphas)


def step_noise():
    """seed noise under the tuned protocol: alpha tuned once, nominal controller on 10 independent seed blocks."""
    cfg = dict(BASE); al = {}
    for scn in H.ALL:
        al[scn] = H.tune_alpha(scn, lambda s, sd, a: H.run(s, sd, a, **cfg))
    rows = []
    for b in range(10):
        seeds = list(range(133000 + 100 * b, 133000 + 100 * b + 24)); su, pa = [], []
        for scn in H.ALL:
            r = [H.run(scn, sd, al[scn], **cfg) for sd in seeds]
            su.append(np.mean([x is not None for x in r])); pa.append(np.mean([x if x is not None else H.MAXIT for x in r]))
        rows.append([np.mean(su), np.mean(pa), su[list(H.ALL).index("X2 dense K=80 p=0.3")]])
    rows = np.array(rows)
    print("tuned-alpha protocol, nominal controller, 10 seed blocks:  sd(succ) %.3f   sd(pairs) %.2f   sd(X2) %.3f"
          % tuple(rows.std(axis=0, ddof=1)))
    json.dump(rows.tolist(), open(f"{OUT}/oat_noise.json", "w"))


def step_sweep():
    res = {}
    nom = tuned_eval(); res["nominal"] = nom
    print(f"{'nominal':22s}           succ {nom['succ']:.3f}  pairs {nom['pairs']:6.2f}  X2 {nom['hard']:.2f}", flush=True)
    for name, vals in SWEEP.items():
        for v in vals:
            r = tuned_eval(**{name: v}); res[f"{name}={v}"] = r
            mark = "  <- article" if abs(v - BASE[name]) < 1e-12 else ""
            print(f"{name:16s} = {v:<5}      succ {r['succ']:.3f}  pairs {r['pairs']:6.2f}  X2 {r['hard']:.2f}{mark}", flush=True)
    json.dump(res, open(f"{OUT}/oat_sweep.json", "w"))


def step_ablate():
    rows = [("article (ramp / ramp)", dict(momentum="ramp", eta_rule="ramp")),
            ("first order + eta ramp", dict(momentum="none", eta_rule="ramp")),
            ("theta ramp, eta = 1", dict(momentum="ramp", eta_rule="none")),
            ("first order, eta = 1", dict(momentum="none", eta_rule="none")),
            ("restart(gate), eta ramp", dict(momentum="restart", eta_rule="ramp")),
            ("restart(gate), eta = 1", dict(momentum="restart", eta_rule="none")),
            ("restart(gate), eta spectral", dict(momentum="restart", eta_rule="spectral")),
            ("restart(no gate), eta ramp", dict(momentum="restart_nogate", eta_rule="ramp")),
            ("restart(no gate), eta = 1", dict(momentum="restart_nogate", eta_rule="none")),
            ("restart(no gate), eta spec.", dict(momentum="restart_nogate", eta_rule="spectral")),
            ("first order, eta spectral", dict(momentum="none", eta_rule="spectral"))]
    res = {}
    for name, kw in rows:
        r = tuned_eval(**kw); res[name] = r
        print(f"{name:28s} succ {r['succ']:.3f}  pairs {r['pairs']:6.2f}  X2 {r['hard']:.2f}", flush=True)
    json.dump(res, open(f"{OUT}/oat_ablate.json", "w"))


if __name__ == "__main__":
    {"noise": step_noise, "sweep": step_sweep, "ablate": step_ablate}[sys.argv[1]]()
