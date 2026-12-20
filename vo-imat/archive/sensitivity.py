"""Global sensitivity analysis of the VO-IMAT controller constants (article: 'Open points').

    cd papers/imat-r/codes && PYTHONPATH=.:../../../vo-imat/codes python3 ../../../vo-imat/codes/sensitivity.py <step> [budget_s]

steps:  noise      seed-sampling noise floor of the nominal controller
        morris     Morris screening (resumable; stops after budget_s seconds, run again to continue)
        sobol      Sobol indices on the factors Morris keeps (resumable)
        report     print the tables

Factors (ranges are wide on purpose: they bracket the article's values, which are the 'nominal' point):
  delta .02-.5 (log) | rate .1-1 | shrink .2-.9 | grow 1-1.5 | gate_end .5-.95 | gate_start_frac 0-.95 | t0frac .5-1 | alpha .05-.8 (log)
alpha is included as a yardstick: it is the one parameter every IMAT variant needs, so a constant that matters
much less than alpha does not deserve the name 'critical'.
Outputs (over the 9 scenarios, fixed seeds => common random numbers):
  Y_succ  mean success rate         Y_pairs  mean pairs, failure = MAXIT        Y_hard  success rate on 'X2 dense K=80 p=0.3'
"""
import sys, os, json, time
import numpy as np
import harness as H

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

FACTORS = [("delta", 0.02, 0.5, "log"), ("rate", 0.1, 1.0, "lin"), ("shrink", 0.2, 0.9, "lin"), ("grow", 1.0, 1.5, "lin"),
           ("gate_end", 0.5, 0.95, "lin"), ("gate_start_frac", 0.0, 0.95, "lin"), ("t0frac", 0.5, 1.0, "lin"),
           ("alpha", 0.05, 0.8, "log")]
NOMINAL = dict(delta=0.1, rate=0.5, shrink=0.5, grow=1.2, gate_end=0.8, gate_start_frac=0.5, t0frac=0.9, alpha=0.2)
SA_SEEDS = list(range(130000, 130024))                        # fresh: disjoint from every seed set used in the repo
NAMES = [f[0] for f in FACTORS]
HARD = "X2 dense K=80 p=0.3"


def problem_def(names=NAMES):
    fs = [f for f in FACTORS if f[0] in names]
    return {"num_vars": len(fs), "names": [f[0] for f in fs],
            "bounds": [[np.log(f[1]), np.log(f[2])] if f[3] == "log" else [f[1], f[2]] for f in fs]}


def to_cfg(row, names):
    cfg = dict(NOMINAL)
    for v, n in zip(row, names):
        f = next(f for f in FACTORS if f[0] == n)
        cfg[n] = float(np.exp(v)) if f[3] == "log" else float(v)
    return cfg


def evaluate(cfg, seeds=SA_SEEDS, momentum="ramp", eta_rule="ramp"):
    cfg = dict(cfg); alpha = cfg.pop("alpha")
    succ, pairs = [], []
    for scn in H.ALL:
        r = [H.run(scn, sd, alpha, momentum=momentum, eta_rule=eta_rule, **cfg) for sd in seeds]
        succ.append(np.mean([x is not None for x in r])); pairs.append(np.mean([x if x is not None else H.MAXIT for x in r]))
    k = list(H.ALL).index(HARD)
    return [float(np.mean(succ)), float(np.mean(pairs)), float(succ[k])]


def resumable(X, names, path, budget):
    """evaluate rows of X (in the order given), checkpointing to path; returns Y (n x 3) with NaN for rows not yet done."""
    Y = np.full((len(X), 3), np.nan)
    if os.path.exists(path):
        old = np.load(path); Y[:len(old)] = old
    t0 = time.time(); i = int(np.sum(~np.isnan(Y[:, 0])))
    while i < len(X) and time.time() - t0 < budget:
        Y[i] = evaluate(to_cfg(X[i], names)); i += 1
        if i % 10 == 0: np.save(path, Y[:i])
    np.save(path, Y[:i])
    print(f"{i}/{len(X)} configurations done ({time.time() - t0:.0f}s)", flush=True)
    return Y, i == len(X)


def step_noise():
    blocks = [list(range(131000 + 100 * b, 131000 + 100 * b + 24)) for b in range(10)]
    Y = np.array([evaluate(NOMINAL, s) for s in blocks])
    np.save(f"{OUT}/noise_floor.npy", Y)
    print("nominal controller on 10 independent blocks of 24 seeds per scenario:")
    for j, n in enumerate(["Y_succ", "Y_pairs", "Y_hard"]):
        print(f"  {n:8s} mean {Y[:, j].mean():7.3f}   sd across seed blocks {Y[:, j].std(ddof=1):6.3f}")


def step_morris(budget):
    from SALib.sample import morris as ms
    pd = problem_def()
    X = ms.sample(pd, N=30, num_levels=4, seed=7)
    Y, done = resumable(X, NAMES, f"{OUT}/morris_Y.npy", budget)
    np.save(f"{OUT}/morris_X.npy", X)


def step_report_morris():
    from SALib.analyze import morris as ma
    X = np.load(f"{OUT}/morris_X.npy"); Y = np.load(f"{OUT}/morris_Y.npy"); X = X[:len(Y)]
    n_full = (len(Y) // (len(NAMES) + 1)) * (len(NAMES) + 1)
    if n_full < len(Y): print(f"(using the first {n_full} complete trajectories rows of {len(Y)})")
    X, Y = X[:n_full], Y[:n_full]
    pd = problem_def()
    nz = np.load(f"{OUT}/noise_floor.npy").std(axis=0, ddof=1) if os.path.exists(f"{OUT}/noise_floor.npy") else None
    for j, nm in enumerate(["Y_succ  (mean success rate)", "Y_pairs (mean pairs, fail=200)", "Y_hard  (success on X2)"]):
        res = ma.analyze(pd, X, Y[:, j], num_levels=4, seed=1)
        print(f"\n{nm}      [mu* = mean |change of Y| when the factor sweeps its whole range]" +
              (f"   seed-noise sd of Y = {nz[j]:.3f}" if nz is not None else ""))
        order = np.argsort(-res["mu_star"])
        for k in order:
            print(f"  {res['names'][k]:16s} mu* = {res['mu_star'][k]:8.3f} +- {res['mu_star_conf'][k]:6.3f}   sigma = {res['sigma'][k]:7.3f}")


if __name__ == "__main__":
    step = sys.argv[1]; budget = float(sys.argv[2]) if len(sys.argv) > 2 else 240
    if step == "noise": step_noise()
    elif step == "morris": step_morris(budget)
    elif step == "report": step_report_morris()
