"""Adaptive order: switch between first-order (IMAT-R) and second-order Richardson during the run.
python exp_order.py select | cost <rule> | image <rule>.  The switching rule is selected on TUNE seeds only."""
import sys, json, shutil, numpy as np
import exp_accel as E
from scenarios import SCEN, TUNE
from core import make_problem
from imat_r import richardson_step

ALL = {**SCEN, **E.EXTRA}
_base = E.solve
STATS = []
# rule -> (restart on <g, c - prev> < 0, max relative support change allowed for order 2 or None, good iterations needed before order 2)
RULES = {"auto:restart": (True, None, 0), "auto:stable.2": (True, 0.2, 0), "auto:stable.5": (True, 0.5, 0),
         "auto:hold3": (True, None, 3), "auto:res-only": (False, None, 3)}


def solve(pr, rule, alpha, safe=False, maxit=300, target=None):
    if rule not in RULES: return _base(pr, rule, alpha, safe, maxit, target)
    restart, stable, hold = RULES[rule]
    c = np.zeros(pr.N); prev = c; T0 = None; scale = 1.0; rold = np.inf; good = 0; hist = []; p = pr.p; n2 = 0; k = 0
    for k in range(1, maxit + 1):
        g, r = pr.grad(c); S = c != 0; s = S.sum() / pr.N; rn = np.linalg.norm(r); m = c - prev
        bad = rn > rold
        scale = 0.5 * scale if bad else min(1.0, 1.2 * scale)
        rold = rn
        if restart and g @ m < 0: bad = True
        good = 0 if bad else good + 1
        second = not bad and k > 1 and good > hold and s < 0.8 * p
        if second and stable is not None:
            second = np.count_nonzero(S != (prev != 0)) <= stable * max(S.sum(), 1)
        if second:
            step = 1 / (p * (1 - s)); beta = s * (1 - p) / (p * (1 - s)); n2 += 1
        else:
            step = richardson_step(p, s); beta = 0.0
        u = c + scale * step * g + beta * m
        if not np.isfinite(u).all() or np.abs(u).max() > 1e100: break
        if T0 is None: T0 = 0.9 * np.abs(u).max()
        prev, c = c, np.where(np.abs(u) > T0 * np.exp(-alpha * (k - 1)), u, 0.0)
        hist.append(pr.snr(c))
        if target is not None and hist[-1] >= target: break
    STATS.append(n2 / max(k, 1))
    return hist, pr.pairs


E.solve = solve      # tune / evaluate / part_image of exp_accel now know the auto rules


def run(kw, target, rule, safe, seeds):
    _, al = E.tune(kw, target, [rule], safe)
    STATS.clear(); sr, med = E.evaluate(kw, target, rule, al, safe, seeds)
    return dict(success=sr, med=med, alpha=al, order2=float(np.mean(STATS)) if STATS else None)


def select():
    res = {n: {sn: run(kw, t, n, False, TUNE) for sn, (kw, t) in ALL.items()} for n in RULES}
    best = {sn: min(res[n][sn]["med"] or 1e9 for n in RULES) for sn in ALL}
    for n in RULES:
        sr = np.mean([v["success"] for v in res[n].values()])
        rel = np.mean([(res[n][sn]["med"] or 1e9) / best[sn] for sn in ALL])
        print(f"{n:16s} mean success {sr:.3f}   mean cost / best rule {rel:.3f}")


def cost(chosen):
    out = {}
    for sn, (kw, t) in ALL.items():
        out[sn] = {n: run(kw, t, rl, sf, E.TEST) for n, rl, sf in (("R+safe", "R", True), ("R2+safe", "HB", True), ("auto", chosen, False))}
        print(sn, "|", "  ".join(f"{n}: {v['med']} ({v['success']:.0%}" + (f", order2 {v['order2']:.0%}" if n == "auto" else "") + ")" for n, v in out[sn].items()), flush=True)
    json.dump(dict(rule=chosen, scen=out), open("results/order_cost.json", "w"))


def image(chosen):
    E.METHODS = {"auto": ([chosen], False)}
    shutil.copy("results/accel_image.json", "/tmp/accel_image.json"); E.part_image()
    shutil.move("results/accel_image.json", "results/order_image.json"); shutil.copy("/tmp/accel_image.json", "results/accel_image.json")


if __name__ == "__main__":
    {"select": select, "cost": cost, "image": image}[sys.argv[1]](*sys.argv[2:])
