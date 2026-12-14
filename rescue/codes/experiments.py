"""Experiments of the RESCUE article.  Every command writes one JSON file into ``results/``.

    python experiments.py quality   --scenarios S1 S2      # success, cost, time against the input SNR (noisy data)
    python experiments.py noisefree                          # exact-support recovery without noise (K-free methods)
    python experiments.py speed                              # transform pairs needed to reach 40 dB (noise-free)
    python experiments.py scaling                            # cost and wall-clock time against N
    python experiments.py rho                                # distribution of the unexplained fraction after pass 1
    python experiments.py traces                             # SNR against transform pairs on one noise-free problem

Seeds: TUNE seeds only choose the IMAT parameters, TEST seeds are never used for any choice.  All runs are serial
and deterministic (apart from wall-clock times).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import rescue_lib as rl
from rescue_lib.rescue import RescueConfig

RESULTS = Path(__file__).parent / "results"
TEST_SEEDS = list(range(200000, 200040))      # 40 held-out seeds
TUNE_SEEDS = list(range(210000, 210008))      # 8 seeds, used only to tune IMAT
LEVELS_DB = [40, 35, 30, 25, 20, 15, 10, 5]   # input SNR
IMAT_ALPHAS = [0.05, 0.07, 0.1, 0.14, 0.2, 0.28, 0.4, 0.57, 0.8]
IMAT_TOLS = [1e-4, 1e-3, 1e-2]

K_FREE = ["IMAT", "RESCUE-C", "RESCUE-1P", "RESCUE"]            # need neither K nor sigma
ABLATION = ["thr", "RESCUE (no ramp)"]                          # extra variants of the ablation study
K_GIVEN = ["NIHT", "HTP", "CGIHT-R"]                            # are given the exact K and sigma


# ---------------------------------------------------------------------------------------------------------
# methods
# ---------------------------------------------------------------------------------------------------------
def make_methods(alpha: float, tol: float) -> dict:
    """name -> callable(prob, K, sigma) -> Result."""
    no_cg, no_ramp = RescueConfig(use_cg=False), RescueConfig(ramp=None)
    return {
        "IMAT": lambda p, k, s: rl.imat(p, alpha=alpha, stop_tol=tol),
        "thr": lambda p, k, s: rl.rescue_c(p, no_cg),
        "RESCUE-C": lambda p, k, s: rl.rescue_c(p),
        "RESCUE-1P": lambda p, k, s: rl.rescue_1p(p),
        "RESCUE": lambda p, k, s: rl.rescue(p),
        "RESCUE (no ramp)": lambda p, k, s: rl.rescue(p, no_ramp),
        "NIHT": lambda p, k, s: rl.niht(p, k, s),
        "HTP": lambda p, k, s: rl.htp(p, k, s),
        "CGIHT-R": lambda p, k, s: rl.cgiht_restarted(p, k, s),
    }


def evaluate(fn, prob, k, sigma, oracle_db) -> dict:
    """Run one method on one problem; returns success flag, pairs, gap to the oracle (dB) and wall time (ms)."""
    start = time.perf_counter()
    with np.errstate(all="ignore"):
        res = fn(prob, k, sigma)
    ms = 1e3 * (time.perf_counter() - start)
    gap = None if oracle_db is None else float(rl.gap_to_oracle(prob, res.c, oracle_db))
    snr = prob.snr(res.c)
    return dict(ok=bool(rl.is_success(prob, res.c, res.stopped, oracle_db)), pairs=float(res.pairs), gap=gap, ms=ms,
                snr=float(snr) if np.isfinite(snr) else None, stopped=bool(res.stopped), rho=res.info.get("rho"),
                second=res.info.get("second_pass"))


def tune_imat(scenario: rl.Scenario, level) -> tuple[float, float]:
    """IMAT parameters (alpha, stop tolerance) for one scenario and noise level: highest success on the TUNE seeds,
    ties broken by the lowest median cost.  This gives IMAT knowledge of the scenario and of the noise level."""
    best, best_key = None, None
    problems = [scenario.make(s, level) for s in TUNE_SEEDS]
    oracles = [None if level is None else rl.oracle_snr(p) for p in problems]
    for alpha in IMAT_ALPHAS:
        for tol in IMAT_TOLS:
            rows = [evaluate(make_methods(alpha, tol)["IMAT"], p, None, 0.0, o) for p, o in zip(problems, oracles)]
            ok = np.array([r["ok"] for r in rows])
            cost = np.median([r["pairs"] for r, k in zip(rows, ok) if k]) if ok.any() else 1e9
            key = (-ok.mean(), cost)
            if best_key is None or key < best_key:
                best, best_key = (alpha, tol), key
    return best


def to_level(token: str):
    """'free' -> None (noise-free); otherwise the input SNR in dB."""
    if token == "free":
        return None
    value = float(token)
    return int(value) if value.is_integer() else value


def level_key(level) -> str:
    return "free" if level is None else str(level)


def write(name: str, payload: dict):
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / name, "w") as f:
        json.dump(payload, f)
    print("wrote", RESULTS / name, flush=True)


# ---------------------------------------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------------------------------------
def cmd_quality(args):
    """Noisy data: every method on the same problems; IMAT is tuned per scenario and level."""
    for key in args.scenarios:
        scenario = rl.SCENARIOS[key]
        out = {"scenario": key, "levels": {}}
        for level in args.levels:
            alpha, tol = tune_imat(scenario, level)
            methods = make_methods(alpha, tol)
            names = K_FREE + ABLATION + K_GIVEN
            cell = {n: [] for n in names}
            for seed in TEST_SEEDS[:args.seeds]:
                prob = scenario.make(seed, level)
                oracle = rl.oracle_snr(prob)
                for n in names:
                    cell[n].append(evaluate(methods[n], prob, scenario.K, prob.sigma, oracle))
            out["levels"][level_key(level)] = dict(alpha=alpha, tol=tol, methods=cell)
            print(key, level, {n: round(float(np.mean([r["ok"] for r in cell[n]])), 2) for n in K_FREE + K_GIVEN},
                  flush=True)
        write(f"quality_{key}.json", out)


def cmd_noisefree(args):
    """Noise-free data: success = exact support.  The K-based methods have no residual-based stop without noise."""
    out = {}
    for key in rl.MAIN + rl.HARD:
        scenario = rl.SCENARIOS[key]
        alpha, tol = tune_imat(scenario, None)
        methods = make_methods(alpha, tol)
        names = K_FREE + ABLATION
        cell = {n: [] for n in names}
        for seed in TEST_SEEDS:
            prob = scenario.make(seed, None)
            for n in names:
                cell[n].append(evaluate(methods[n], prob, scenario.K, 0.0, None))
        out[key] = dict(alpha=alpha, tol=tol, methods=cell)
        print(key, {n: round(float(np.mean([r["ok"] for r in cell[n]])), 2) for n in K_FREE}, flush=True)
    write("noisefree.json", out)


def first_reaching(history, target_db):
    for pairs, snr in history:
        if snr >= target_db:
            return float(pairs)
    return None


def imat_pairs_to(prob, alpha, target_db):
    """Transform pairs IMAT needs to reach target_db (oracle stop); None if it does not within 300 iterations."""
    with np.errstate(all="ignore"):
        res = rl.imat(prob, alpha=alpha, target_db=target_db)
    return float(res.pairs) if prob.snr(res.c) >= target_db else None


def cmd_speed(args):
    """Noise-free convergence speed: transform pairs until the SNR first reaches 40 dB (no stopping rule involved).
    IMAT gets the best decay rate of its grid per scenario (chosen on the TUNE seeds); the others have no parameter."""
    target = 40.0
    out = {}
    for key in rl.MAIN:
        scenario = rl.SCENARIOS[key]
        tune = [scenario.make(s, None) for s in TUNE_SEEDS]
        score = {}
        for alpha in IMAT_ALPHAS:
            pairs = [imat_pairs_to(p, alpha, target) for p in tune]
            reached = [v for v in pairs if v is not None]
            score[alpha] = (-len(reached) / len(pairs), float(np.median(reached)) if reached else np.inf)
        alpha = min(score, key=score.get)
        rows = {n: [] for n in ["IMAT", "RESCUE-C", "NIHT", "HTP", "CGIHT-R"]}
        for seed in TEST_SEEDS:
            prob = scenario.make(seed, None)
            rows["IMAT"].append(imat_pairs_to(prob, alpha, target))
            with np.errstate(all="ignore"):
                h = []
                rl.rescue_c(prob, history=h)
                rows["RESCUE-C"].append(first_reaching(h, target))
                for name, fn in (("NIHT", rl.niht), ("HTP", rl.htp), ("CGIHT-R", rl.cgiht_restarted)):
                    h = []
                    fn(prob, scenario.K, 0.0, history=h)
                    rows[name].append(first_reaching(h, target))
        out[key] = dict(alpha=alpha, pairs=rows)
        print(key, alpha, {n: _median(v) for n, v in rows.items()}, flush=True)
    write("speed.json", out)


def _median(values):
    reached = [v for v in values if v is not None]
    return float(np.median(reached)) if len(reached) == len(values) else None


def cmd_scaling(args):
    """Cost against N at fixed density K/N = 30/1024, p = 0.3, 20 dB input SNR (flat amplitudes, DCT)."""
    base = rl.SCENARIOS["S1"]
    alpha, tol = tune_imat(base, 20)         # IMAT: parameters tuned at N = 1024, then reused
    rows = []
    for n in args.sizes:
        k = round(base.K * n / base.N)
        scenario = rl.Scenario("S1N", "", "", K=k, p=base.p, N=n)
        methods = make_methods(alpha, tol)
        names = ["IMAT", "RESCUE-C", "RESCUE", "HTP"]
        cell = {name: [] for name in names}
        for seed in TEST_SEEDS[:args.seeds]:
            prob = scenario.make(seed, 20)
            for name in names:
                cell[name].append(evaluate(methods[name], prob, k, prob.sigma, None))
        rows.append(dict(N=n, K=k, methods=cell))
        print(n, {name: (round(float(np.median([r["pairs"] for r in cell[name]])), 1),
                         round(float(np.median([r["ms"] for r in cell[name]])), 1)) for name in names}, flush=True)
    write("scaling.json", dict(alpha=alpha, tol=tol, rows=rows))


def cmd_rho(args):
    """Unexplained fraction rho after pass 1, all scenarios, noise-free and 40/20/10 dB, 60 seeds each."""
    rho = []
    for key in rl.MAIN + rl.HARD:
        scenario = rl.SCENARIOS[key]
        for level in (None, 40, 20, 10):
            for seed in range(220000, 220060):
                prob = scenario.make(seed, level)
                with np.errstate(all="ignore"):
                    rho.append(rl.rescue_1p(prob).info["rho"])
    write("rho.json", dict(rho=rho))
    r = np.array(rho)
    print(len(r), "problems;", int((r < 0.3).sum()), "below 0.3,", int(((r >= 0.3) & (r <= 0.6)).sum()),
          "in [0.3, 0.6],", int((r > 0.6).sum()), "above 0.6")


def cmd_traces(args):
    """SNR against transform pairs on one noise-free S1 problem."""
    scenario = rl.SCENARIOS["S1"]
    prob = scenario.make(TEST_SEEDS[0], None)
    traces = {}
    with np.errstate(all="ignore"):
        for alpha in (0.05, 0.14, 0.4):
            h = []
            rl.imat(prob, alpha=alpha, max_iter=300, history=h)
            traces[f"IMAT (alpha={alpha})"] = h
        h = []
        rl.rescue_c(prob, history=h)
        traces["RESCUE-C"] = h
        for name, fn in (("NIHT", rl.niht), ("HTP", rl.htp), ("CGIHT-R", rl.cgiht_restarted)):
            h = []
            fn(prob, scenario.K, 0.0, history=h)
            traces[name] = h
        finals = {}
        for name, fn in (("RESCUE-1P", rl.rescue_1p), ("RESCUE", rl.rescue)):
            r = fn(prob)
            finals[name] = (float(r.pairs), float(prob.snr(r.c)))
    write("traces.json", dict(traces={k: [(float(a), float(b)) for a, b in v] for k, v in traces.items()},
                              finals=finals))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    q = sub.add_parser("quality")
    q.add_argument("--scenarios", nargs="+", default=list(rl.MAIN + rl.HARD))
    q.add_argument("--levels", nargs="+", type=to_level, default=LEVELS_DB)
    q.add_argument("--seeds", type=int, default=len(TEST_SEEDS))
    q.set_defaults(func=cmd_quality)
    for name, func in (("noisefree", cmd_noisefree), ("speed", cmd_speed), ("rho", cmd_rho), ("traces", cmd_traces)):
        sub.add_parser(name).set_defaults(func=func)
    s = sub.add_parser("scaling")
    s.add_argument("--sizes", nargs="+", type=int, default=[1024, 4096, 16384, 65536])
    s.add_argument("--seeds", type=int, default=5)
    s.set_defaults(func=cmd_scaling)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
