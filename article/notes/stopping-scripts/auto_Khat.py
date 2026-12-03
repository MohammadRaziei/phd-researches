"""K-free versions of the pruning threshold F = 5 ln(N/K) (stopping notes, 9.4): K is replaced by something the algorithm can see.
Same setup as auto_F_validate.py (T2+CG, nu=1, stop_rel=0.01, backward elimination; 4 scenarios x 40/20/10 dB), but NEW seeds (9000+),
so nothing here was seen while the rules were written.  Rules (a=5 everywhere, no new parameter):
  oracle K   : F = 5 ln(N/K)                       (needs K; the reference)
  K=|S_stop| : F = 5 ln(N/s0), s0 = support size at the stop (before pruning)
  adaptive   : removal from a support of size s is rejected if F_removal > 5 ln(N/s)   (threshold rises as the support shrinks)
  iterated   : K_hat <- |S| after pruning with F = 5 ln(N/K_hat), started at s0, at most 6 rounds
  F=14, F=20, no prune: references.
python auto_Khat.py [point indices, comma separated]    SEEDS=20 (per scenario and level) by default.  Prints per point and a total; AP_OUT dumps raw records.
"""
import os, sys, pickle, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "imat_accel"))
from imat_accel import *
from post_prune import prune_path, select
from noise_study import oracle_snr, GAP_OK
from auto_prune import BASE
from auto_F_grid import SC, LEVELS

SEEDS = int(os.environ.get("SEEDS", 20)); A = 5.0
PTS = [(256, 8), (512, 24), (1024, 16), (1024, 24), (1024, 48), (1024, 64), (2048, 32), (2048, 96), (4096, 8), (4096, 48), (4096, 200)]
RULES = ["oracle K", "K=|S_stop|", "adaptive", "iterated", "F=14", "F=20", "no prune"]


def pick_adaptive(steps, N):
    k = 0
    while k < len(steps) - 1 and steps[k]["F"] is not None and steps[k]["F"] <= A * np.log(N / len(steps[k]["idx"])): k += 1
    c = np.zeros(N); c[steps[k]["idx"]] = steps[k]["x"]
    return c, (steps[k + 1]["pairs"] if k + 1 < len(steps) else steps[k]["pairs"]), k


def pick_iterated(steps, N, s0, rounds=6):
    khat = s0
    for _ in range(rounds):
        c, pp, k = select(steps, A * np.log(N / max(khat, 1)), N)
        new = s0 - k
        if new == khat: break
        khat = new
    return c, pp, k


def one_point(N, K):
    rec = {r: dict(ok=[], pairs=[], size=[]) for r in RULES}; s0s = []
    for sc in SC:
        for L in LEVELS:
            for i in range(SEEDS):
                pr = make_problem(N=N, K=K, amp="flat", noise_snr_db=L, seed=9000 + i, **SC[sc]); orc = oracle_snr(pr)
                with np.errstate(all="ignore"): R = run(pr, maxit=150, stop_rel=0.01, nu=1.0, **BASE)
                st = bool(R.info["stopped"]); p_stop = R.info["stop_pairs"]; s0 = int(np.count_nonzero(R.c)); s0s.append(s0)
                with np.errstate(all="ignore"): steps = prune_path(pr, R.c, fmax=60)
                St = set(np.flatnonzero(pr.c_true))
                def put(rule, c2, pp):
                    f2 = pr.snr(c2); f2 = f2 if np.isfinite(f2) else -50.0
                    rec[rule]["ok"].append(st and orc - f2 <= GAP_OK); rec[rule]["pairs"].append(pp); rec[rule]["size"].append(int(np.count_nonzero(c2)))
                put("no prune", R.c, p_stop)
                if not steps:
                    for r in RULES[:-1]: put(r, R.c, p_stop)
                    continue
                put("oracle K", *select(steps, A * np.log(N / K), N)[:2])
                put("K=|S_stop|", *select(steps, A * np.log(N / max(s0, 1)), N)[:2])
                put("adaptive", *pick_adaptive(steps, N)[:2])
                put("iterated", *pick_iterated(steps, N, s0)[:2])
                put("F=14", *select(steps, 14.0, N)[:2]); put("F=20", *select(steps, 20.0, N)[:2])
    return rec, np.array(s0s)


if __name__ == "__main__":
    sel = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else range(len(PTS)); out = {}
    print(f"{'N':>5s} {'K':>4s} {'s0/K':>5s} " + " ".join(f"{r:>10s}" for r in RULES), flush=True)
    for ip in sel:
        N, K = PTS[ip]; rec, s0s = one_point(N, K); out[(N, K)] = (rec, s0s)
        print(f"{N:5d} {K:4d} {np.median(s0s)/K:5.2f} " + " ".join(f"{np.mean(rec[r]['ok']):10.3f}" for r in RULES), flush=True)
    if os.environ.get("AP_OUT"): pickle.dump(out, open(os.environ["AP_OUT"], "wb"))
