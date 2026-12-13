"""Reproduces the two confirmation runs quoted in Appendix app:alt (nine scenarios x {40,20,10} dB x 60 fresh seeds, DCT N=1024).
    python exp_rescue3_confirm.py event   # seeds 170000..: RESCUE2 vs event-driven (rho_thr=.1, gamma=.8), with (cold) and without (warm) reset -> results/rescue3_confirm.json
    python exp_rescue3_confirm.py floor   # seeds 172000..: RESCUE2 vs f(x)=(x+a*fb)/(x+a), a=.02, fb in {0,.25,.5}                         -> results/rescue3_floor_confirm.json
Success: stopped and within GAP_OK dB of LS on the true support."""
import sys, json, numpy as np
from scenarios import SCEN, GAP_OK
from core import make_problem, oracle_snr
from rescue2 import rescue2
from rescue3 import rescue3, rescue_f

MODES = {
    "event": (170000, {"R2": rescue2, "R3cold": lambda p: rescue3(p, rho_thr=0.1, gamma=0.8, restart=True), "R3warm": lambda p: rescue3(p, rho_thr=0.1, gamma=0.8)}, "results/rescue3_confirm.json"),
    "floor": (172000, {"R2": rescue2, **{name: (lambda b: (lambda p: rescue_f(p, "hypfloor", beta_min=0.0, fa=0.02, fb=b)))(fb) for name, fb in (("fb=0", 0.0), ("fb=.25", 0.25), ("fb=.5", 0.5))}}, "results/rescue3_floor_confirm.json"),
}

def main(mode):
    s0, V, out = MODES[mode]; cells = {n: SCEN[n][0] for n in SCEN if "compressible" not in n}
    cells.update({"p.15 K30": dict(K=30, p=0.15, amp="flat"), "p.3 K70": dict(K=70, p=0.3, amp="flat"), "p.7 K30": dict(K=30, p=0.7, amp="flat")})
    res = {}; tot = {m: [0.0, 0.0, 0] for m in V}
    for n, kw in cells.items():
        for L in (40, 20, 10):
            ok = {m: [] for m in V}; P = {m: [] for m in V}
            for s in range(s0, s0 + 60):
                orc = oracle_snr(make_problem(noise_snr_db=L, seed=s, **kw))
                for m, f in V.items():
                    pr = make_problem(noise_snr_db=L, seed=s, **kw)
                    with np.errstate(all="ignore"): c, i = f(pr)
                    sn = pr.snr(c); sn = sn if np.isfinite(sn) else -50.0; ok[m].append(bool(bool(i["stopped"]) and orc - sn <= GAP_OK)); P[m].append(i["pairs"])
            res[f"{n}|{L}"] = {m: dict(ok=float(np.mean(ok[m])), pairs=float(np.mean(P[m]))) for m in V}
            for m in V: tot[m][0] += np.mean(ok[m]); tot[m][1] += np.mean(P[m]); tot[m][2] += 1
    json.dump(res, open(out, "w"))
    for m, t in tot.items(): print(f"{m:8s} success {100*t[0]/t[2]:5.1f}%   mean pairs {t[1]/t[2]:6.1f}")

if __name__ == "__main__": main(sys.argv[1])
