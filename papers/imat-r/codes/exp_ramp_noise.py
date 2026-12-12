"""Ramp control (exp_ramp.py) vs VO on noisy data with the stop_rel rule of exp_noise_stop.py.  python exp_ramp_noise.py <snr_dB>"""
import sys, json, numpy as np
from scenarios import TUNE
import exp_dd as D
import exp_noise as N
import exp_noise_stop as P
import exp_ramp as R

NAMES = ["VO", "ramp w.1 k.25", "ramp w.1 k.5"]
_run = D.run
D.run = lambda pr, m, al, maxit, *a, **k: R.run(pr, m, al, maxit) if m.startswith("ramp") else _run(pr, m, al, maxit, *a, **k)


def main(snr_db):
    out = {}
    for sn, (kw, _) in N.SC.items():
        out[sn] = {}
        for m in NAMES:
            al = max(N.ALPHAS, key=lambda a: np.mean([P.run_stop(kw, sd, snr_db, m, a)["snr"] for sd in TUNE]))
            r = [P.run_stop(kw, sd, snr_db, m, al) for sd in N.TEST]
            out[sn][m] = dict(alpha=al, snr=float(np.median([x["snr"] for x in r])), pairs=float(np.median([x["pairs"] for x in r])), stopped=float(np.mean([x["stopped"] for x in r])))
        print(sn.split()[0], f"{snr_db} dB | " + " | ".join(f"{m}: {v['snr']:.1f} dB, {v['pairs']:.0f} pairs, {v['stopped']:.0%}" for m, v in out[sn].items()), flush=True)
    json.dump(out, open(f"results/ramp_noise_{snr_db}.json", "w"))


if __name__ == "__main__":
    main(int(sys.argv[1]))
