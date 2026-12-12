"""Ramp control vs VO on noisy data, oracle stop (best SNR within 60 iterations), same protocol as exp_noise.py.  python exp_ramp_oracle.py <snr_dB>"""
import sys, json, numpy as np
from scenarios import TUNE
import exp_dd as D
import exp_noise as N
import exp_ramp as R

NAMES = ["VO", "ramp w.1 k.25", "ramp w.1 k.5"]
_run = D.run
D.run = lambda pr, m, al, maxit, *a, **k: (R.run(pr, m, al, maxit), maxit) if m.startswith("ramp") else _run(pr, m, al, maxit, *a, **k)


def main(snr_db):
    out = {}
    for sn, (kw, _) in N.SC.items():
        out[sn] = {}
        for m in NAMES:
            al = max(N.ALPHAS, key=lambda a: np.mean([N.curve(kw, sd, snr_db, m, a).max() for sd in TUNE]))
            H = np.array([N.curve(kw, sd, snr_db, m, al) for sd in N.TEST])
            out[sn][m] = dict(alpha=al, oracle=float(np.median(H.max(1))), it=float(np.median(H.argmax(1) + 1)))
        print(sn.split()[0], f"{snr_db} dB | " + " | ".join(f"{m}: {v['oracle']:.1f} dB @{v['it']:.0f}" for m, v in out[sn].items()), flush=True)
    json.dump(out, open(f"results/ramp_oracle_{snr_db}.json", "w"))


if __name__ == "__main__":
    main(int(sys.argv[1]))
