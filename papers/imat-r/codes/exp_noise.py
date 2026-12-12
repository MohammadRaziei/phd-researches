"""Noisy measurements y = A c + e.  python exp_noise.py <snr_dB>   (measurement SNR: 30, 20, 10)
Per method and scenario alpha is tuned on TUNE seeds by the mean oracle SNR; numbers use fresh seeds.
oracle = best SNR over 60 iterations (oracle stop, as in the paper) | it = iteration of that best | snr30 = SNR after 30 iterations."""
import sys, json, numpy as np
from scenarios import TUNE, SCEN
from core import make_problem
import exp_dd as D
import exp_fade as F

METHODS = ["IMAT 1", "IMAT 1.8", "order1", "order2", "VO", "dd+safe"]
NAMES = ["S1a", "S1b", "S3a", "S4", "X1"]
SC = {k: v for k, v in F.ALL.items() if k.split()[0] in NAMES}
TEST = list(range(95000, 95020))
ALPHAS = [0.05, 0.1, 0.2, 0.4, 0.8]


def noisy(kw, sd, snr_db):
    pr = make_problem(seed=sd, **kw)
    e = np.random.default_rng(sd + 777).standard_normal(pr.N) * pr.mask
    pr.y = pr.y + e * np.linalg.norm(pr.y) / np.linalg.norm(e) * 10 ** (-snr_db / 20)
    return pr


def curve(kw, sd, snr_db, m, al):
    pr = noisy(kw, sd, snr_db)
    with np.errstate(all="ignore"): h, _ = D.run(pr, m, al, 60)
    h = np.nan_to_num(np.array(h + [-100.0] * (60 - len(h))), nan=-100.0, neginf=-100.0)
    return h


def main(snr_db):
    out = {}
    for sn, (kw, _) in SC.items():
        out[sn] = {}
        for m in METHODS:
            al = max(ALPHAS, key=lambda a: np.mean([curve(kw, sd, snr_db, m, a).max() for sd in TUNE]))
            H = np.array([curve(kw, sd, snr_db, m, al) for sd in TEST])
            out[sn][m] = dict(alpha=al, oracle=float(np.median(H.max(1))), it=float(np.median(H.argmax(1) + 1)), snr30=float(np.median(H[:, 29])))
        print(sn.split()[0], f"noise {snr_db} dB | " + " | ".join(f"{m} {v['oracle']:.1f} dB @{v['it']:.0f}" for m, v in out[sn].items()), flush=True)
    json.dump(out, open(f"results/noise_{snr_db}.json", "w"))


if __name__ == "__main__":
    main(int(sys.argv[1]))
