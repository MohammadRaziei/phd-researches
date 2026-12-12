"""Noisy data with the repo's non-oracle stop_rel: stop when ||c_k - c_{k-1}|| / (||y||/sqrt(p)) < tol (tol = 0.01, the value chosen in the stopping notes; not re-tuned).
python exp_noise_stop.py <snr_dB>.  alpha tuned on TUNE by mean SNR at the stop (a run that never stops counts with its SNR after 300 iterations).
Reports SNR at the stop, transform pairs at the stop, fraction of runs that stopped; the oracle peak of exp_noise.py is shown for the gap."""
import sys, json, numpy as np
from scenarios import TUNE
import exp_dd as D
import exp_noise as N

TOL = 0.01; MAXIT = 300


class Stop(Exception): pass


def run_stop(kw, sd, snr_db, m, al):
    pr = N.noisy(kw, sd, snr_db); real = pr.snr; st = dict(prev=None, snr=-100.0, stopped=False, pairs=0.0)
    scale = np.linalg.norm(pr.y) / np.sqrt(pr.p)

    def hook(c):
        v = real(c); st["snr"] = v if np.isfinite(v) else -100.0; st["pairs"] = pr.pairs
        if st["prev"] is not None and np.linalg.norm(c - st["prev"]) / scale < TOL: st["stopped"] = True; raise Stop
        st["prev"] = c.copy(); return v
    pr.snr = hook
    try:
        with np.errstate(all="ignore"): D.run(pr, m, al, MAXIT)
    except Stop: pass
    return st


def main(snr_db):
    peak = json.load(open(f"results/noise_{snr_db}.json")); out = {}
    for sn, (kw, _) in N.SC.items():
        out[sn] = {}
        for m in N.METHODS:
            al = max(N.ALPHAS, key=lambda a: np.mean([run_stop(kw, sd, snr_db, m, a)["snr"] for sd in TUNE]))
            R = [run_stop(kw, sd, snr_db, m, al) for sd in N.TEST]
            out[sn][m] = dict(alpha=al, snr=float(np.median([r["snr"] for r in R])), pairs=float(np.median([r["pairs"] for r in R])),
                              stopped=float(np.mean([r["stopped"] for r in R])), oracle=peak[sn][m]["oracle"])
        print(sn.split()[0], f"noise {snr_db} dB | " + " | ".join(f"{m} {v['snr']:.1f} dB, {v['pairs']:.0f} pairs, {v['stopped']:.0%} stopped" for m, v in out[sn].items()), flush=True)
    json.dump(out, open(f"results/noise_stop_{snr_db}.json", "w"))


if __name__ == "__main__":
    main(int(sys.argv[1]))
