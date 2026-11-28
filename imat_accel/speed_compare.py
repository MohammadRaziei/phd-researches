"""IMAT (P0, lam=1.8, T1) versus the proposed T2+CG: (1) transform pairs, (2) wall-clock time per run.
Parameters = those tuned in bench.py / noise_study.py (results/*.json). Noise-free: oracle stop at the target SNR (SNR tracking on for
both methods). Noise: discrepancy stop, SNR tracking OFF (clean timing).   python speed_compare.py"""
import json, time, numpy as np
from imat_accel import *
from config import SCEN, TEST
B = json.load(open("results/bench.json"))["res"]; N_ = json.load(open("results/noise.json"))["res"]
T_PAIR = None
def t_pair(reps=2000):
    pr = make_problem(seed=0); c = np.random.default_rng(0).normal(size=pr.N); t = time.perf_counter()
    for _ in range(reps): pr.At(pr.A(c))
    return (time.perf_counter() - t) / reps
def timed(kw, scen, noise_db, tgt, reps=3):
    """median over test seeds of min-of-reps wall clock (ms); also median pairs and outer iterations."""
    T, P, IT, OK = [], [], [], []
    for sd in TEST:
        pr = make_problem(seed=sd, **(scen if noise_db is None else dict(scen, noise_snr_db=noise_db))); best = np.inf
        for _ in range(reps):
            with np.errstate(all="ignore"):
                t = time.perf_counter()
                R = (run(pr, maxit=300, target_db=tgt, **kw) if noise_db is None else run(pr, maxit=150, stop_sigma=pr.sigma, eta=1.1, stop_dof=True, track=False, **kw))
                dt = time.perf_counter() - t
            best = min(best, dt)
        T.append(best * 1e3); P.append(R.info["stop_pairs"] if noise_db is not None else R.pairs_to(tgt)); IT.append(len(R.info["supp"]))
    return np.median(T), np.median([p for p in P if np.isfinite(p)] or [np.nan]), np.median(IT), np.mean(np.isfinite(P))
def main():
    tp = t_pair(); rows = []; print(f"one transform pair (N=1024, idct+dct): {tp*1e6:.0f} us\n")
    cases = [(sn, None) for sn in SCEN] + [(sn, L) for L in (30, 10) for sn in ("S1a sparse K=30", "S1b sparse K=60", "S3a low-pass support K=40", "S4 filtered (fc=0.35N)")]
    for sn, L in cases:
        scen, tgt = SCEN[sn]
        if L is None: kb = B[sn]["M0s (lam=1.8)"]["kw"]; ko = B[sn]["T2 residual+M2"]["kw"]
        else: kb = N_[sn][str(L)]["M0s"]["kw"]; ko = N_[sn][str(L)]["T2+CG"]["kw"]
        tb, pb, ib, sb = timed(kb, scen, L, tgt); to, po, io, so = timed(ko, scen, L, tgt)
        rows.append(dict(scen=sn, noise=L, imat=dict(ms=tb, pairs=pb, its=ib, succ=sb), ours=dict(ms=to, pairs=po, its=io, succ=so)))
        print(f"{sn[:24]:24s} {'free' if L is None else str(L)+'dB':>5s} | pairs IMAT {pb:5.1f} ({sb:.0%}) ours {po:5.1f} ({so:.0%}) x{pb/po:4.2f} | time ms IMAT {tb:6.2f} ours {to:6.2f} x{tb/to:4.2f} | ms/pair {tb/pb:.2f} vs {to/po:.2f}", flush=True)
    json.dump(dict(t_pair_us=tp * 1e6, rows=rows), open("results/speed.json", "w"), indent=1)
if __name__ == "__main__": main()
