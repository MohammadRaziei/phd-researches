"""(A) parameters re-tuned for the non-oracle stop of IMAT.m (eps=1e-4): tune on seeds 100-107, test on 0-19.
   (B) the same stop rule with measurement noise, parameters of noise_study.py (tuned for the discrepancy stop).
python stop_more.py  -> results/bench_stop_tuned.json, results/noise_stop.json"""
import json, sys, numpy as np
from imat_accel import *
from config import SCEN, TEST, TUNE
from bench import METHODS
from noise_study import oracle_snr, LEVELS, GAP_OK
EPS = 1e-4; MS = ["M0s (lam=1.8)", "M0", "M2 CG", "T2 residual+M2", "T2 Rich. (M0 step)", "T2+M2 Rich."]
def stop_run(kw, pr, maxit=300):
    with np.errstate(all="ignore"): r = run(pr, maxit=maxit, stop_rel=EPS, **kw)
    return r, (r.hist[-1][1] if r.hist else -np.inf)
def partA():
    import os
    path = "results/bench_stop_tuned.json"
    old = json.load(open(path)) if os.path.exists(path) else {}   # incremental: entries already present are kept (deterministic)
    out = {}
    for sn, (scen, target) in SCEN.items():
        out[sn] = {}
        for m in MS:
            if m in old.get(sn, {}): out[sn][m] = old[sn][m]; continue
            def stats(kw, seeds):
                P, F = [], []
                for sd in seeds:
                    r, f = stop_run(kw, make_problem(seed=sd, **scen)); P.append(r.info["stop_pairs"]); F.append(f)
                P, F = np.array(P), np.array(F); ok = F >= target - 1e-9
                return P, ok
            def score(kw):
                P, ok = stats(kw, TUNE); return (-ok.mean(), np.median(P[ok]) if ok.any() else np.inf)
            best = min((kw for _, kw in METHODS[m]), key=score)
            P, ok = stats(best, TEST)
            out[sn][m] = dict(kw=best, pairs=P.tolist(), succ=float(ok.mean()), med_pairs=float(np.median(P[ok])) if ok.any() else None)
            print(f"A {sn[:22]:22s} {m:15s} success {ok.mean():4.0%} median pairs {out[sn][m]['med_pairs']}  {best}", flush=True)
    partP0(out)
    json.dump(out, open(path, "w"), indent=1)
def partP0(out):
    """P0 = IMAT.m as published: own T0, alpha, lam=1.8, own stop (eps=1e-4), nothing tuned. Success = SNR at its stop >= target."""
    for sn, (scen, target) in SCEN.items():
        P, F = [], []
        for sd in TEST:
            pr = make_problem(seed=sd, **scen)
            with np.errstate(all="ignore"): r = run_p0(pr)
            P.append(r.info["stop_pairs"]); F.append(r.hist[-1][1] if r.hist else -np.inf)
        P, F = np.array(P), np.array(F); ok = F >= target - 1e-9
        out[sn]["P0"] = dict(kw=None, pairs=P.tolist(), final=F.tolist(), succ=float(ok.mean()), med_pairs=float(np.median(P[ok])) if ok.any() else None)
        print(f"P0 {sn[:22]:22s} success {ok.mean():4.0%} median pairs at stop {out[sn]['P0']['med_pairs']}  median final SNR {np.median(F):.1f}", flush=True)
def partB():
    Nz = json.load(open("results/noise.json"))["res"]; out = {}
    for sn in Nz:
        scen0 = SCEN[sn][0]; out[sn] = {}
        for L in LEVELS:
            out[sn][str(L)] = {}
            for m in ("M0s", "M0", "M2", "T2+CG"):
                e = Nz[sn][str(L)][m]; kw = {k: v for k, v in e["kw"].items() if k != "use_pre"}
                G, P, OK = [], [], []
                for sd in TEST:
                    pr = make_problem(seed=sd, **dict(scen0, noise_snr_db=L)); orc = oracle_snr(pr)
                    with np.errstate(all="ignore"): r = run(pr, maxit=150, stop_rel=EPS, track=False, **kw)
                    f = pr.snr(r.c); f = f if np.isfinite(f) else -50.0
                    G.append(orc - f); P.append(r.info["stop_pairs"]); OK.append(bool(r.info["stopped"]) and orc - f <= GAP_OK)
                G, P, OK = np.array(G), np.array(P), np.array(OK)
                out[sn][str(L)][m] = dict(succ=float(OK.mean()), gap_med=float(np.median(G)), pairs_med=float(np.median(P)),
                                          disc_succ=e["succ"], disc_gap_med=e["gap_med"], disc_pairs_med=e["pairs_med"])
                o = out[sn][str(L)][m]
                print(f"B {sn[:12]:12s} {L:2d} dB {m:6s}: rel-change stop success {o['succ']:4.0%} gap {o['gap_med']:5.1f} dB pairs {o['pairs_med']:5.1f} | discrepancy stop success {o['disc_succ']:4.0%} gap {o['disc_gap_med']:5.1f} pairs {o['disc_pairs_med']:5.1f}", flush=True)
    json.dump(out, open("results/noise_stop.json", "w"), indent=1)
if __name__ == "__main__":
    if "A" in sys.argv[1:]: partA()          # python stop_more.py A  -> only the noise-free part (fast)
    else: partB(); partA()
