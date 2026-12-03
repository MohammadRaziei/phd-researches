"""Success-vs-F curves for the main method (T2+CG, nu=1, stop_rel=0.01, backward elimination) on a grid of N and K (both doubling, K <= N/16), per scenario and noise level,
with many fresh seeds per point (SEEDS, default 40, seeds 1000+; not the TUNE/TEST seeds).  Descriptive: the best F is read off the same seeds, so it is not a test number.
Scenarios: sparse (p=0.3), lowpass support (p=0.3), filtered fc=0.35N (p=0.4), burst loss (p=0.4, length 8); flat amplitudes; noise 40/20/10 dB.
python auto_F_grid.py N [K_list comma separated]   (AP_OUT=file dumps {(K,scenario,dB): dict(ok=[seeds x F], ok0=[seeds], pairs=[seeds x F], stopped=[seeds])})"""
import os, sys, pickle, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "imat_accel"))
from imat_accel import *
from post_prune import prune_path, select
from noise_study import oracle_snr, GAP_OK
from auto_prune import BASE

FS = [3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 34, 40, 50]
SC = {"sparse": dict(p=0.3), "lowpass": dict(p=0.3, support="lowpass"), "filtered": dict(p=0.4, cutoff=0.35), "burst": dict(p=0.4, mask_kind="burst")}
LEVELS = (40, 20, 10); SEEDS = int(os.environ.get("SEEDS", 40))


def point(N, K, sc, L, basis="dct"):
    ok = np.zeros((SEEDS, len(FS)), bool); pairs = np.zeros((SEEDS, len(FS))); ok0 = np.zeros(SEEDS, bool); st = np.zeros(SEEDS, bool)
    for i in range(SEEDS):
        pr = make_problem(N=N, K=K, amp="flat", noise_snr_db=L, seed=1000 + i, basis=basis, **SC[sc]); orc = oracle_snr(pr)
        with np.errstate(all="ignore"): R = run(pr, maxit=150, stop_rel=0.01, nu=1.0, **BASE)
        st[i] = bool(R.info["stopped"]); f = pr.snr(R.c); ok0[i] = st[i] and orc - (f if np.isfinite(f) else -50.0) <= GAP_OK
        with np.errstate(all="ignore"): steps = prune_path(pr, R.c, fmax=max(FS))
        for j, t in enumerate(FS):
            c2, pp, k = (R.c, pr.pairs, 0) if not steps else select(steps, t, N)
            f2 = pr.snr(c2); f2 = f2 if np.isfinite(f2) else -50.0
            ok[i, j] = st[i] and orc - f2 <= GAP_OK; pairs[i, j] = pp
    return dict(ok=ok, ok0=ok0, pairs=pairs, stopped=st)


if __name__ == "__main__":
    N = int(sys.argv[1]); Ks = [int(k) for k in sys.argv[2].split(",")] if len(sys.argv) > 2 else [k for k in (4, 8, 16, 32, 64, 128, 256, 512) if k <= N // 16]
    out = {}; t0 = time.time()
    for K in Ks:
        for sc in SC:
            for L in LEVELS:
                out[(K, sc, L)] = point(N, K, sc, L)
        print(f"N={N} K={K} [{time.time()-t0:.0f}s]", flush=True)
    if os.environ.get("AP_OUT"): pickle.dump(out, open(os.environ["AP_OUT"], "wb"))
