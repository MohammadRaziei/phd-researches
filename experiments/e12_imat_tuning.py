"""E12  Is IMAT's weakness in compressive RIS just untuned parameters?  K known, so only candidate
quality + refinement is measured.  IMAT settings = (iterations, alpha, step multiplier on 1/||A||^2).
Hard cells (T, K, SNR): (48,10,10), (48,10,15), (32,7,15).  Success: K estimates within 1 deg after
Gauss-Newton refinement of the top-K IMAT peaks; OMP-seq with K iterations is the reference.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sparse_doa import CompressiveRIS, imat, peaks_all, gauss_newton, omp_path, draw_angles

N, TOL = 64, 1.0
SETTINGS = [(85, 0.05, 1.0), (200, 0.02, 1.0), (400, 0.01, 1.0), (85, 0.05, 1.8), (200, 0.02, 1.8)]
CELLS = [(48, 10, 10), (48, 10, 15), (32, 7, 15)]


def main(runs=60, seed=71):
    print(f"{'cell (T,K,SNR)':16s} {'OMP':>5s} " + " ".join(f"{str(s):>18s}" for s in SETTINGS))
    for T, K, snr in CELLS:
        model = CompressiveRIS(N=N, T=T)
        rng = np.random.default_rng(seed)
        sig2 = K * N / 10 ** (snr / 10)
        hit = {"OMP": 0, **{s: 0 for s in SETTINGS}}
        for _ in range(runs):
            truth = draw_angles(K, rng)
            s_ = np.exp(2j * np.pi * rng.random(K))
            y = model.eff(np.deg2rad(truth)) @ s_ + np.sqrt(sig2 / 2) * (
                rng.standard_normal(T) + 1j * rng.standard_normal(T))
            est = np.sort(np.rad2deg(omp_path(model, y, K)[-1]))
            hit["OMP"] += bool(np.all(np.abs(est - truth) < TOL))
            for st in SETTINGS:
                pk = peaks_all(imat(y, model.A0, iters=st[0], alpha=st[1], mult=st[2]))[:K]
                if len(pk) < K:
                    continue
                est = np.sort(np.rad2deg(gauss_newton(model, model.thg[pk], y)))
                hit[st] += bool(np.all(np.abs(est - truth) < TOL))
        print(f"{str((T, K, snr)):16s} {100*hit['OMP']/runs:5.0f} " +
              " ".join(f"{100*hit[s]/runs:18.0f}" for s in SETTINGS))


if __name__ == "__main__":
    main()
