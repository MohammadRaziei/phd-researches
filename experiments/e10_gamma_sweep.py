"""E10  Calibration of the search-penalty weight gamma in V2, swept separately for IMAT-seq and OMP-seq.
If the IMAT edge at gamma = 1 is only a calibration effect, the best gamma for OMP closes the gap.
Cell = success% (mean K_hat).  "best gamma" is picked on the same data, so it is optimistic for BOTH.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sparse_doa import FullArray, imat_path, omp_path, energy, scores

M, K = 25, 3
GAMMAS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
CONFIGS = {
    "easy (far targets)": [-12.5, 43.85, 76.8],
    "pair 6 deg": [-12.5, 40.0, 46.0],
    "pair 4 deg": [-12.5, 40.0, 44.0],
    "pair 3 deg": [-12.5, 40.0, 43.0],
}


def run(name, ang, snrs=(10, 15), runs=200, seed=51):
    truth = np.array(ang)
    tol = min(4.0, min(np.diff(np.sort(truth))) / 2)
    model = FullArray(M, step_deg=2.0)
    At = model.eff(np.deg2rad(truth))
    rng = np.random.default_rng(seed)
    print(f"\n=== {name} (tol {tol:.1f} deg) ===")
    print(f"{'SNR':>4} {'gen':5s} " + " ".join(f"g={g:<4}".rjust(12) for g in GAMMAS))
    best = {}
    for snr in snrs:
        sig2 = K / 10 ** (snr / 10)
        acc = {(g, ga): ([], []) for g in ("IMAT", "OMP") for ga in GAMMAS}
        for _ in range(runs):
            s = np.exp(2j * np.pi * rng.random(K))
            y = At @ s + np.sqrt(sig2 / 2) * (rng.standard_normal(M) + 1j * rng.standard_normal(M))
            for g, fn in (("IMAT", imat_path), ("OMP", omp_path)):
                path = fn(model, y, K + 5)
                if not path:
                    for ga in GAMMAS:
                        acc[(g, ga)][0].append(False)
                        acc[(g, ga)][1].append(0)
                    continue
                e = np.array([energy(model, th, y) for th in path])
                ks = np.arange(1, len(path) + 1)
                for ga in GAMMAS:
                    k = int(np.argmin(scores(e, ks, M, model.G, gamma=ga)["v2"])) + 1
                    est = np.sort(np.rad2deg(path[k - 1]))
                    acc[(g, ga)][0].append(k == K and bool(np.all(np.abs(est - truth) < tol)))
                    acc[(g, ga)][1].append(k)
        for g in ("IMAT", "OMP"):
            vals = [100 * np.mean(acc[(g, ga)][0]) for ga in GAMMAS]
            cells = [f"{v:4.0f} ({np.mean(acc[(g, ga)][1]):.2f})" for v, ga in zip(vals, GAMMAS)]
            best[(snr, g)] = (max(vals), GAMMAS[int(np.argmax(vals))])
            print(f"{snr:>4} {g:5s} " + " ".join(f"{c:>12s}" for c in cells))
    print("  best gamma (optimistic):  " + "   ".join(
        f"{snr} dB: IMAT {best[(snr, 'IMAT')][0]:.0f}@{best[(snr, 'IMAT')][1]}  "
        f"OMP {best[(snr, 'OMP')][0]:.0f}@{best[(snr, 'OMP')][1]}" for snr in snrs))


if __name__ == "__main__":
    for n, a in CONFIGS.items():
        run(n, a)
