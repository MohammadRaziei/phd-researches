"""E08  Close-target stress test (M=25 ULA, grid 2 deg, K=3: far target at -12.5 deg + a pair at 40 deg
and 40+sep deg).  Rules: K known | sigma known (disc) | V2 (gamma=1, sigma-free).
Success = K_hat == K and every refined angle within min(4, sep/2) deg.  Cell = success% (mean K_hat).
Rayleigh limit at 40 deg is about 6 deg.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sparse_doa import FullArray, imat_path, omp_path, energy, scores, pick_disc

M, K = 25, 3
RULES = ("K known", "sigma known", "V2")


def run(sep, snrs=(10, 15, 20), runs=200, seed=31):
    truth = np.array([-12.5, 40.0, 40.0 + sep])
    tol = min(4.0, sep / 2)
    model = FullArray(M, step_deg=2.0)
    At = model.eff(np.deg2rad(truth))
    rng = np.random.default_rng(seed)
    print(f"\n=== separation {sep:.0f} deg (tol {tol:.1f} deg, Delta u ~ "
          f"{np.cos(np.deg2rad(40))*np.deg2rad(sep):.3f} vs 2/M = {2/M:.3f}) ===")
    print(f"{'SNR':>4} {'gen':5s} " + " ".join(f"{r:>13s}" for r in RULES) + f" {'RMSE pair (K known)':>22s}")
    for snr in snrs:
        sig2 = K / 10 ** (snr / 10)
        res = {(g, r): ([], []) for g in ("IMAT", "OMP") for r in RULES}
        rm = {g: [] for g in ("IMAT", "OMP")}
        for _ in range(runs):
            s = np.exp(2j * np.pi * rng.random(K))
            y = At @ s + np.sqrt(sig2 / 2) * (rng.standard_normal(M) + 1j * rng.standard_normal(M))
            for g, fn in (("IMAT", imat_path), ("OMP", omp_path)):
                path = fn(model, y, K + 5)
                if not path:
                    for r in RULES:
                        res[(g, r)][0].append(False)
                        res[(g, r)][1].append(0)
                    continue
                e = np.array([energy(model, th, y) for th in path])
                ks = np.arange(1, len(path) + 1)
                disc = pick_disc(e, ks, sig2, M)
                v2 = int(np.argmin(scores(e, ks, M, model.G, gamma=1.0)["v2"])) + 1
                for r, k in (("K known", min(K, len(path))), ("sigma known", disc), ("V2", v2)):
                    est = np.sort(np.rad2deg(path[k - 1]))
                    ok = k == K and len(est) == K and bool(np.all(np.abs(est - truth) < tol))
                    res[(g, r)][0].append(ok)
                    res[(g, r)][1].append(k)
                    if r == "K known" and len(est) == K:
                        rm[g].append(est[1:] - truth[1:])
        for g in ("IMAT", "OMP"):
            cells = [f"{100*np.mean(res[(g, r)][0]):4.0f} ({np.mean(res[(g, r)][1]):.2f})" for r in RULES]
            err = np.concatenate(rm[g]) if rm[g] else np.array([np.nan])
            print(f"{snr:>4} {g:5s} " + " ".join(f"{c:>13s}" for c in cells)
                  + f" {np.sqrt(np.mean(err**2)):22.3f}")


if __name__ == "__main__":
    for sep in (8, 6, 5, 4, 3):
        run(sep)
