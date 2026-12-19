"""E11  Compressive RIS DOA, single-antenna receiver:  y = Phi @ Psi(theta) @ s + n.

N = 64 RIS elements (half-wavelength ULA), T random unit-modulus phase patterns (T < N), 1-deg grid (G = 180).
Targets: K in {4, 7, 10}, random angles in [-70, 70] deg with >= 8 deg separation, redrawn every trial;
unit-modulus amplitudes with random phase.  SNR is per measurement: signal power K*N over noise variance.
Pipeline (V2 rule, gamma = 1.5, needs neither K nor sigma):  candidates -> Gauss-Newton for k = 1..K+5 -> V2.
Success = K_hat == K and every refined angle within 1 deg of the truth.
Usage:  python e11_ris_compressive.py T        (T = 24, 32, 48 used in the report)
"""
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sparse_doa import CompressiveRIS, imat, imat_path, omp_path, energy, scores, pick_disc, draw_angles

N, GAMMA, TOL = 64, 1.5, 1.0


def run(T, Ks=(4, 7, 10), snrs=(10, 15), runs=60, seed=61):
    model = CompressiveRIS(N=N, T=T)
    rng = np.random.default_rng(seed)
    print(f"N={N}, T={T} (T/N={T/N:.2f}), G={model.G}, gamma={GAMMA}; cells: success% | V2 also shows mean K_hat")
    print(f"{'K':>3} {'SNR':>4} {'gen':5s} {'K known':>8s} {'sigma known':>12s} {'V2 (no K,sigma)':>17s} {'RMSE_ok':>8s}")
    for K in Ks:
        for snr in snrs:
            sig2 = K * N / 10 ** (snr / 10)
            R = {(g, r): ([], []) for g in ("IMAT", "OMP") for r in ("Kk", "disc", "V2")}
            err = {g: [] for g in ("IMAT", "OMP")}
            for _ in range(runs):
                truth = draw_angles(K, rng)
                s = np.exp(2j * np.pi * rng.random(K))
                y = model.eff(np.deg2rad(truth)) @ s + np.sqrt(sig2 / 2) * (
                    rng.standard_normal(T) + 1j * rng.standard_normal(T))
                for g, fn in (("IMAT", imat_path), ("OMP", omp_path)):
                    path = fn(model, y, K + 5)
                    if not path:
                        for r in ("Kk", "disc", "V2"):
                            R[(g, r)][0].append(False)
                            R[(g, r)][1].append(0)
                        continue
                    e = np.array([energy(model, th, y) for th in path])
                    ks = np.arange(1, len(path) + 1)
                    picks = {"Kk": min(K, len(path)), "disc": pick_disc(e, ks, sig2, T),
                             "V2": int(np.argmin(scores(e, ks, T, model.G, GAMMA)["v2"])) + 1}
                    for r, k in picks.items():
                        est = np.sort(np.rad2deg(path[k - 1]))
                        ok = k == K and bool(np.all(np.abs(est - truth) < TOL))
                        R[(g, r)][0].append(ok)
                        R[(g, r)][1].append(k)
                        if r == "V2" and ok:
                            err[g].append(est - truth)
            for g in ("IMAT", "OMP"):
                kk, dd, vv = (100 * np.mean(R[(g, r)][0]) for r in ("Kk", "disc", "V2"))
                kh = np.mean(R[(g, "V2")][1])
                ee = np.concatenate(err[g]) if err[g] else np.array([np.nan])
                print(f"{K:>3} {snr:>4} {g:5s} {kk:8.0f} {dd:12.0f} {vv:10.0f} ({kh:4.1f}) {np.sqrt(np.mean(ee**2)):8.3f}")


def timing(T, K=7, trials=15, snr=15):
    """Candidate-generation cost only (no Gauss-Newton).  Machine dependent; the ratio is what matters."""
    model = CompressiveRIS(N=N, T=T)
    rng = np.random.default_rng(5)
    sig2 = K * N / 10 ** (snr / 10)
    ti = to = 0.0
    for _ in range(trials):
        truth = draw_angles(K, rng)
        s = np.exp(2j * np.pi * rng.random(K))
        y = model.eff(np.deg2rad(truth)) @ s + np.sqrt(sig2 / 2) * (rng.standard_normal(T) + 1j * rng.standard_normal(T))
        t0 = time.perf_counter()
        imat(y, model.A0)
        ti += time.perf_counter() - t0
        t0 = time.perf_counter()
        r, idx = y.copy(), []
        for _ in range(K + 2):
            idx.append(int(np.argmax(np.abs(model.An.conj().T @ r))))
            x, *_ = np.linalg.lstsq(model.A0[:, idx], y, rcond=None)
            r = y - model.A0[:, idx] @ x
        to += time.perf_counter() - t0
    print(f"candidate generation only (no GN), K={K}: IMAT {1e3*ti/trials:.2f} ms  vs  OMP({K+2} it) {1e3*to/trials:.2f} ms")


if __name__ == "__main__":
    T = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    run(T)
    timing(T)
