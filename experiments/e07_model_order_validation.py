"""E07  Model-order rules, K and sigma unknown (array, single snapshot).

Candidates (IMAT-seq / OMP-seq) are refined with Gauss-Newton for k = 1..K+5, then k is chosen by
  disc : discrepancy rule with the TRUE noise variance (reference, "sigma known")
  BIC, EBIC (gamma = 1), V1, V2 (gamma = 1)   -- sigma-free, see sparse_doa/order.py
Configs A-E are used to compare the rules; F is a held-out config (python e07_... F, seed 23).
Cell = success% (mean K_hat).  Success = K_hat == K and all refined angles within 4 deg of the truth.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sparse_doa import FullArray, imat_path, omp_path, energy, scores, pick_disc

CONFIGS = {
    "A: M=25 K=3 G=90 (new seed)": dict(M=25, K=3, step=2.0, ang=[-12.5, 43.85, 76.8]),
    "B: M=16 K=3 G=90":            dict(M=16, K=3, step=2.0, ang=[-12.5, 43.85, 76.8]),
    "C: M=32 K=5 G=180":           dict(M=32, K=5, step=1.0, ang=[-60.3, -25.7, 8.2, 40.9, 71.6]),
    "D: M=25 K=3 G=45 (coarse)":   dict(M=25, K=3, step=4.0, ang=[-12.5, 43.85, 76.8]),
    "E: M=25 K=3 close pair (8 deg)": dict(M=25, K=3, step=2.0, ang=[-12.5, 40.0, 48.0]),
}
HELD_OUT = {"F: M=20 K=4 G=90 (held-out)": dict(M=20, K=4, step=2.0, ang=[-55.2, -20.4, 17.3, 62.9])}
RULES = ("disc", "BIC", "EBIC", "V1", "V2")


def run(name, cfg, snrs=(5, 10, 15), runs=200, seed=11):
    M, K = cfg["M"], cfg["K"]
    truth = np.array(cfg["ang"])
    model = FullArray(M, step_deg=cfg["step"])
    At = model.eff(np.deg2rad(truth))
    rng = np.random.default_rng(seed)
    print(f"\n=== {name} ===")
    print(f"{'SNR':>4} {'gen':5s} " + " ".join(f"{r:>13s}" for r in RULES))
    for snr in snrs:
        sig2 = K / 10 ** (snr / 10)
        res = {(g, r): ([], []) for g in ("IMAT", "OMP") for r in RULES}
        for _ in range(runs):
            s = np.exp(2j * np.pi * rng.random(K))
            y = At @ s + np.sqrt(sig2 / 2) * (rng.standard_normal(M) + 1j * rng.standard_normal(M))
            for g, fn in (("IMAT", imat_path), ("OMP", omp_path)):
                path = fn(model, y, K + 5)
                if not path:
                    continue
                e = np.array([energy(model, th, y) for th in path])
                ks = np.arange(1, len(path) + 1)
                sc = scores(e, ks, M, model.G, gamma=1.0)
                picks = {"disc": pick_disc(e, ks, sig2, M), "BIC": int(np.argmin(sc["bic"])) + 1,
                         "EBIC": int(np.argmin(sc["ebic"])) + 1, "V1": int(np.argmin(sc["v1"])) + 1,
                         "V2": int(np.argmin(sc["v2"])) + 1}
                for r, k in picks.items():
                    ok = k == K and bool(np.all(np.abs(np.sort(np.rad2deg(path[k - 1])) - truth) < 4))
                    res[(g, r)][0].append(ok)
                    res[(g, r)][1].append(k)
        for g in ("IMAT", "OMP"):
            cells = [f"{100*np.mean(res[(g, r)][0]):4.0f} ({np.mean(res[(g, r)][1]):.2f})" for r in RULES]
            print(f"{snr:>4} {g:5s} " + " ".join(f"{c:>13s}" for c in cells))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "F":
        for n, c in HELD_OUT.items():
            run(n, c, seed=23)
    else:
        for n, c in CONFIGS.items():
            run(n, c)
