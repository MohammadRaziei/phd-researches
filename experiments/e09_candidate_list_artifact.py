"""E09  Is IMAT's edge under V2 only a shorter candidate list?  Paths are built once with kmax = 12 (both
generators have the prefix property) and V2 (gamma=1) is applied to prefixes: cap 4/6/8/12 and
"OMP = IMAT length" (OMP prefix cut to the number of candidates IMAT produced, <= 8, in that trial).
Same scenario as E08.  Cell = success% (mean K_hat).
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sparse_doa import FullArray, imat_path, omp_path, energy, scores

M, K = 25, 3
CAPS = (4, 6, 8, 12)


def run(sep, snrs=(10, 15), runs=200, seed=41):
    truth = np.array([-12.5, 40.0, 40.0 + sep])
    tol = min(4.0, sep / 2)
    model = FullArray(M, step_deg=2.0)
    At = model.eff(np.deg2rad(truth))
    rng = np.random.default_rng(seed)
    cols = [f"cap {c}" for c in CAPS] + ["OMP=IMAT len"]
    print(f"\n=== separation {sep} deg ===")
    print(f"{'SNR':>4} {'gen':5s} " + " ".join(f"{c:>13s}" for c in cols) + f" {'IMAT #cand':>11s}")
    for snr in snrs:
        sig2 = K / 10 ** (snr / 10)
        acc = {(g, c): ([], []) for g in ("IMAT", "OMP") for c in cols}
        ncand = []
        for _ in range(runs):
            s = np.exp(2j * np.pi * rng.random(K))
            y = At @ s + np.sqrt(sig2 / 2) * (rng.standard_normal(M) + 1j * rng.standard_normal(M))
            P = {"IMAT": imat_path(model, y, 12), "OMP": omp_path(model, y, 12)}
            ncand.append(len(P["IMAT"]))
            for g in ("IMAT", "OMP"):
                path = P[g]
                if not path:
                    for c in cols:
                        acc[(g, c)][0].append(False)
                        acc[(g, c)][1].append(0)
                    continue
                e = np.array([energy(model, th, y) for th in path])
                ks = np.arange(1, len(path) + 1)
                v2 = scores(e, ks, M, model.G, gamma=1.0)["v2"]
                lens = {f"cap {c}": min(c, len(path)) for c in CAPS}
                lens["OMP=IMAT len"] = (min(len(P["IMAT"]), 8) if g == "OMP" else min(8, len(path)))
                for c, L in lens.items():
                    k = int(np.argmin(v2[:max(L, 1)])) + 1
                    est = np.sort(np.rad2deg(path[k - 1]))
                    acc[(g, c)][0].append(k == K and bool(np.all(np.abs(est - truth) < tol)))
                    acc[(g, c)][1].append(k)
        for g in ("IMAT", "OMP"):
            cells = [f"{100*np.mean(acc[(g, c)][0]):4.0f} ({np.mean(acc[(g, c)][1]):.2f})" for c in cols]
            extra = f"{np.mean(ncand):11.1f}" if g == "IMAT" else ""
            print(f"{snr:>4} {g:5s} " + " ".join(f"{c:>13s}" for c in cells) + f" {extra:>11s}")


if __name__ == "__main__":
    for sep in (6, 4, 3):
        run(sep)
