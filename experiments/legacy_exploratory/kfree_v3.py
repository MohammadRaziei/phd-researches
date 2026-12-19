"""
Sigma-free model order with Extended BIC (Chen & Chen):
    EBIC_k = 2M ln(e_k/M) + 3k ln(2M) + 2*gamma*ln C(G, k)
The last term charges for choosing each atom as the best of G grid points.
Same data/seed as kfree_v2.py (identical y in every trial), so the rows are comparable.
"""
import numpy as np
from math import lgamma
import dl_imat_doa as D
from kfree_v2 import (M, K, true_deg, grid_deg, th_grid, imat_seq_path, omp_seq_path,
                      pick_disc, pick_bic)

G = len(grid_deg)


def lnC(n, k):
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)


def pick_ebic(path, gamma):
    sc = [2 * M * np.log(max(e, 1e-12) / M) + 3 * k * np.log(2 * M) + 2 * gamma * lnC(G, k)
          for k, (th, e) in enumerate(path, 1)]
    return int(np.argmin(sc)) + 1


RULES = {
    "disc(sigma known)": lambda p, s: pick_disc(p, s),
    "BIC": lambda p, s: pick_bic(p),
    "EBIC g=0.5": lambda p, s: pick_ebic(p, 0.5),
    "EBIC g=1.0": lambda p, s: pick_ebic(p, 1.0),
}


def main(snrs=(0, 5, 10, 15, 20), runs=300, seed=7):
    rng = np.random.default_rng(seed)
    A0 = D.steer(th_grid)
    A_true = D.steer(np.deg2rad(true_deg))
    print(f"{'SNR':>4} {'generator':9s} {'rule':18s} {'K_hat=K%':>9s} {'success%':>9s} "
          f"{'mean K_hat':>11s} {'RMSE_ok':>8s} {'sig_hat/sig':>12s}")
    for snr in snrs:
        sig2 = K / 10 ** (snr / 10)
        st = {}
        for g in ("IMAT-seq", "OMP-seq"):
            for r in RULES:
                st[(g, r)] = dict(kh=[], ok=[], err=[], sr=[])
        for _ in range(runs):
            s = np.exp(2j * np.pi * rng.random(K))
            nz = np.sqrt(sig2 / 2) * (rng.standard_normal(M) + 1j * rng.standard_normal(M))
            y = A_true @ s + nz
            paths = {"IMAT-seq": imat_seq_path(y, A0), "OMP-seq": omp_seq_path(y, A0)}
            for g, path in paths.items():
                if not path:
                    continue
                for r, rule in RULES.items():
                    k = min(rule(path, np.sqrt(sig2)), len(path))
                    th, e = path[k - 1]
                    d = st[(g, r)]
                    d["kh"].append(k)
                    good = False
                    if k == K:
                        est = np.sort(np.rad2deg(th))
                        good = bool(np.all(np.abs(est - true_deg) < 4))
                        if good:
                            d["err"].append(est - true_deg)
                    d["ok"].append(good)
                    d["sr"].append(np.sqrt(e / max(M - 1.5 * k, 1.0) / sig2))
        for (g, r), d in st.items():
            kh = np.array(d["kh"])
            e = np.concatenate(d["err"]) if d["err"] else np.array([np.nan])
            sr = "" if r.startswith("disc") else f"{np.mean(d['sr']):12.2f}"
            print(f"{snr:>4} {g:9s} {r:18s} {100*np.mean(kh == K):9.0f} {100*np.mean(d['ok']):9.0f} "
                  f"{kh.mean():11.2f} {np.sqrt(np.mean(e**2)):8.3f} {sr:>12s}")
        print()


if __name__ == "__main__":
    main()
