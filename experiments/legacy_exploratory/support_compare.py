"""
Which support finder is better when followed by the SAME Gauss-Newton refinement?
  IMAT (single run, top-K local maxima) vs OMP (K known).
Same scenario as dl_imat_doa.py. Same data for both methods in every run.
Success = all K estimated grid angles within 4 deg of the true ones.
"""
import numpy as np
import dl_imat_doa as D
from refine_compare import gauss_newton

M, K = D.M, D.K
true_deg, grid_deg = D.true_deg, D.grid_deg
MISS = 20.0                      # penalty (deg) when fewer than K angles are returned


def errs(est_deg, truth):
    est = np.sort(est_deg)
    if len(est) != len(truth):
        return np.full(len(truth), MISS)
    return est - truth


def main(snrs=(0, 5, 10, 15, 20), runs=300, seed=3):
    rng = np.random.default_rng(seed)
    th_grid = np.deg2rad(grid_deg)
    A0 = D.steer(th_grid)
    A_true = D.steer(np.deg2rad(true_deg))
    names = ["IMAT", "OMP", "IMAT+GN", "OMP+GN"]
    print("success = support ok (all K within 4 deg) | RMSE_ok = RMSE on successful runs |"
          " RMSE_all = all runs, 20 deg penalty if fewer than K peaks\n")
    print(f"{'SNR':>4} {'method':8s} {'success%':>9s} {'RMSE_ok':>8s} {'RMSE_all':>9s} {'median':>7s}")
    for snr in snrs:
        sig2 = K / 10 ** (snr / 10)
        E = {n: [] for n in names}
        ok = {n: [] for n in names}
        for _ in range(runs):
            s = np.exp(2j * np.pi * rng.random(K))
            nz = np.sqrt(sig2 / 2) * (rng.standard_normal(M) + 1j * rng.standard_normal(M))
            y = A_true @ s + nz
            supports = {
                "IMAT": D.top_k_peaks(D.imat(y, A0), K),
                "OMP": omp_idx(y, A0),
            }
            for src, idx in supports.items():
                idx = np.asarray(idx)
                g = np.sort(grid_deg[idx])
                e_grid = errs(g, true_deg)
                good = len(idx) == K and np.all(np.abs(e_grid) < 4)
                E[src].append(e_grid)
                ok[src].append(good)
                if len(idx) == K:
                    th, _ = gauss_newton(np.deg2rad(grid_deg[idx]), y)
                    e_ref = errs(np.rad2deg(th), true_deg)
                else:
                    e_ref = np.full(K, MISS)
                E[src + "+GN"].append(e_ref)
                ok[src + "+GN"].append(good)
        for n in names:
            e = np.array(E[n])                   # (runs, K)
            g = np.array(ok[n])
            r_ok = np.sqrt(np.mean(e[g] ** 2)) if g.any() else np.nan
            r_all = np.sqrt(np.mean(e ** 2))
            print(f"{snr:>4} {n:8s} {100*g.mean():9.0f} {r_ok:8.3f} {r_all:9.3f} "
                  f"{np.median(np.abs(e)):7.3f}")
        print()


def omp_idx(y, A):
    r, S = y.copy(), []
    for _ in range(K):
        S.append(int(np.argmax(np.abs(A.conj().T @ r))))
        x, *_ = np.linalg.lstsq(A[:, S], y, rcond=None)
        r = y - A[:, S] @ x
    return np.array(S)


if __name__ == "__main__":
    main()
