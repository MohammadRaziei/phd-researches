"""
K-free comparison (neither algorithm is told K).
  * sigma_hat  : median(|A^H y|) / sqrt(M ln 2)   (noise-only Rayleigh median; leakage makes it
                 slightly conservative at high SNR).  'sigma known' rows use the true sigma.
  * IMAT-kf    : IMAT with decaying threshold; after every iteration the candidate peaks
                 (local maxima of |s|) are LS-fitted and we STOP at the first iteration whose
                 residual energy <= eta*(M-k)*sigma^2 (discrepancy principle). K_hat = #peaks.
  * OMP-kf     : greedy OMP with the same stopping rule.
  * Gauss-Newton refinement is applied only when K_hat == K (the refiner is written for K atoms).
Success = K_hat == K and all grid angles within 4 deg of the truth.
"""
import numpy as np
import dl_imat_doa as D
from refine_compare import gauss_newton

M, K = D.M, D.K
true_deg, grid_deg = D.true_deg, D.grid_deg
KMAX = M // 3
ETA = 1.5


def peaks_all(s):
    a = np.abs(s)
    ap = np.r_[0, a, 0]
    loc = (a > ap[:-2]) & (a >= ap[2:]) & (a > 0)
    idx = np.where(loc)[0]
    return idx[np.argsort(a[idx])[::-1]]


def ls_energy(y, A, idx):
    if len(idx) == 0:
        return np.vdot(y, y).real
    x, *_ = np.linalg.lstsq(A[:, idx], y, rcond=None)
    r = y - A[:, idx] @ x
    return np.vdot(r, r).real


def sigma_hat(y, A):
    return np.median(np.abs(A.conj().T @ y)) / np.sqrt(M * np.log(2))


def imat_kfree(y, A, sig, iters=85, alpha=0.05):
    lam = 1.0 / np.linalg.norm(A, 2) ** 2
    s = np.zeros(A.shape[1], complex)
    tau0 = np.abs(lam * (A.conj().T @ y)).max()
    idx = np.array([], int)
    for k in range(iters):
        z = s + lam * (A.conj().T @ (y - A @ s))
        z[np.abs(z) < tau0 * np.exp(-alpha * k)] = 0
        s = z
        idx = peaks_all(s)[:KMAX]
        if len(idx) and ls_energy(y, A, idx) <= ETA * (M - len(idx)) * sig ** 2:
            return idx
    return idx


def omp_kfree(y, A, sig):
    S, r = [], y.copy()
    for _ in range(KMAX):
        S.append(int(np.argmax(np.abs(A.conj().T @ r))))
        if ls_energy(y, A, S) <= ETA * (M - len(S)) * sig ** 2:
            break
        x, *_ = np.linalg.lstsq(A[:, S], y, rcond=None)
        r = y - A[:, S] @ x
    return np.array(S)


def main(snrs=(0, 5, 10, 15, 20), runs=300, seed=5):
    rng = np.random.default_rng(seed)
    th_grid = np.deg2rad(grid_deg)
    A0 = D.steer(th_grid)
    A_true = D.steer(np.deg2rad(true_deg))
    rows = ["IMAT-kf (sigma_hat)", "OMP-kf  (sigma_hat)", "IMAT-kf (sigma known)", "OMP-kf  (sigma known)"]
    print(f"{'SNR':>4} {'method':23s} {'K_hat=K%':>9s} {'success%':>9s} {'mean K_hat':>11s} {'RMSE_ok(GN)':>12s}")
    for snr in snrs:
        sig2 = K / 10 ** (snr / 10)
        st = {r: dict(kh=[], ok=[], err=[]) for r in rows}
        ratio = []
        for _ in range(runs):
            s = np.exp(2j * np.pi * rng.random(K))
            nz = np.sqrt(sig2 / 2) * (rng.standard_normal(M) + 1j * rng.standard_normal(M))
            y = A_true @ s + nz
            sh = sigma_hat(y, A0)
            ratio.append(sh / np.sqrt(sig2))
            runs_cfg = {
                rows[0]: imat_kfree(y, A0, sh), rows[1]: omp_kfree(y, A0, sh),
                rows[2]: imat_kfree(y, A0, np.sqrt(sig2)), rows[3]: omp_kfree(y, A0, np.sqrt(sig2)),
            }
            for name, idx in runs_cfg.items():
                idx = np.asarray(idx, int)
                st[name]["kh"].append(len(idx))
                good = False
                if len(idx) == K:
                    g = np.sort(grid_deg[idx])
                    good = bool(np.all(np.abs(g - true_deg) < 4))
                    if good:
                        th, _ = gauss_newton(np.deg2rad(np.sort(grid_deg[idx])), y)
                        st[name]["err"].append(np.sort(np.rad2deg(th)) - true_deg)
                st[name]["ok"].append(good)
        for name in rows:
            kh = np.array(st[name]["kh"])
            e = np.concatenate(st[name]["err"]) if st[name]["err"] else np.array([np.nan])
            print(f"{snr:>4} {name:23s} {100*np.mean(kh == K):9.0f} {100*np.mean(st[name]['ok']):9.0f} "
                  f"{kh.mean():11.2f} {np.sqrt(np.mean(e**2)):12.3f}")
        print(f"     (mean sigma_hat / sigma = {np.mean(ratio):.2f})\n")


if __name__ == "__main__":
    main()
