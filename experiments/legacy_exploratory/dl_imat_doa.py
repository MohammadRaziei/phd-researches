"""
DL-IMAT (IMAT + dictionary/angle learning) vs IMAT vs OMP, single-snapshot DOA.
Scenario follows Zamani-Zayyani-Marvasti (IEEE Commun. Lett. 2016):
  M=25 ULA (d=lambda/2), K=3, DOAs = -12.5, 43.85, 76.8 deg, grid step 2 deg.
Differences from the paper (on purpose):
  * single snapshot (no averaging over 5 snapshots)
  * IMAT threshold is relative to the first correlation peak (no hand-set T0)
  * angle update only for the K active atoms, Gauss-Newton-style normalised step
    (instead of plain steepest descent with mu=1e-5 on all atoms)
"""
import numpy as np

rng = np.random.default_rng(0)
M, K = 25, 3
true_deg = np.array([-12.5, 43.85, 76.8])
grid_deg = np.arange(-90, 90, 2.0)          # 90 bins
m = np.arange(M)


def steer(th):                               # th [rad] -> (M, len(th))
    return np.exp(-1j * np.pi * np.outer(m, np.sin(th)))


def imat(y, A, iters=85, alpha=0.05):
    lam = 1.0 / np.linalg.norm(A, 2) ** 2
    s = np.zeros(A.shape[1], complex)
    tau0 = np.abs(lam * (A.conj().T @ y)).max()
    for k in range(iters):
        z = s + lam * (A.conj().T @ (y - A @ s))
        z[np.abs(z) < tau0 * np.exp(-alpha * k)] = 0
        s = z
    return s


def top_k_peaks(s, K):
    a = np.abs(s)
    ap = np.r_[0, a, 0]
    loc = (a > ap[:-2]) & (a >= ap[2:]) & (a > 0)
    idx = np.where(loc)[0]
    return idx[np.argsort(a[idx])[::-1][:K]]


def omp(y, A, K):
    r, S = y.copy(), []
    for _ in range(K):
        S.append(int(np.argmax(np.abs(A.conj().T @ r))))
        x, *_ = np.linalg.lstsq(A[:, S], y, rcond=None)
        r = y - A[:, S] @ x
    return np.array(S)


def dl_imat(y, th0, K, dl_iters=20, mu0=0.5):
    th = th0.copy()
    act = np.array([], int)
    for _ in range(dl_iters):
        A = steer(th)
        s = imat(y, A)
        act = top_k_peaks(s, K)
        if len(act) == 0:
            break
        # LS re-fit of amplitudes on the active atoms (removes IMAT leakage/bias)
        xa, *_ = np.linalg.lstsq(A[:, act], y, rcond=None)
        e = A[:, act] @ xa - y
        for j, l in enumerate(act):
            da = -1j * np.pi * m * np.cos(th[l]) * A[:, l]     # dA/dtheta
            g = 2 * np.real(np.vdot(e, da * xa[j]))
            H = 2 * np.abs(xa[j]) ** 2 * np.linalg.norm(da) ** 2 + 1e-12
            th[l] -= mu0 * g / H
    return np.sort(np.rad2deg(th[act]))


def score(est_deg, truth, miss=20.0):
    est = np.sort(est_deg)
    err = np.full(len(truth), miss)
    n = min(len(est), len(truth))
    if n == len(truth):
        err = est - truth
    return np.abs(err)


def run(snrs=(0, 5, 10, 15, 20), runs=200):
    th_grid = np.deg2rad(grid_deg)
    A0 = steer(th_grid)
    A_true = steer(np.deg2rad(true_deg))
    snap = np.array([grid_deg[np.argmin(np.abs(grid_deg - t))] for t in true_deg])
    floor = np.sqrt(np.mean((snap - true_deg) ** 2))
    print(f"grid-snap floor (RMSE of nearest grid point): {floor:.3f} deg\n")
    print(f"{'SNR':>4} | {'OMP':>14} | {'IMAT':>14} | {'DL-IMAT':>14}   (RMSE / median abs err, deg)")
    for snr in snrs:
        sig2 = K / 10 ** (snr / 10)
        res = {"OMP": [], "IMAT": [], "DL": []}
        for _ in range(runs):
            s = np.exp(2j * np.pi * rng.random(K))
            n = np.sqrt(sig2 / 2) * (rng.standard_normal(M) + 1j * rng.standard_normal(M))
            y = A_true @ s + n
            res["OMP"].append(score(grid_deg[np.sort(omp(y, A0, K))], true_deg))
            idx = top_k_peaks(imat(y, A0), K)
            res["IMAT"].append(score(grid_deg[idx], true_deg))
            res["DL"].append(score(dl_imat(y, th_grid, K), true_deg))
        out = []
        for k in ("OMP", "IMAT", "DL"):
            e = np.concatenate(res[k])
            out.append(f"{np.sqrt(np.mean(e**2)):6.2f}/{np.median(e):5.2f}")
        print(f"{snr:>4} | {out[0]:>14} | {out[1]:>14} | {out[2]:>14}")


if __name__ == "__main__":
    run()
