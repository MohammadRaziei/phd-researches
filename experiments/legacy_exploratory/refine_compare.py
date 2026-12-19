"""
Same scenario as dl_imat_doa.py. IMAT runs ONCE for the support; then different
solvers refine the K active angles by minimising the variable-projection cost
    f(theta) = || P_perp(theta) y ||^2 .
Exact gradient: g = -2 Re(D^H r),  D_k = (da_k/dtheta_k) x_k,  r = P_perp y.
"""
import time
import numpy as np
from scipy.optimize import minimize
import dl_imat_doa as D

M, K, m = D.M, D.K, D.m
true_deg = D.true_deg
grid_deg = D.grid_deg
I = np.eye(K)


def parts(th, y):
    A = D.steer(th)
    x, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ x
    dA = -1j * np.pi * np.outer(m, np.cos(th)) * A
    return A, x, r, dA * x[None, :]


def cost(th, y):
    A = D.steer(th)
    x, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ x
    return np.vdot(r, r).real


def gn_system(th, y):
    A, x, r, Dm = parts(th, y)
    PD = Dm - A @ np.linalg.lstsq(A, Dm, rcond=None)[0]
    return np.real(Dm.conj().T @ PD), np.real(Dm.conj().T @ r)   # H, b ; step = H^-1 b


def pn_diag(th0, y, iters=20, mu0=0.5):
    th = th0.copy()
    for _ in range(iters):
        A, x, r, Dm = parts(th, y)
        g = -2 * np.real(np.sum(np.conj(r)[:, None] * Dm, axis=0))
        H = 2 * np.sum(np.abs(Dm) ** 2, axis=0) + 1e-12
        th = th - mu0 * g / H
    return th, iters


def gauss_newton(th0, y, iters=10, tol=1e-6):
    th = th0.copy()
    for it in range(iters):
        H, b = gn_system(th, y)
        step = np.linalg.solve(H + 1e-12 * I, b)
        th = th + step
        if np.max(np.abs(step)) < tol:
            return th, it + 1
    return th, iters


def lm(th0, y, iters=15, lam=1e-2, tol=1e-6):
    th, c, nit = th0.copy(), cost(th0, y), 0
    for _ in range(iters):
        nit += 1
        H, b = gn_system(th, y)
        while True:
            step = np.linalg.solve(H + lam * np.diag(np.diag(H)) + 1e-12 * I, b)
            c_new = cost(th + step, y)
            if c_new < c:
                th, c, lam = th + step, c_new, max(lam / 3, 1e-9)
                break
            lam *= 4
            if lam > 1e6:
                return th, nit
        if np.max(np.abs(step)) < tol:
            break
    return th, nit


def bfgs(th0, y):
    def jac(t):
        _, _, r, Dm = parts(t, y)
        return -2 * np.real(Dm.conj().T @ r)
    res = minimize(lambda t: cost(t, y), th0, jac=jac, method="BFGS")
    return res.x, res.nit


METHODS = {"diag-PN": pn_diag, "GN": gauss_newton, "LM": lm, "BFGS": bfgs}


def main(snrs=(5, 10, 15, 20), runs=150, seed=1):
    rng = np.random.default_rng(seed)
    th_grid = np.deg2rad(grid_deg)
    A0 = D.steer(th_grid)
    A_true = D.steer(np.deg2rad(true_deg))
    names = ["IMAT(grid)", "DL-IMAT x20", *METHODS]
    print("RMSE over runs whose support is correct (all K peaks within 4 deg), deg;"
          " refine time ms; avg iterations")
    for snr in snrs:
        sig2 = K / 10 ** (snr / 10)
        err = {n: [] for n in names}
        tms = {n: [] for n in names}
        its = {n: [] for n in METHODS}
        ok = 0
        for _ in range(runs):
            s = np.exp(2j * np.pi * rng.random(K))
            nz = np.sqrt(sig2 / 2) * (rng.standard_normal(M) + 1j * rng.standard_normal(M))
            y = A_true @ s + nz
            idx = D.top_k_peaks(D.imat(y, A0), K)
            idx = idx[np.argsort(grid_deg[idx])]
            good = len(idx) == K and np.all(np.abs(grid_deg[idx] - true_deg) < 4)
            t0 = time.perf_counter()
            dl = D.dl_imat(y, th_grid, K)
            t_dl = (time.perf_counter() - t0) * 1e3
            if not good:
                continue
            ok += 1
            err["IMAT(grid)"].append(grid_deg[idx] - true_deg)
            tms["IMAT(grid)"].append(0.0)
            if len(dl) == K:
                err["DL-IMAT x20"].append(dl - true_deg)
                tms["DL-IMAT x20"].append(t_dl)
            th0 = np.deg2rad(grid_deg[idx])
            for n, f in METHODS.items():
                t0 = time.perf_counter()
                th, nit = f(th0, y)
                tms[n].append((time.perf_counter() - t0) * 1e3)
                its[n].append(nit)
                err[n].append(np.sort(np.rad2deg(th)) - true_deg)
        print(f"\nSNR {snr} dB  | support ok: {100*ok/runs:.0f}%")
        for n in names:
            e = np.concatenate(err[n]) if err[n] else np.array([np.nan])
            it = f"{np.mean(its[n]):5.1f} it" if n in its else "       "
            print(f"  {n:12s} RMSE {np.sqrt(np.mean(e**2)):6.3f}  "
                  f"med {np.median(np.abs(e)):6.3f}  {np.mean(tms[n]):7.2f} ms  {it}")


if __name__ == "__main__":
    main()
