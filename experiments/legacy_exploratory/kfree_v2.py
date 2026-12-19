"""
K-free comparison, v2.  Stopping rules are evaluated AFTER Gauss-Newton refinement, so the
on-grid model mismatch no longer fakes extra targets.  Neither algorithm is told K.

Candidate generators (path k = 1..KMAX, every candidate set is refined by GN):
  IMAT-seq : one IMAT run (85 it, decaying threshold); candidates = local maxima of |s|
             ordered by amplitude; k-th model = top-k peaks.
  OMP-seq  : greedy; next atom = best grid correlation with the current refined residual.

Model-order rules (applied to e_k = residual energy of the refined k-atom fit):
  disc(sigma known): first k with e_k <= sigma^2 (d + 2.5 sqrt d), d = M - 1.5k
                     (3 real parameters per atom: complex amplitude + angle)
  BIC (sigma-free) : argmin_k  2M ln(e_k/M) + 3k ln(2M);  sigma_hat^2 = e_k*/(M-1.5k*)

Success = K_hat == K and all refined angles within 4 deg of the truth.
"""
import numpy as np
import dl_imat_doa as D

M, K, m = D.M, D.K, D.m
true_deg, grid_deg = D.true_deg, D.grid_deg
th_grid = np.deg2rad(grid_deg)
KMAX = 8


def energy(th, y):
    A = D.steer(th)
    x, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ x
    return np.vdot(r, r).real


def gn_k(th0, y, iters=12, tol=1e-6):
    th = np.array(th0, float)
    k = len(th)
    I = np.eye(k)
    for _ in range(iters):
        A = D.steer(th)
        x, *_ = np.linalg.lstsq(A, y, rcond=None)
        r = y - A @ x
        Dm = (-1j * np.pi * np.outer(m, np.cos(th)) * A) * x[None, :]
        PD = Dm - A @ np.linalg.lstsq(A, Dm, rcond=None)[0]
        H = np.real(Dm.conj().T @ PD)
        b = np.real(Dm.conj().T @ r)
        step = np.linalg.solve(H + 1e-6 * (np.trace(H) / k + 1e-12) * I, b)
        step = np.clip(step, -np.deg2rad(2), np.deg2rad(2))
        c0, t = energy(th, y), 1.0
        for _ in range(5):                      # backtracking
            if energy(th + t * step, y) <= c0:
                break
            t *= 0.5
        th = th + t * step
        if np.max(np.abs(t * step)) < tol:
            break
    return th


def peaks_all(s):
    a = np.abs(s)
    ap = np.r_[0, a, 0]
    loc = (a > ap[:-2]) & (a >= ap[2:]) & (a > 0)
    idx = np.where(loc)[0]
    return idx[np.argsort(a[idx])[::-1]]


def imat_seq_path(y, A0):
    pk = peaks_all(D.imat(y, A0))[:KMAX]
    out = []
    for k in range(1, len(pk) + 1):
        th = gn_k(th_grid[pk[:k]], y)
        out.append((th, energy(th, y)))
    return out


def omp_seq_path(y, A0):
    ths, r, out = np.array([]), y.copy(), []
    for _ in range(KMAX):
        j = int(np.argmax(np.abs(A0.conj().T @ r)))
        ths = gn_k(np.append(ths, th_grid[j]), y)
        out.append((ths.copy(), energy(ths, y)))
        A = D.steer(ths)
        x, *_ = np.linalg.lstsq(A, y, rcond=None)
        r = y - A @ x
    return out


def pick_disc(path, sig):
    for k, (th, e) in enumerate(path, 1):
        d = max(M - 1.5 * k, 1.0)
        if e <= sig ** 2 * (d + 2.5 * np.sqrt(d)):
            return k
    return len(path)


def pick_bic(path):
    sc = [2 * M * np.log(max(e, 1e-12) / M) + 3 * k * np.log(2 * M)
          for k, (th, e) in enumerate(path, 1)]
    return int(np.argmin(sc)) + 1


def main(snrs=(0, 5, 10, 15, 20), runs=300, seed=7):
    rng = np.random.default_rng(seed)
    A0 = D.steer(th_grid)
    A_true = D.steer(np.deg2rad(true_deg))
    rows = ["IMAT-seq disc(sigma)", "OMP-seq  disc(sigma)", "IMAT-seq BIC", "OMP-seq  BIC"]
    print(f"{'SNR':>4} {'method':22s} {'K_hat=K%':>9s} {'success%':>9s} {'mean K_hat':>11s} {'RMSE_ok':>8s}")
    for snr in snrs:
        sig2 = K / 10 ** (snr / 10)
        st = {r: dict(kh=[], ok=[], err=[]) for r in rows}
        sratio = {"IMAT-seq BIC": [], "OMP-seq  BIC": []}
        for _ in range(runs):
            s = np.exp(2j * np.pi * rng.random(K))
            nz = np.sqrt(sig2 / 2) * (rng.standard_normal(M) + 1j * rng.standard_normal(M))
            y = A_true @ s + nz
            paths = {"IMAT-seq": imat_seq_path(y, A0), "OMP-seq ": omp_seq_path(y, A0)}
            for g, path in paths.items():
                if not path:
                    continue
                for rule in ("disc", "BIC"):
                    name = {("IMAT-seq", "disc"): rows[0], ("OMP-seq ", "disc"): rows[1],
                            ("IMAT-seq", "BIC"): rows[2], ("OMP-seq ", "BIC"): rows[3]}[(g, rule)]
                    k = pick_disc(path, np.sqrt(sig2)) if rule == "disc" else pick_bic(path)
                    th, e = path[min(k, len(path)) - 1]
                    st[name]["kh"].append(k)
                    good = False
                    if k == K:
                        est = np.sort(np.rad2deg(th))
                        good = bool(np.all(np.abs(est - true_deg) < 4))
                        if good:
                            st[name]["err"].append(est - true_deg)
                    st[name]["ok"].append(good)
                    if rule == "BIC":
                        sratio[name].append(np.sqrt(e / max(M - 1.5 * k, 1.0) / sig2))
        for name in rows:
            kh = np.array(st[name]["kh"])
            e = np.concatenate(st[name]["err"]) if st[name]["err"] else np.array([np.nan])
            print(f"{snr:>4} {name:22s} {100*np.mean(kh == K):9.0f} {100*np.mean(st[name]['ok']):9.0f} "
                  f"{kh.mean():11.2f} {np.sqrt(np.mean(e**2)):8.3f}")
        print("     sigma_hat/sigma (BIC):  " +
              "   ".join(f"{k.split()[0]} {np.mean(v):.2f}" for k, v in sratio.items()) + "\n")


if __name__ == "__main__":
    main()
