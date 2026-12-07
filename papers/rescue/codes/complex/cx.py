"""Go/no-go test: RESCUE (fixed constants) on complex, non-mask sensing models (RIS/SIM-like).
Port of papers/rescue/codes/rescue.py with ONLY these changes: complex-safe inner products (vdot), |x|^2 instead of x^2.
Nothing else (nu, lam, tol, a, sqrt(2 ln N), p) is changed. Pair counting: A or A^H call = 0.5 pair."""
import numpy as np, time


class P:
    """y = A c* + w, explicit m x N matrix A (real or complex). p = m/N as in the paper's threshold constant."""
    def __init__(self, A, c_true, snr_db, rng):
        self.Am = A; self.m, self.N = A.shape; self.p = self.m / self.N
        self.c_true = c_true; self.pairs = 0.0
        y0 = A @ c_true
        if snr_db is None: self.sigma = 0.0; self.y = y0; return
        self.sigma = np.linalg.norm(y0) / np.sqrt(self.m) * 10 ** (-snr_db / 20)   # total variance per sample (paper's definition)
        if np.iscomplexobj(A) or np.iscomplexobj(c_true):
            w = self.sigma * (rng.normal(size=self.m) + 1j * rng.normal(size=self.m)) / np.sqrt(2)
        else:
            w = self.sigma * rng.normal(size=self.m)
        self.y = y0 + w

    def A(self, c): self.pairs += 0.5; return self.Am @ c
    def At(self, r): self.pairs += 0.5; return self.Am.conj().T @ r
    def grad(self, c): r = self.y - self.A(c); return self.At(r), r
    def Fmv(self, idx, v):
        c = np.zeros(self.N, dtype=self.Am.dtype); c[idx] = v
        return self.At(self.A(c))[idx]
    def snr(self, c):
        if not np.isfinite(c).all(): return -np.inf
        e = np.linalg.norm(c - self.c_true)
        return np.inf if e == 0 else 20 * np.log10(np.linalg.norm(self.c_true) / e)


def _re(a, b): return float(np.real(np.vdot(a, b)))


def cg_support(prob, idx, x, r, tol, maxit, bnorm):
    x, r = x.copy(), r.copy(); pd = r.copy(); rz = _re(r, r)
    for _ in range(maxit):
        if np.linalg.norm(r) <= tol * bnorm: break
        Fp = prob.Fmv(idx, pd); den = _re(pd, Fp)
        if den <= 0: break
        a = rz / den; x += a * pd; r -= a * Fp
        rz_new = _re(r, r); pd = r + (rz_new / rz) * pd; rz = rz_new
    return x, r


def rescue_core(prob, nu=1.0, lam=1.0, tol=0.01, ncg=30, xi=1e-3, maxit=150, kick=False, rho=None, robust=False):
    N = prob.N; prob.pairs = 0.0; dt = prob.Am.dtype
    c = np.zeros(N, dtype=dt); S = np.zeros(N, bool); stable, solved, bfull = 0, False, None
    info = dict(stopped=False, diverged=False)
    if rho is not None: nu = np.sqrt(np.log(1.0 / rho) / np.log(N))   # idea 2: sqrt(2 ln N) -> sqrt(2 ln(1/rho)), rho = sparsity ceiling K/N
    kappa = nu * np.sqrt(2 * np.log(N)) * lam * np.sqrt((1 - prob.p) / N)
    for k in range(1, maxit + 1):
        g, r = prob.grad(c); u = c + lam * g
        if not np.isfinite(u).all(): info["diverged"] = True; c = np.full(N, np.nan, dtype=dt); break
        if robust:   # idea 3: threshold from a robust scale of |u| (median; Rayleigh for complex) instead of ||r||
            sc = np.median(np.abs(u)) / (np.sqrt(np.log(2)) if np.iscomplexobj(u) else 0.6745); thr = nu * np.sqrt(2 * np.log(N)) * sc
        else: thr = kappa * np.linalg.norm(r)
        c_new = np.where(np.abs(u) > thr, u, 0.0)
        S_new = c_new != 0
        if kick and not S_new.any():                       # idea 1: empty set -> admit the single largest entry (first OMP step)
            j = int(np.argmax(np.abs(u))); c_new = np.zeros(N, dtype=dt); c_new[j] = u[j]; S_new = c_new != 0
        if (S_new != S).any(): stable, solved = 0, False
        else: stable += 1
        c_prev, c, S = c, c_new.astype(dt), S_new
        idx = np.flatnonzero(S)
        if stable >= 1 and len(idx) and not solved:
            g, _ = prob.grad(c); bS = g[idx]
            if bfull is None: bfull = prob.At(prob.y)
            x, _ = cg_support(prob, idx, c[idx], bS, xi, ncg, np.linalg.norm(bfull[idx]))
            c[idx] = x; solved = True
        if np.linalg.norm(c - c_prev) / (np.linalg.norm(prob.y) / np.sqrt(prob.p)) < tol: info["stopped"] = True; break
        if np.linalg.norm(r) <= 1e-12 * np.linalg.norm(prob.y): break
    info["stop_pairs"] = prob.pairs
    return c, info


def prune(prob, c, a=5.0, tol=1e-9, ncg=80, fmax=60.0):
    N = prob.N; idx = np.flatnonzero(c)
    if len(idx) < 2: return c
    b = prob.At(prob.y); yy = _re(prob.y, prob.y)

    def fit(idx, x):
        bS = b[idx]; r = bS - prob.Fmv(idx, x)
        x, r = cg_support(prob, idx, x, r, tol, ncg, max(np.linalg.norm(bS), 1e-300))
        return x, yy - _re(x, bS) - _re(x, r)

    x, rss = fit(idx, c[idx].copy()); s = len(idx); sig2 = rss / max(prob.m - s, 1)
    drop = (prob.m / N * np.abs(x) ** 2 / sig2 <= a * np.log(N / s)) if sig2 > 0 else np.zeros(s, bool)
    if drop.any() and (~drop).sum() >= 1:
        idx, x = idx[~drop], x[~drop]; x, rss = fit(idx, x)
    while len(idx) > 1:
        thr = a * np.log(N / len(idx)); j = int(np.argmin(np.abs(x))); keep = np.arange(len(idx)) != j
        idx2, x2 = idx[keep], x[keep]; sig2 = rss / max(prob.m - len(idx), 1)
        x2, rss2 = fit(idx2, x2); F = (rss2 - rss) / sig2 if sig2 > 0 else np.inf
        if F > min(thr, fmax): break
        idx, x, rss = idx2, x2, rss2
    out = np.zeros(N, dtype=c.dtype); out[idx] = x
    return out


def rescue(prob, nu=1.0, lam=1.0, tol=0.01, a=5.0, maxit=150, do_prune=True, kick=False, rho=None, robust=False):
    c, info = rescue_core(prob, nu, lam, tol, maxit=maxit, kick=kick, rho=rho, robust=robust)
    info["pairs"] = info["stop_pairs"]
    if do_prune and not info["diverged"] and np.count_nonzero(c) >= 2:
        c = prune(prob, c, a=a); info["pairs"] = prob.pairs
    return c, info


# ---------------- baselines ----------------
def omp(prob, K=None, sigma=None, eta=1.1, kmax=None):
    """OMP. K given: run K steps. sigma given: stop when ||r|| <= eta sigma sqrt(m-s). (oracle side information)"""
    A, y = prob.Am, prob.y; kmax = kmax or prob.m // 2
    S = []; r = y.copy(); x = np.zeros(0, dtype=A.dtype)
    for _ in range(K if K else kmax):
        if sigma is not None and np.linalg.norm(r) <= eta * sigma * np.sqrt(max(prob.m - len(S), 1)): break
        j = int(np.argmax(np.abs(A.conj().T @ r)))
        if j in S: break
        S.append(j); x = np.linalg.lstsq(A[:, S], y, rcond=None)[0]; r = y - A[:, S] @ x
    c = np.zeros(prob.N, dtype=A.dtype); c[S] = x; return c


def sbl(prob, iters=100, gmin=1e-4, sigma2=None):
    """Sparse Bayesian learning (Tipping/MacKay fixed-point updates; faster than plain EM), noise variance learned
    (K-free, sigma-free). Active-set pruning of gamma."""
    A, y = prob.Am, prob.y; m, N = A.shape
    gam = np.ones(N); s2 = sigma2 if sigma2 is not None else 0.1 * np.linalg.norm(y) ** 2 / m; act = np.arange(N)
    for it in range(iters):
        Aa = A[:, act]; Sy = s2 * np.eye(m) + (Aa * gam[act]) @ Aa.conj().T
        mu_a = gam[act] * (Aa.conj().T @ np.linalg.solve(Sy, y))
        B = np.linalg.solve(Sy, Aa); Sdiag = np.maximum(gam[act] - gam[act] ** 2 * np.real(np.einsum("ij,ij->j", Aa.conj(), B)), 0)
        dof = np.clip(1 - Sdiag / gam[act], 1e-12, 1.0)               # well-determinedness (1 - Sigma_jj/gamma_j)
        new = np.abs(mu_a) ** 2 / dof
        res = np.linalg.norm(y - Aa @ mu_a) ** 2
        s2_new = sigma2 if sigma2 is not None else max(res / max(m - dof.sum(), 1.0), 1e-12 * np.linalg.norm(y) ** 2 / m)
        done = np.max(np.abs(new - gam[act])) < 1e-6 * max(new.max(), 1e-30) and abs(s2_new - s2) < 1e-6 * s2
        gam[act] = new; s2 = s2_new
        keep = gam[act] > gmin * gam[act].max()
        if not keep.all(): act = act[keep]
        if done: break
    Aa = A[:, act]; Sy = s2 * np.eye(m) + (Aa * gam[act]) @ Aa.conj().T
    c = np.zeros(N, dtype=A.dtype); c[act] = gam[act] * (Aa.conj().T @ np.linalg.solve(Sy, y)); return c


def oracle_snr(prob):
    idx = np.flatnonzero(prob.c_true); Asub = prob.Am[:, idx]
    x = np.linalg.lstsq(Asub, prob.y, rcond=None)[0]; c = np.zeros(prob.N, dtype=prob.Am.dtype); c[idx] = x
    return prob.snr(c)


# ---------------- idea 4: forward F-test augmentation (dual of prune) ----------------
def forward(prob, c, a=5.0, tol=1e-9, ncg=80, fmax=60.0, smax=None):
    """After the thresholding core stops: repeatedly add the single strongest candidate outside S (argmax |A^H r|, like an OMP step)
    and keep it only if the residual-sum-of-squares drop, in units of sigma_hat^2 (taken from the larger model's own residual),
    exceeds min(a ln(N/s), fmax) -- the same statistic and constants as prune(), applied in the forward direction."""
    N = prob.N; smax = smax or prob.m // 2; b = prob.At(prob.y); yy = _re(prob.y, prob.y)

    def fit(idx, x):
        bS = b[idx]; r = bS - prob.Fmv(idx, x)
        x, r = cg_support(prob, idx, x, r, tol, ncg, max(np.linalg.norm(bS), 1e-300))
        return x, yy - _re(x, bS) - _re(x, r)

    idx = np.flatnonzero(c)
    if len(idx): x, rss = fit(idx, c[idx].copy())
    else: x, rss = np.zeros(0, dtype=c.dtype), yy
    added = 0
    while len(idx) < smax:
        cur = np.zeros(N, dtype=c.dtype); cur[idx] = x
        g = prob.At(prob.y - prob.A(cur)); g[idx] = 0
        j = int(np.argmax(np.abs(g))); idx2 = np.append(idx, j); x2, rss2 = fit(idx2, np.append(x, 0.0).astype(c.dtype))
        sig2 = rss2 / max(prob.m - len(idx2), 1); F = (rss - rss2) / sig2 if sig2 > 0 else np.inf
        if F > min(a * np.log(N / len(idx2)), fmax): idx, x, rss = idx2, x2, rss2; added += 1
        else: break
    out = np.zeros(N, dtype=c.dtype); out[idx] = x; return out, added


def rescue_fwd(prob, a=5.0, **kw):
    c, info = rescue_core(prob, **kw); info["pairs"] = info["stop_pairs"]
    if not info["diverged"]:
        c, added = forward(prob, c, a=a); info["pairs"] = prob.pairs; info["added"] = added
    return c, info


def omp_ftest(prob, a=5.0):
    """Baseline: same forward F-test selection started from the empty set (no K, no sigma, no RESCUE core)."""
    c, added = forward(prob, np.zeros(prob.N, dtype=prob.Am.dtype), a=a); return c


def default_constants(complex_coefficients):
    """(nu, a) used in the experiments: real data keeps nu = 1, a = 5; complex data nu = 1/sqrt2, a = 2.5 (see Sec. VI-H of the paper).
    Only the complex pair was tested here, on on-grid single-vector models."""
    return (2 ** -0.5, 2.5) if complex_coefficients else (1.0, 5.0)
