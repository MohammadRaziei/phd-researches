"""
Support-aware polynomial acceleration of IMAT  (implementation of the proposal).

Conventions (all work is done in the transform (coefficient) domain):
    A  = M Psi D      measurement operator acting on coefficients c   (A c = mask * idct(d*c))
    At = D Psi^T      its transpose                                    (At r = d * dct(r))
    g  = At( w * (y - A c) )   data direction (w = sample weights, 1 if unweighted)
    F_S = A_S^T W A_S          support-restricted frame operator
COST UNIT: one "transform pair" = one idct + one dct.  Every call of A or At adds 0.5,
so one gradient or one F_S mat-vec costs exactly 1 pair. Lanczos / CG mat-vecs are counted.

Methods   : 'plain' (M0), 'cheb' (M1), 'cg' (M2)       -> run()
            event-driven threshold + inner CG (M5)      -> run_m5()
M3 (size-rule lam), M4 (pre = diagonal preconditioner, weights) are options of run().
Schedules : 'exp' (T1), 'residual' (T2), 'growth' (T3), 'mad' (T5, RESCUE-MAD);  T4 is run_m5().
T5 replaces the residual norm of T2 by a median (MAD) scale of the off-support entries of g, see mad_scale().
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.fft import dct, idct
from bases import get_basis


# --------------------------------------------------------------------------- problem
class Problem:
    def __init__(self, c_true, mask, d=None, weights=None, noise_snr_db=None, rng=None, basis="dct"):
        N = len(c_true); self.basis = basis; self._syn, self._ana = get_basis(basis, N)
        self.N, self.c_true = N, np.asarray(c_true, float)
        self.mask = np.asarray(mask, bool)
        self.m = int(self.mask.sum()); self.p = self.m / N
        self.d = np.ones(N) if d is None else np.asarray(d, float)
        self.w = np.ones(N) if weights is None else np.asarray(weights, float)
        self.pairs = 0.0
        y = self.mask * self._syn(self.d * self.c_true)
        self.sigma = 0.0
        if noise_snr_db is not None:
            self.sigma = np.linalg.norm(y) / np.sqrt(self.m) * 10 ** (-noise_snr_db / 20)
            y = y + self.mask * (rng or np.random.default_rng()).normal(0, self.sigma, N)
        self.y = y
        # E[A^T W A] ~ p*mean(w on mask)*I  -> natural step scale for off-support tests
        self.scale = 1.0 / (self.p * self.w[self.mask].mean())

    # -- operators (each call = half a transform pair)
    def A(self, c):
        self.pairs += 0.5
        return self.mask * self._syn(self.d * c)

    def At(self, r):
        self.pairs += 0.5
        return self.d * self._ana(self.mask * r)

    def grad(self, c):
        r = self.y - self.A(c)
        return self.At(self.w * r), r

    def Fmv(self, idx, v):
        """F_S v for S = idx (index array); 1 pair."""
        c = np.zeros(self.N); c[idx] = v
        return self.At(self.w * self.A(c))[idx]

    def snr(self, c):
        e = np.linalg.norm(c - self.c_true)
        return np.inf if e == 0 else 20 * np.log10(np.linalg.norm(self.c_true) / e)


def make_problem(N=1024, K=30, p=0.3, amp="flat", q=1.0, support="random", cutoff=None,
                 mask_kind="bernoulli", burst=8, noise_snr_db=None, weighted=False, seed=0, basis="dct"):
    """amp: 'flat' (|c| in [1,2]) | 'geom' (separated magnitudes 0.85^i) | 'powerlaw' (|c_(i)| ~ i^-q, compressible).
    support: 'random' | 'lowpass' (first coefficients).  cutoff: low-pass filter H (fraction of N) or None."""
    rng = np.random.default_rng(seed)
    c = np.zeros(N)
    if amp == "powerlaw":
        pos = rng.permutation(N) if support == "random" else np.arange(N)
        c[pos] = rng.choice([-1, 1], N) * np.arange(1, N + 1) ** (-q)
    else:
        pool = N if cutoff is None else int(cutoff * N)          # with a filter the support must lie in the passband
        idx = rng.choice(pool, K, replace=False) if support == "random" else np.arange(K)
        mag = rng.uniform(1, 2, K) if amp == "flat" else 0.85 ** rng.permutation(K)
        c[idx] = rng.choice([-1, 1], K) * mag
    if mask_kind == "bernoulli":
        mask = rng.random(N) < p
    else:  # burst losses
        mask = np.ones(N, bool)
        while mask.mean() > p:
            s = rng.integers(0, N); mask[np.arange(s, s + burst) % N] = False
    d = None if cutoff is None else 1 / (1 + (np.arange(N) / (cutoff * N)) ** 8)
    return Problem(c, mask, d, neighbor_weights(mask) if weighted else None, noise_snr_db, rng, basis=basis)


def neighbor_weights(mask):
    """Groechenig / FGS weights: half the distance between neighbouring samples (periodic), eq. (14)."""
    idx = np.flatnonzero(mask); N = len(mask); w = np.zeros(N)
    if len(idx) > 1:
        w[idx] = 0.5 * (((np.roll(idx, -1) - idx) % N) + ((idx - np.roll(idx, 1)) % N))
    return w


def diag_precond(prob, eta=1e-2):
    """M4: P = (d^2 + eta)^-1 (diagonal, no matrix inversion), eq. after Prop. 4."""
    return 1.0 / (prob.d ** 2 + eta)


# --------------------------------------------------------------------------- spectral tools
def estimate_bounds(prob, idx, pre=None, q=12, margin_b=1.05, margin_a=0.8, kappa_max=1e4, seed=0):
    """q-step Lanczos (full reorthogonalisation) on P^1/2 F_S P^1/2; cost = q pairs, counted.
    Ritz values lie inside the spectrum -> b is inflated, a deflated (cautious).  (ARPACK/eigsh was tried first:
    for clustered small eigenvalues it needed thousands of mat-vecs, as warned in Sec. 11 - hence a fixed-q Lanczos.)"""
    n = len(idx); q = min(q, n)
    sp = np.ones(n) if pre is None else np.sqrt(pre[idx])
    v = np.random.default_rng(seed).normal(size=n); v /= np.linalg.norm(v)
    V = [v]; al, be = [], []
    for j in range(q):
        w = sp * prob.Fmv(idx, sp * V[j])
        al.append(V[j] @ w)
        for u in V: w -= (u @ w) * u
        for u in V: w -= (u @ w) * u
        nb = np.linalg.norm(w)
        if j == q - 1 or nb < 1e-12: break
        be.append(nb); V.append(w / nb)
    T = np.diag(al) + np.diag(be[:len(al) - 1], 1) + np.diag(be[:len(al) - 1], -1)
    ev = np.linalg.eigvalsh(T); b = ev[-1] * margin_b
    return max(ev[0] * margin_a, b / kappa_max), b


def measure_kappa(prob, idx, pre=None):
    """Diagnostic only (WP1): exact extreme eigenvalues via dense F_S. NOT counted in pairs."""
    saved = prob.pairs
    sp = np.ones(len(idx)) if pre is None else np.sqrt(pre[idx])
    Fm = np.column_stack([sp * prob.Fmv(idx, sp * e) for e in np.eye(len(idx))])
    prob.pairs = saved
    ev = np.linalg.eigvalsh((Fm + Fm.T) / 2)
    return ev[0], ev[-1]


MAD_C = 0.6744897501960817            # median |Z| of a standard normal Z


def mad_scale(prob, g, S):
    """Robust scale  median(|g_j| / d_j) / 0.6745  over the OFF-support entries j not in S of the data direction g = At(w r).
    g lives in the COEFFICIENT (transform) domain, where the signal is sparse; for c_j = 0 the coefficient before thresholding is lam * g_j.
    Donoho-Johnstone apply median|.|/0.6745 to the finest-scale wavelet coefficients (nearly signal-free); here the signal has an arbitrary
    support, so the index set is the complement of the current support instead.  No centring (the leakage has mean zero), i.e. this is the
    median of absolute values, not a full MAD.
    Noise-free leakage: this estimates the standard deviation of g_j, which T2 takes as sqrt((1-p)/N) ||r||.
    White noise only in r: it estimates sigma*sqrt(p), so sigma_hat = mad_scale / sqrt(p).
    The median ignores the few large entries of coefficients that are still missing.  Returns nan if the weights are not 1
    (the scale is then different) or if fewer than 20 usable entries remain; callers fall back to the T2 scale."""
    if not np.allclose(prob.w[prob.mask], 1.0): return np.nan
    ok = (~S) & (prob.d > 1e-2)
    if ok.sum() < 20: return np.nan
    return float(np.median(np.abs(g[ok]) / prob.d[ok]) / MAD_C)


def cg_support(prob, idx, x, r, pre, tol, maxit, bnorm, cb=None):
    """(Preconditioned) CG on F_S x = b, started at x with initial residual r = b - F_S x (given, free)."""
    x, r = x.copy(), r.copy()
    pS = np.ones(len(idx)) if pre is None else pre[idx]
    z = pS * r; pd = z.copy(); rz = r @ z; it = 0
    for it in range(maxit):
        if np.linalg.norm(r) <= tol * bnorm: break
        Fp = prob.Fmv(idx, pd); den = pd @ Fp
        if den <= 0: break
        a = rz / den; x += a * pd; r -= a * Fp
        z = pS * r; rz_new = r @ z; pd = z + (rz_new / rz) * pd; rz = rz_new
        if cb: cb(x)
    return x, r, it


# --------------------------------------------------------------------------- driver
@dataclass
class Result:
    c: np.ndarray
    hist: list = field(default_factory=list)      # (pairs, snr_dB)
    info: dict = field(default_factory=dict)

    def pairs_to(self, target_db):
        for p, s in self.hist:
            if s >= target_db: return p
        return np.inf


def _lam(rule, prob, s):
    s = min(s, 0.95)                                                    # support density can reach 1 when tau is tiny
    if rule == "size":       return 1.0 / (prob.p * (1 - s))                       # eq. (12): heavy-ball value
    if rule == "richardson": return 1.0 / (prob.p + s - 2 * prob.p * s)             # eq. (12): gamma_S
    return rule


def run(prob, method="plain", schedule="exp", lam=1.8, alpha=0.1, t0frac=0.9, nu=1.0, delta=2,
        maxit=300, pre=None, ncg=30, xi=1e-3, stable_k=1, est=None, target_db=None, grad_restart=True,
        keep_on_change=False, stop_sigma=None, eta=1.2, stop_dof=False, track=True, stop_rel=None, stall_decay=None, stall_k=2, kcap=None, stop_mad=None, rec_t=False,
        esc=False, esc_theta=0.9, nu_up=None, nu_cap=1.6, nu0clip=None, kmin=None):
    """IMAT with optional support-aware acceleration.
    method  : 'plain' M0 | 'cheb' M1 (restarted Chebyshev, V1 heavy ball) | 'cg' M2 (CG on stable support)
    schedule: 'exp' T1: tau_k=T0 e^{-alpha(k-1)} | 'residual' T2: eq.(17) | 'growth' T3: top-s_k, s_k=s_{k-1}+delta | 'mad' T5
    lam     : number | 'size' | 'richardson'   (M3 size rules)       pre: diagonal preconditioner (M4)
    keep_on_change: Chebyshev keeps (a,b), n and momentum through support changes (CosMIHT-like policy, H9) instead of restarting.
    track=False skips all SNR evaluations (only needed for reporting) -> clean wall-clock timing.
    stop_sigma: noise std per sample -> discrepancy stop ||y-Gc|| <= eta*sigma*sqrt(m) (no extra transforms);
                stop_dof=True uses sqrt(m-|S|) (degrees of freedom left after fitting the support).
    stall_decay: T2 stall guard (off if None): once the support has been unchanged for stall_k iterations, nu <- stall_decay*nu at every further iteration.
    stop_rel: non-oracle stop of IMAT.m: ||c_k - c_{k-1}|| / (||y||/sqrt(p)) < stop_rel (the denominator estimates ||x||; IMAT.m uses ||Y||).
    kcap    : optional known upper bound on the sparsity: after any threshold rule the support keeps at most the kcap largest |u| (off by default).
    schedule 'mad' (T5, RESCUE-MAD): tau = nu sqrt(2 ln N) lam * mad_scale(g off support); falls back to the T2 scale if mad_scale is nan.
    stop_mad: sigma-free discrepancy stop. sigma_hat = mad_scale / sqrt(p); stop when ||r||^2 <= stop_mad^2 * sigma_hat^2 * (m - |S|),
              i.e. when T = ||r||^2 / ((m-|S|) sigma_hat^2) <= stop_mad^2. Same rule as stop_sigma with the degrees-of-freedom correction, no extra transforms.
              Untested guidance: T ~ 1 once only noise is left and T ~ m/((1-p)(m-|S|)) while signal still leaks; so stop_mad lies between 1 and about 1/sqrt(1-p).
    rec_t   : record the statistic T of every iteration in info['T'] (also set when stop_mad is used).
    esc     : stall escape for T2 (off by default). When the support did not change (the CG phase has just solved on it), the residual is not
              negligible and no coefficient passes the T2 threshold, tau is lowered to esc_theta * max_{j not in S}|u_j|, which admits the best
              excluded coefficient. It never acts while T2 itself still changes the support. info['esc'] counts the escapes.
    nu_up   : churn feedback for T2 (off if None): every time a coefficient that was in the support is pruned, nu <- min(nu_up*nu, nu_cap).
              Meant to be combined with nu=1 and esc=True (automatic nu, Sec. 11.14). info['up'] counts the increases.
    nu0clip : (beta, lo, hi): nu = clip(beta * nu0, lo, hi) with nu0 = max|A^T y| / (kappa_1 ||y||) from the first gradient (smallest nu that makes c=0
              stationary). Alternative to nu_up (needs no feedback but costs ~10% more pairs).
    target_db: oracle early stop for benchmarking only."""
    N = prob.N; prob.pairs = 0.0
    c = np.zeros(N); c_prev = c.copy(); S = np.zeros(N, bool)
    W = np.zeros(N); mode, n, cc = "E", 1, 2.0
    stable, solved, T0, s_grow = 0, False, None, 0
    bfull = None
    P = np.ones(N) if pre is None else pre
    res = Result(c); info = dict(restarts=0, phases=[], bounds=[], cg_calls=0, supp=[]); res.info = info
    plen, cache = 0, {}
    nu_cur = nu
    for k in range(1, maxit + 1):
        g, r = prob.grad(c)
        if stop_sigma and np.linalg.norm(r) <= eta * stop_sigma * np.sqrt(max(prob.m - (int(S.sum()) if stop_dof else 0), 1)):   # discrepancy principle
            info["stopped"] = True; break
        if stop_mad is not None or rec_t:                              # sigma-free stop / detection statistic (no extra transforms)
            sd = mad_scale(prob, g, S)
            if np.isfinite(sd) and sd > 0:
                sig = sd / np.sqrt(prob.p); dof = max(prob.m - int(S.sum()), 1)
                T = float(np.linalg.norm(r) ** 2 / (dof * sig ** 2)); info.setdefault("T", []).append(T)
                if stop_mad is not None and T <= stop_mad ** 2:
                    info["stopped"] = True; break
        if k == 1 and nu0clip:
            kap1 = np.sqrt(2 * (1 - prob.p) * np.log(N) / N); info['nu0'] = np.abs(g).max() / (kap1 * np.linalg.norm(r))
            nu_cur = float(np.clip(nu0clip[0] * info['nu0'], nu0clip[1], nu0clip[2]))
        idx = np.flatnonzero(S)
        lamE = _lam(lam, prob, len(idx) / N)
        pg = np.where(S, P, 1.0) * g                                  # P acts on the support only (P_S); entry test is plain
        if mode == "A":
            a, b = bounds; gam = 2 / (a + b); rho = (b - a) / (b + a)
            if grad_restart and n > 1 and g[idx] @ W[idx] < 0:        # gradient restart [18]
                n, cc, W[:] = 1, 2.0, 0.0
            if n == 1: beta, lamk = 0.0, gam
            else:
                cc = 1.0 / (1 - rho ** 2 * cc / 4); beta, lamk = cc - 1, cc * gam
            u = lamE * pg                                             # off-support: plain entry test
            u[idx] = c[idx] + lamk * pg[idx] + beta * W[idx]
            n += 1
        else:
            u = c + lamE * pg
        # ---- threshold schedule
        if schedule == "exp":
            if T0 is None: T0 = t0frac * np.abs(u).max()
            c_new = np.where(np.abs(u) > T0 * np.exp(-alpha * (k - 1)), u, 0.0)
        elif schedule == "residual":
            tau = nu_cur * np.sqrt(2 * np.log(N)) * lamE * np.sqrt((1 - prob.p) / N) * np.linalg.norm(r)
            if esc and stable >= 1 and (~S).any() and np.linalg.norm(r) > 1e-8 * np.linalg.norm(prob.y):
                top = np.abs(u[~S]).max()
                if esc_theta * top < tau: tau = esc_theta * top; info['esc'] = info.get('esc', 0) + 1
            c_new = np.where(np.abs(u) > tau, u, 0.0)
        elif schedule == "mad":                                       # T5, RESCUE-MAD
            sd = mad_scale(prob, g, S)
            if not np.isfinite(sd): sd = np.sqrt((1 - prob.p) / N) * np.linalg.norm(r)
            tau = nu_cur * np.sqrt(2 * np.log(N)) * lamE * sd
            c_new = np.where(np.abs(u) > tau, u, 0.0)
        else:  # growth
            s_grow = min(N, s_grow + delta); keep = np.argpartition(-np.abs(u), s_grow - 1)[:s_grow]
            c_new = np.zeros(N); c_new[keep] = u[keep]
        if kcap is not None and np.count_nonzero(c_new) > kcap:        # known sparsity: never keep more than kcap entries
            keep = np.argpartition(-np.abs(c_new), kcap - 1)[:kcap]; z = np.zeros(N); z[keep] = c_new[keep]; c_new = z
        if kmin is not None and np.count_nonzero(c_new) < kmin:        # known lower bound on the sparsity: the support never has fewer than kmin entries
            keep = np.argpartition(-np.abs(u), kmin - 1)[:kmin]; z = np.zeros(N); z[keep] = u[keep]; c_new = z
        if not np.isfinite(u).all():                                   # diverged -> declare failure
            res.hist.append((prob.pairs, -np.inf)); break
        S_new = c_new != 0
        if nu_up and (S & ~S_new).any(): nu_cur = min(nu_cur * nu_up, nu_cap); info['up'] = info.get('up', 0) + 1   # churn feedback
        if (S_new != S).any():                                        # support change -> restart
            info["phases"].append(plen); plen = 0
            if keep_on_change and mode == "A":                        # keep parameters, momentum continues
                W = c_new - c; stable = 0
            else:
                if mode == "A" or stable: info["restarts"] += 1
                mode, n, cc, stable, solved = "E", 1, 2.0, 0, False; W = np.zeros(N)
        else:
            stable += 1; W = c_new - c
            if stall_decay and stable >= stall_k: nu_cur *= stall_decay
        plen += 1
        c_prev, c, S = c, c_new, S_new
        idx = np.flatnonzero(S)
        # ---- acceleration entry points
        if method != "plain" and stable >= stable_k and len(idx):
            if method == "cheb" and mode == "E":
                key = S.tobytes()
                if key not in cache: cache[key] = estimate_bounds(prob, idx, pre, **(est or {}))
                bounds = cache[key]; info["bounds"].append(bounds)
                mode, n, cc, W = "A", 1, 2.0, np.zeros(N)
            elif method == "cg" and not solved:
                g, _ = prob.grad(c); b_S = (g + 0)[idx]                # g_S = b_S - F_S c_S (c supported on S)
                if bfull is None: bfull = prob.At(prob.w * prob.y)    # one pair, once per run
                bn = np.linalg.norm(bfull[idx])                       # ||b_S||
                cb = (lambda x: res.hist.append((prob.pairs, prob.snr(_embed(N, idx, x))))) if track else None
                x, _, _ = cg_support(prob, idx, c[idx], b_S, pre, xi, ncg, bn, cb)
                c[idx] = x; solved = True; info["cg_calls"] += 1
        res.hist.append((prob.pairs, prob.snr(c) if track else np.nan)); info["supp"].append(int(S.sum()))
        if target_db is not None and res.hist[-1][1] >= target_db: break
        if stop_rel and np.linalg.norm(c - c_prev) / (np.linalg.norm(prob.y) / np.sqrt(prob.p)) < stop_rel: info["stopped"] = True; break
        if np.linalg.norm(r) <= 1e-12 * np.linalg.norm(prob.y): break
    info.setdefault("stopped", False); info["stop_pairs"] = prob.pairs
    res.c = c; return res


def _embed(N, idx, x):
    c = np.zeros(N); c[idx] = x; return c


# --------------------------------------------------------------------------- M5 (T4)
def run_m5(prob, theta=0.7, xi=1e-3, ncg=40, max_outer=200, pre=None, prune=False,
           eta_d=1.2, rel_tol=1e-4, target_db=None, stop_dof=False, track=True):
    """Event-driven threshold with inner CG: tau <- theta * max_{j not in S} |u_j| (T4).
    S grows by every off-support index above tau (theta near 1: one entry, smaller: a block);
    then CG on S to tolerance xi. No T0, alpha, K. Stops on discrepancy principle (noisy) / tiny residual."""
    N = prob.N; prob.pairs = 0.0
    c = np.zeros(N); S = np.zeros(N, bool); res = Result(c); info = dict(outer=0, sizes=[], cg_its=[]); res.info = info
    P = np.ones(N) if pre is None else pre
    ynorm = np.linalg.norm(prob.y)
    for t in range(max_outer):
        g, r = prob.grad(c)
        rn = np.linalg.norm(r)
        if rn <= rel_tol * ynorm: break
        if prob.sigma > 0 and rn <= eta_d * prob.sigma * np.sqrt(max(prob.m - (int(S.sum()) if stop_dof else 0), 1)): break      # discrepancy principle
        u = c + prob.scale * P * g
        off = ~S
        if not off.any(): break
        tau = theta * np.abs(u[off]).max()
        S_new = S | (np.abs(u) > tau)
        if prune: S_new &= (np.abs(u) > tau) | S & (np.abs(c) > tau)
        if S_new.sum() >= 0.9 * prob.m: break                                       # stay below |S| < m
        idx = np.flatnonzero(S_new)
        if prune:
            c = np.where(S_new, c, 0.0); g, _ = prob.grad(c)                         # c changed -> new residual
        S = S_new
        if t == 0: bn = np.linalg.norm(prob.At(prob.w * prob.y)[idx])             # ||b_S|| (reference scale)
        cb = (lambda x: res.hist.append((prob.pairs, prob.snr(_embed(N, idx, x))))) if track else None
        x, _, its = cg_support(prob, idx, c[idx], g[idx], pre, xi, ncg, bn, cb)
        c[idx] = x
        info["outer"] += 1; info["sizes"].append(len(idx)); info["cg_its"].append(its)
        res.hist.append((prob.pairs, prob.snr(c) if track else np.nan))
        if target_db is not None and res.hist[-1][1] >= target_db: break
    info["stopped"] = t < max_outer - 1; info["stop_pairs"] = prob.pairs
    res.c = c; return res


# --------------------------------------------------------------------------- P0: the published IMAT.m, rules copied
def mov_avrg_1d(x, mask):
    """1-D analogue of the user's mov_avrg.m: out = x (ground truth on samples and on the 2-sample border),
    at missing inner points the mean (window 3, divisor 3 = window size) of the masked neighbourhood."""
    s = x * mask; w = (np.roll(s, 1) + s + np.roll(s, -1)) / 3.0
    out = x.copy(); sel = ~mask; sel[:2] = False; sel[-2:] = False
    out[sel] = w[sel]; return out


def run_p0(prob, lam=1.8, itermax=100, eps=1e-4, track=True, target_db=None):
    """P0 = IMAT.m (Azghani/Marvasti v1.1) as published, adapted to a 1-D transform problem:
       Y     = mov_avrg(x, Mask)                               (rough interpolation; uses the true x like the MATLAB code)
       T0    = 0.5*|max(dct(Y)) + 0.1|                          (signed max, as in MATLAB max(max()))
       alpha = |mean(diff(sort(dct(Y),'descend')))|             (= (max-min)/(N-1) in 1-D)
       T_k   = T0 exp(-alpha (k-1));   X <- IDCT(H_{T_k}(DCT(X + lam*Mask*(y-X))))
       stop  : ||X_old - X|| / ||Y|| < eps (checked before PSNR is recorded), or itermax.
    No oracle stop. Cost: 1 pair per iteration + 0.5 pair for dct(Y) (set-up). SNR tracking is free."""
    N = prob.N; prob.pairs = 0.0
    x_true = idct(prob.d * prob.c_true, norm="ortho")
    Y = mov_avrg_1d(x_true, prob.mask)
    tdY = dct(Y, norm="ortho"); prob.pairs += 0.5
    T0 = 0.5 * abs(tdY.max() + 0.1)
    alpha = abs(np.mean(np.diff(-np.sort(-tdY))))
    nY = np.linalg.norm(Y)
    c = np.zeros(N); c_old = np.zeros(N); res = Result(c); res.info = dict(T0=T0, alpha=alpha, stopped=False)
    for k in range(1, itermax + 1):
        g, r = prob.grad(c)
        u = c + lam * g
        c = np.where(np.abs(u) > T0 * np.exp(-alpha * (k - 1)), u, 0.0)
        # orthonormal transform: ||X_old - X|| = ||c_old - c||
        if np.linalg.norm(c_old - c) / nY < eps:
            res.info["stopped"] = True; break
        c_old = c
        res.hist.append((prob.pairs, prob.snr(c) if track else np.nan))
        if target_db is not None and res.hist[-1][1] >= target_db: break   # optional oracle stop (speed comparison only); default: P0's own rule
    res.info["iters"] = k; res.info["stop_pairs"] = prob.pairs; res.c = c; return res
