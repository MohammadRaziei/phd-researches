"""Problem generation, cost counting and shared tools.  One 'transform pair' = one synthesis + one analysis transform (each call of A or At adds 0.5)."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from bases import get_basis


@dataclass
class Result:
    c: np.ndarray
    hist: list = field(default_factory=list)      # (pairs, SNR in dB) after every iteration
    info: dict = field(default_factory=dict)


class Problem:
    """y = M Psi D c* (+ noise on the observed samples).  M: sampling mask, Psi: orthonormal transform, D: optional transfer-domain filter."""
    def __init__(self, c_true, mask, d=None, noise_snr_db=None, rng=None, basis="dct"):
        N = len(c_true); self._syn, self._ana = get_basis(basis, N)
        self.N, self.c_true = N, np.asarray(c_true, float)
        self.mask = np.asarray(mask, bool); self.m = int(self.mask.sum()); self.p = self.m / N
        self.d = np.ones(N) if d is None else np.asarray(d, float)
        self.pairs = 0.0; self.sigma = 0.0
        y = self.mask * self._syn(self.d * self.c_true)
        if noise_snr_db is not None:
            self.sigma = np.linalg.norm(y) / np.sqrt(self.m) * 10 ** (-noise_snr_db / 20)
            y = y + self.mask * (rng or np.random.default_rng()).normal(0, self.sigma, N)
        self.y = y

    def A(self, c):
        self.pairs += 0.5
        return self.mask * self._syn(self.d * c)

    def At(self, r):
        self.pairs += 0.5
        return self.d * self._ana(self.mask * r)

    def grad(self, c):
        r = self.y - self.A(c)
        return self.At(r), r

    def Fmv(self, idx, v):
        """F_S v = A_S^T A_S v for S = idx; one pair."""
        c = np.zeros(self.N); c[idx] = v
        return self.At(self.A(c))[idx]

    def snr(self, c):
        e = np.linalg.norm(c - self.c_true)
        return np.inf if e == 0 else 20 * np.log10(np.linalg.norm(self.c_true) / e)


def make_problem(N=1024, K=30, p=0.3, amp="flat", q=1.0, support="random", cutoff=None,
                 mask_kind="bernoulli", burst=8, noise_snr_db=None, seed=0, basis="dct"):
    """amp: 'flat' (|c| uniform in [1,2]) | 'geom' (|c| = 0.85^i, random order) | 'powerlaw' (|c_(i)| = i^-q at random positions, N nonzeros).
    support: 'random' | 'lowpass' (first K coefficients).  cutoff: low-pass filter D, d_j = 1/(1+(j/(cutoff N))^8), support inside the passband.
    mask_kind: 'bernoulli' | 'burst' (blocks of `burst` consecutive samples removed at random positions until a fraction 1-p is missing)."""
    rng = np.random.default_rng(seed)
    c = np.zeros(N)
    if amp == "powerlaw":
        pos = rng.permutation(N) if support == "random" else np.arange(N)
        c[pos] = rng.choice([-1, 1], N) * np.arange(1, N + 1) ** (-q)
    else:
        pool = N if cutoff is None else int(cutoff * N)
        idx = rng.choice(pool, K, replace=False) if support == "random" else np.arange(K)
        mag = rng.uniform(1, 2, K) if amp == "flat" else 0.85 ** rng.permutation(K)
        c[idx] = rng.choice([-1, 1], K) * mag
    if mask_kind == "bernoulli":
        mask = rng.random(N) < p
    else:
        mask = np.ones(N, bool)
        while mask.mean() > p:
            s = rng.integers(0, N); mask[np.arange(s, s + burst) % N] = False
    d = None if cutoff is None else 1 / (1 + (np.arange(N) / (cutoff * N)) ** 8)
    return Problem(c, mask, d, noise_snr_db, rng, basis=basis)


def cg_support(prob, idx, x, r, tol, maxit, bnorm, cb=None):
    """Conjugate gradients on F_S x = b_S, started at x with the initial residual r = b_S - F_S x (given). One pair per step."""
    x, r = x.copy(), r.copy(); pd = r.copy(); rz = r @ r; it = 0
    for it in range(maxit):
        if np.linalg.norm(r) <= tol * bnorm: break
        Fp = prob.Fmv(idx, pd); den = pd @ Fp
        if den <= 0: break
        a = rz / den; x += a * pd; r -= a * Fp
        rz_new = r @ r; pd = r + (rz_new / rz) * pd; rz = rz_new
        if cb: cb(x)
    return x, r, it


def oracle_snr(prob):
    """SNR of least squares on the true support (reference for noisy data; not counted)."""
    saved = prob.pairs; idx = np.flatnonzero(prob.c_true)
    F = np.column_stack([prob.Fmv(idx, e) for e in np.eye(len(idx))])
    c = np.zeros(prob.N); c[idx] = np.linalg.solve(F, prob.At(prob.y)[idx]); prob.pairs = saved
    return prob.snr(c)
