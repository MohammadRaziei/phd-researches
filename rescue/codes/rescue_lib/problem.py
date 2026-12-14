"""Measurement model, random instances and transform-pair accounting.

Model (real, noisy):  y = M Psi D c* + w, where M keeps the observed samples (mask), Psi is an orthonormal
transform, D an optional diagonal transform-domain filter and w white Gaussian noise on the observed samples.
Put A = M Psi D.  The cost of every algorithm is counted in *transform pairs*: one application of A or of A^T
adds 0.5 to ``Problem.pairs``, so one pair is one synthesis plus one analysis transform.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .bases import get_basis


@dataclass
class Result:
    """Outcome of one algorithm run."""
    c: np.ndarray                      # recovered coefficient vector
    stopped: bool                      # True if the algorithm stopped by its own rule
    pairs: float                       # transform pairs used, all work included
    info: dict = field(default_factory=dict)


class Problem:
    """One recovery problem ``y = A c* + w`` together with its cost counter."""

    def __init__(self, c_true, mask, d=None, noise_snr_db=None, rng=None, basis="dct"):
        self.N = len(c_true)
        self._synthesis, self._analysis = get_basis(basis, self.N)
        self.c_true = np.asarray(c_true, float)
        self.mask = np.asarray(mask, bool)
        self.m = int(self.mask.sum())
        self.p = self.m / self.N
        self.d = np.ones(self.N) if d is None else np.asarray(d, float)
        self.pairs = 0.0
        self.sigma = 0.0
        y = self.mask * self._synthesis(self.d * self.c_true)
        if noise_snr_db is not None:
            rng = np.random.default_rng() if rng is None else rng
            self.sigma = np.linalg.norm(y) / np.sqrt(self.m) * 10 ** (-noise_snr_db / 20)
            y = y + self.mask * rng.normal(0.0, self.sigma, self.N)
        self.y = y

    # --- operators (each call is counted) -------------------------------------------------------
    def forward(self, c):
        """A c = M Psi D c (half a pair)."""
        self.pairs += 0.5
        return self.mask * self._synthesis(self.d * c)

    def adjoint(self, r):
        """A^T r = D Psi^T M r (half a pair)."""
        self.pairs += 0.5
        return self.d * self._analysis(self.mask * r)

    def gradient(self, c):
        """Returns (A^T r, r) with r = y - A c (one pair)."""
        r = self.y - self.forward(c)
        return self.adjoint(r), r

    def gram_apply(self, idx, v):
        """F_S v = A_S^T A_S v for S = idx (one pair)."""
        c = np.zeros(self.N)
        c[idx] = v
        return self.adjoint(self.forward(c))[idx]

    # --- bookkeeping -----------------------------------------------------------------------------
    def reset_cost(self):
        self.pairs = 0.0

    def snr(self, c):
        """SNR of c against the true coefficients in dB (inf if exact)."""
        err = np.linalg.norm(c - self.c_true)
        return np.inf if err == 0 else 20 * np.log10(np.linalg.norm(self.c_true) / err)


def make_problem(*, N=1024, K=30, p=0.3, amplitude="flat", ratio=0.85, support="random", cutoff=None,
                 mask_kind="bernoulli", burst=8, noise_snr_db=None, seed=0, basis="dct") -> Problem:
    """Draw a random instance.

    amplitude   'flat': |c_j| uniform in [1, 2];  'geometric': |c_j| = ratio^k, k = 0..K-1 in random order.
    support     'random' (uniform over the pass band) or 'lowpass' (the first K coefficients).
    cutoff      if given, D is the low-pass filter d_j = 1 / (1 + (j / (cutoff N))^8) and the support is drawn
                from the first cutoff*N coefficients.
    mask_kind   'bernoulli': every sample is kept with probability p.
                'burst': blocks of ``burst`` consecutive samples (cyclic) are removed at random positions until
                at most a fraction p is kept.
    noise_snr_db  input SNR of the observed samples in dB (None: noise-free).
    """
    rng = np.random.default_rng(seed)
    c = np.zeros(N)
    pool = N if cutoff is None else int(cutoff * N)
    idx = rng.choice(pool, K, replace=False) if support == "random" else np.arange(K)
    magnitude = rng.uniform(1, 2, K) if amplitude == "flat" else ratio ** rng.permutation(K)
    c[idx] = rng.choice([-1, 1], K) * magnitude
    if mask_kind == "bernoulli":
        mask = rng.random(N) < p
    else:
        mask = np.ones(N, bool)
        while mask.mean() > p:
            start = rng.integers(0, N)
            mask[np.arange(start, start + burst) % N] = False
    d = None if cutoff is None else 1 / (1 + (np.arange(N) / (cutoff * N)) ** 8)
    return Problem(c, mask, d, noise_snr_db, rng, basis=basis)
