"""Synthetic scenarios (N = 1024, orthonormal DCT, Bernoulli sampling mask, flat amplitudes).

Random-number order follows the earlier experiments of this repository, so a seed gives the same problem.
Target SNR (oracle stop, uses the true coefficients): 40 dB noise-free; noise SNR - 5 dB for the noisy scenarios.
"""
import numpy as np
from scipy.fft import dct, idct

N = 1024
SCENARIOS = {  # name: (kwargs, target dB)
    "S1b": (dict(K=60, p=0.3), 40),
    "S3a": (dict(K=75, p=0.3, support="lowpass"), 40),
    "S4":  (dict(K=70, p=0.4, cutoff=0.35), 40),
    "X1":  (dict(K=90, p=0.4), 40),
    "X2":  (dict(K=80, p=0.3), 40),
    "H2":  (dict(K=500, p=0.9), 40),
    "N10": (dict(K=30, p=0.3, noise_snr_db=10), 5),
    "N30": (dict(K=30, p=0.3, noise_snr_db=30), 25),
}
TUNE_SEEDS = list(range(100, 108))          # for choosing alpha of IMAT, Richardson-1/2, Chebyshev
TEST_SEEDS = list(range(210000, 210040))    # 40 fresh seeds, not used for any choice


class Problem:
    def __init__(self, K, p, support="random", cutoff=None, noise_snr_db=None, seed=0):
        rng = np.random.default_rng(seed)
        c = np.zeros(N)
        pool = N if cutoff is None else int(cutoff * N)
        idx = rng.choice(pool, K, replace=False) if support == "random" else np.arange(K)
        mag = rng.uniform(1, 2, K)
        c[idx] = rng.choice([-1, 1], K) * mag
        mask = rng.random(N) < p
        d = np.ones(N) if cutoff is None else 1 / (1 + (np.arange(N) / (cutoff * N)) ** 8)
        self.N, self.c_true, self.mask, self.d = N, c, mask, d
        self.m = int(mask.sum())
        self.p = self.m / N
        self.calls = 0
        y = mask * idct(d * c, norm="ortho")
        if noise_snr_db is not None:
            sigma = np.linalg.norm(y) / np.sqrt(mask.sum()) * 10 ** (-noise_snr_db / 20)
            y = y + mask * rng.normal(0, sigma, N)
        self.y = y

    def A(self, c):
        self.calls += 1
        return self.mask * idct(self.d * c, norm="ortho")

    def AH(self, r):
        self.calls += 1
        return self.d * dct(self.mask * r, norm="ortho")


def make(name, seed):
    kw, target = SCENARIOS[name]
    return Problem(seed=seed, **kw), target
