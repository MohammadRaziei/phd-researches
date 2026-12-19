"""Measurement models.  Both expose the same interface used by the pipeline:

    m, n_meas, grid_deg, thg (rad), G, max_step (rad), A0 (n_meas x G), An (column-normalised A0),
    apply(X) -> measurement matrix applied to an N x k array, eff(th) -> effective steering matrix.
"""
import numpy as np
from .array import steer


class _Model:
    def eff(self, th):
        return self.apply(steer(th, self.m))

    def _finish(self, step_deg, max_step_deg):
        self.grid_deg = np.arange(-90, 90, step_deg)
        self.thg = np.deg2rad(self.grid_deg)
        self.G = len(self.grid_deg)
        self.max_step = np.deg2rad(max_step_deg)
        self.A0 = self.eff(self.thg)
        self.An = self.A0 / np.linalg.norm(self.A0, axis=0)


class FullArray(_Model):
    """Every element of an M-element half-wavelength ULA is observed (measurement matrix = identity)."""

    def __init__(self, M, step_deg=2.0, max_step_deg=2.0):
        self.M = self.n_meas = M
        self.m = np.arange(M)
        self._finish(step_deg, max_step_deg)

    def apply(self, X):
        return X


class CompressiveRIS(_Model):
    """N-element RIS (half-wavelength ULA), single-antenna receiver, T random unit-modulus phase patterns:

        y_t = sum_n Phi[t, n] c_n + noise,   c = sum_k s_k a(theta_k)
    """

    def __init__(self, N=64, T=32, step_deg=1.0, seed=0, max_step_deg=1.0):
        self.N, self.n_meas, self.T = N, T, T
        self.m = np.arange(N)
        self.Phi = np.exp(2j * np.pi * np.random.default_rng(seed).random((T, N)))
        self._finish(step_deg, max_step_deg)

    def apply(self, X):
        return self.Phi @ X
