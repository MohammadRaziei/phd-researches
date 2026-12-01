"""Classical emulation of the quantum subroutines used by QNIHT.

Nothing here runs on a quantum device. Each quantum primitive is replaced by its
classical value plus a controlled error, and every call is counted so that an
asymptotic quantum cost can be compared with the classical cost afterwards.

Error model (see reports/draft.tex, Sec. 4):
  * Inner-product estimation (QOMP, Corollary 16 style): the estimate of
    <phi_j, r> has additive error at most eps_i on the *normalized* overlap.
      - mode "absolute": error = ||y|| * U(-eps_i, eps_i). Fixed precision eps_i:
        the error does not shrink as the residual shrinks.
      - mode "relative": error = ||r|| * U(-eps_i, eps_i). This is adaptive
        precision: at each sweep the oracle is run with effective precision
        eps_eff = eps_i * ||r|| / ||y|| (relative to ||y||), which costs ~1/eps_eff
        queries, i.e. more and more as the residual shrinks. The effective precision
        of every sweep is recorded in `sweep_eps` so costs can be charged honestly.
  * Norm estimation: relative error eps_f.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class ErrorModel:
    eps_i: float = 0.0          # inner-product error
    eps_f: float = 0.0          # relative norm-estimation error
    mode: str = "relative"      # "relative" or "absolute"
    seed: int = 0


class QuantumEmulator:
    def __init__(self, model: ErrorModel, y_norm: float = 1.0):
        if model.mode not in ("relative", "absolute"):
            raise ValueError("mode must be 'relative' or 'absolute'")
        self.model = model
        self.y_norm = float(y_norm)
        self.rng = np.random.default_rng(model.seed)
        self.n_sweeps = 0       # full sweeps <phi_j, r> over all atoms + top-s
        self.n_norm = 0         # norm estimations
        self.sweep_eps = []     # effective precision (relative to ||y||) of each sweep

    def sweep(self, Phi: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Estimate Phi^T r for all atoms with the configured error."""
        z = Phi.T @ r
        self.n_sweeps += 1
        e = self.model.eps_i
        if e > 0:
            scale = np.linalg.norm(r) if self.model.mode == "relative" else self.y_norm
            z = z + scale * self.rng.uniform(-e, e, size=z.shape)
            self.sweep_eps.append(e * scale / self.y_norm)
        return z

    def norm(self, v: np.ndarray) -> float:
        """Estimate ||v|| with relative error eps_f."""
        self.n_norm += 1
        val = float(np.linalg.norm(v))
        e = self.model.eps_f
        if e > 0:
            val *= 1.0 + self.rng.uniform(-e, e)
        return val


def cost_model(inv_eps_sum: float, n_sweeps: int, n_norm: int, n_meas: int, n_atoms: int,
               s: int, eps_f: float) -> dict:
    """Asymptotic operation counts for QNIHT, constants and polylog factors dropped.

    classical : each sweep costs n_meas * n_atoms multiply-adds.
    quantum   : each sweep = top-s by s rounds of max finding, each needing
                ~sqrt(n_atoms) uses of an inner-product oracle, each use costing
                ~1/eps_eff state-preparation queries (eps_eff recorded per sweep, so
                inv_eps_sum = sum over sweeps of 1/eps_eff). Each norm estimate costs
                ~1/eps_f queries.
    Illustrative scalings, not hardware estimates. The sweep statistics come from the
    small test problem and are reused for the larger sizes.
    """
    classical = n_sweeps * n_meas * n_atoms
    quantum = inv_eps_sum * s * np.sqrt(n_atoms) + (n_norm / eps_f if eps_f > 0 else 0.0)
    return {"classical_flops": float(classical), "quantum_queries": float(quantum)}
