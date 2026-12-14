"""Success criterion and reference solutions."""
from __future__ import annotations

import numpy as np

from .problem import Problem

GAP_OK_DB = 3.0       # a noisy run succeeds if it stopped and is within 3 dB of least squares on the true support


def oracle_snr(prob: Problem) -> float:
    """SNR of least squares on the *true* support (the best any method can do with the same noise).  Not counted."""
    saved = prob.pairs
    idx = np.flatnonzero(prob.c_true)
    gram = np.column_stack([prob.gram_apply(idx, e) for e in np.eye(len(idx))])
    c = np.zeros(prob.N)
    c[idx] = np.linalg.solve(gram, prob.adjoint(prob.y)[idx])
    prob.pairs = saved
    return prob.snr(c)


def gap_to_oracle(prob: Problem, c, oracle_db: float) -> float:
    """oracle SNR - SNR of c, in dB (an exact recovery counts as -50 dB SNR if the SNR is not finite)."""
    snr = prob.snr(c)
    return oracle_db - (snr if np.isfinite(snr) else -50.0)


def is_success(prob: Problem, c, stopped: bool, oracle_db: float | None) -> bool:
    """Noisy data: stopped by its own rule and within GAP_OK_DB of the oracle.  Noise-free data (oracle_db None):
    stopped and the support of c equals the true support."""
    if not stopped:
        return False
    if oracle_db is None:
        return set(np.flatnonzero(c).tolist()) == set(np.flatnonzero(prob.c_true).tolist())
    return gap_to_oracle(prob, c, oracle_db) <= GAP_OK_DB
