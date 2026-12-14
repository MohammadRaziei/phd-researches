"""Conjugate gradients on a fixed support."""
from __future__ import annotations

import numpy as np


def cg_on_support(prob, idx, x, r, tol, max_steps, b_norm, callback=None):
    """Solve F_S x = b_S (F_S = A_S^T A_S, S = idx) by conjugate gradients.

    ``x`` is the starting point and ``r = b_S - F_S x`` its residual (both on S, given by the caller so that no
    transform is wasted).  Stops when ``||r|| <= tol * b_norm`` or after ``max_steps`` steps; one pair per step.
    Returns ``(x, r, steps)``.
    """
    x, r = x.copy(), r.copy()
    direction = r.copy()
    rr = r @ r
    steps = 0
    for steps in range(max_steps):
        if np.linalg.norm(r) <= tol * b_norm:
            break
        gd = prob.gram_apply(idx, direction)
        curvature = direction @ gd
        if curvature <= 0:
            break
        alpha = rr / curvature
        x += alpha * direction
        r -= alpha * gd
        rr_new = r @ r
        direction = r + (rr_new / rr) * direction
        rr = rr_new
        if callback is not None:
            callback(x)
    return x, r, steps
