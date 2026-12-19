"""Simulation helpers."""
import numpy as np


def draw_angles(K, rng, sep=8.0, lo=-70.0, hi=70.0):
    """K angles uniformly distributed in [lo, hi] degrees with minimum separation `sep` degrees."""
    u = np.sort(rng.random(K)) * (hi - lo - sep * (K - 1))
    return lo + u + sep * np.arange(K)
