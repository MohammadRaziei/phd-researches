"""Half-wavelength ULA response and its derivative with respect to the angle."""
import numpy as np


def steer(th, m):
    """Steering matrix of shape (len(m), len(th)).

    th : angles in radians, shape (k,)
    m  : element indices (positions in half wavelengths), shape (N,)
    """
    return np.exp(-1j * np.pi * np.outer(m, np.sin(th)))


def steer_deriv(th, m, a=None):
    """d a(theta) / d theta, same shape as steer(th, m). Pass `a` to reuse a computed steering matrix."""
    a = steer(th, m) if a is None else a
    return -1j * np.pi * np.outer(m, np.cos(th)) * a
