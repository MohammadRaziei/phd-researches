"""Orthonormal sparsifying transforms.

``get_basis(name, N)`` returns ``(synthesis, analysis)`` with ``synthesis(c) = Psi c`` and
``analysis(x) = Psi^T x``.  All transforms are real and orthonormal.

    dct       orthonormal DCT-II (the default; O(N log N))
    dht       real Hartley transform (self-inverse; O(N log N))
    hadamard  Walsh-Hadamard transform in natural order (self-inverse; N = 2^k)
    rand      fixed random orthogonal matrix (dense, O(N^2); only for small N)
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.fft import dct, fft, idct

Transform = Callable[[np.ndarray], np.ndarray]

_RANDOM_ORTHOGONAL: dict[int, np.ndarray] = {}


def _walsh_hadamard(x: np.ndarray) -> np.ndarray:
    n = len(x)
    y = x.astype(float).copy()
    h = 1
    while h < n:
        y = y.reshape(-1, 2, h)
        y = np.stack([y[:, 0, :] + y[:, 1, :], y[:, 0, :] - y[:, 1, :]], axis=1).reshape(-1)
        h *= 2
    return y / np.sqrt(n)


def get_basis(name: str, n: int) -> tuple[Transform, Transform]:
    if name == "dct":
        return (lambda c: idct(c, norm="ortho")), (lambda x: dct(x, norm="ortho"))
    if name == "dht":
        def hartley(x):
            spectrum = fft(x)
            return (spectrum.real - spectrum.imag) / np.sqrt(n)
        return hartley, hartley
    if name == "hadamard":
        if n & (n - 1):
            raise ValueError("the Hadamard transform needs N = 2^k")
        return _walsh_hadamard, _walsh_hadamard
    if name == "rand":
        if n not in _RANDOM_ORTHOGONAL:
            gaussian = np.random.default_rng(12345).normal(size=(n, n))
            _RANDOM_ORTHOGONAL[n] = np.linalg.qr(gaussian)[0]
        q = _RANDOM_ORTHOGONAL[n]
        return (lambda c: q @ c), (lambda x: q.T @ x)
    raise ValueError(f"unknown basis {name!r}")
