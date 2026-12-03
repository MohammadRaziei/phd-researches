"""Orthonormal sparsifying bases Psi for Problem(basis=...): get_basis(name, N) -> (synth, analysis) with synth(c) = Psi c and analysis(x) = Psi^T x.
dct (default, = scipy dct/idct 'ortho')  | dht (real Hartley, self-inverse)  | hadamard (Walsh-Hadamard, natural order, self-inverse; N = 2^k)
haar (orthonormal Haar wavelet, full depth; N = 2^k)  | rand (fixed random orthogonal matrix from QR of a Gaussian; dense, O(N^2) per transform)"""
import numpy as np
from scipy.fft import dct, idct, fft

_RAND = {}


def _wht(x):
    N = len(x); y = x.astype(float).copy(); h = 1
    while h < N:
        y = y.reshape(-1, 2, h); a = y[:, 0, :] + y[:, 1, :]; b = y[:, 0, :] - y[:, 1, :]; y = np.stack([a, b], 1).reshape(-1); h *= 2
    return y / np.sqrt(N)


def _haar(x):
    out = []; a = x.astype(float).copy()
    while len(a) > 1:
        out.append((a[0::2] - a[1::2]) / np.sqrt(2)); a = (a[0::2] + a[1::2]) / np.sqrt(2)
    return np.concatenate([a] + out[::-1])


def _ihaar(c):
    a = c[:1].astype(float); pos = 1
    while pos < len(c):
        d = c[pos:pos + len(a)]; x = np.empty(2 * len(a)); x[0::2] = (a + d) / np.sqrt(2); x[1::2] = (a - d) / np.sqrt(2); a = x; pos += len(d)
    return a


def get_basis(name, N):
    if name == "dct": return (lambda c: idct(c, norm="ortho")), (lambda x: dct(x, norm="ortho"))
    if name == "dht":
        f = lambda x: (lambda X: (X.real - X.imag) / np.sqrt(N))(fft(x)); return f, f
    if name == "hadamard":
        assert N & (N - 1) == 0; return _wht, _wht
    if name == "haar":
        assert N & (N - 1) == 0; return _ihaar, _haar
    if name == "rand":
        if N not in _RAND: _RAND[N] = np.linalg.qr(np.random.default_rng(12345).normal(size=(N, N)))[0]
        Q = _RAND[N]; return (lambda c: Q @ c), (lambda x: Q.T @ x)
    raise ValueError(name)
