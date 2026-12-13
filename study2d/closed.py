"""Approximate closed-form (recursive) median PSL of a hard-disk random array on a circular aperture.
S(q): 2-D fundamental-measure (Rosenfeld) form; peak count: area + boundary terms on 8 Gauss nodes;
root: Lambert-W start + Newton.  Usage: python closed.py N a d Q   (a, d in wavelengths)"""
import sys
import numpy as np
from scipy.special import j0, j1, lambertw


def structure(rho, d, q):
    q = np.asarray(q, float)
    if d == 0:
        return np.ones_like(q)
    R = d / 2; k = 2 * np.pi * q; e = 1 - rho * np.pi * R * R
    w0 = j0(k * R); w1 = 2 * np.pi * R * w0; w2 = 2 * np.pi * R * j1(k * R) / k; n1 = 2 * np.pi * R * rho
    return 1 / (1 + rho * (2 * w0 * w2 / e + (rho / e**2 + n1**2 / (2 * np.pi * e**3)) * w2**2
                           + w1**2 / (2 * np.pi * e) + n1 * w1 * w2 / (np.pi * e**2) - (k * w2)**2 / (2 * np.pi * e)))


def median_psl(N, a, d, Q, iters=3):
    """Return (PSL_dB, t_min). t_min = min N*x/S drives the stability bound (needs > 1.5)."""
    if not (N >= 2 and a > 0 and d >= 0 and Q > 0.61 / a and iters >= 0):
        raise ValueError("need N>=2, a>0, d>=0, Q>0.61/a, iters>=0")
    rho = N / (np.pi * a * a)
    if rho * np.pi * d * d / 4 > 0.5:
        raise ValueError("packing fraction above 0.5: outside the tested fluid regime")
    r0 = 0.61 / a
    g, w = np.polynomial.legendre.leggauss(8)  # ponytail: 8 fixed nodes; large a*Q needs more
    q = (Q + r0) / 2 + (Q - r0) / 2 * g
    w = w * (Q - r0) / 2
    s, se = structure(rho, d, q), structure(rho, d, [r0, Q])
    M = (np.pi * a)**2 * w * q / 2
    B = np.pi**1.5 * a * np.array([r0, Q]) / 2
    arg = -np.sqrt(np.e) * np.log(2) / (2 * M.sum())
    if arg < -1 / np.e:
        raise ValueError("window too small for this formula")
    x = (w * q * s).sum() / (w * q).sum() / N * (0.5 - lambertw(arg, -1).real)
    for _ in range(iters):
        t, te = x * N / s, x * N / se
        C = (M * (2 * t - 1) * np.exp(-t)).sum() + (B * np.sqrt(te) * np.exp(-te)).sum()
        dC = (M * (3 - 2 * t) * np.exp(-t) * N / s).sum() + (B * (.5 / np.sqrt(te) - np.sqrt(te)) * np.exp(-te) * N / se).sum()
        x -= np.log(C / np.log(2)) * C / dC
    t_min = x * N / max(s.max(), se.max())
    if not (np.isfinite(x) and t_min > 1.5):
        raise ValueError("outside the upper-tail regime of the formula")
    return float(10 * np.log10(x)), float(t_min)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    print("median PSL %.2f dB (t_min %.2f)" % median_psl(int(sys.argv[1]), *map(float, sys.argv[2:])))
