"""Certified LP lower bound on PSL = max |AF|^2 over r0<|q|<Q, for ANY N-element layout
whose pair distances all lie in [d, D].  Usage: python bound.py"""
import numpy as np
from scipy.optimize import linprog
from scipy.special import j1

J1MAX = 0.5819  # upper bound on max |J1|


def bound(N, a, Q, d=0.0, K=640, m=1500, fine=400001):
    """Return (P, P_dB). Disk aperture radius a (wavelengths); main lobe |q|<r0=0.61/a."""
    if not (N >= 2 and int(N) == N and a > 0 and 0 <= d < 2 * a and K >= 8):
        raise ValueError("need integer N>=2, a>0, 0<=d<2a, K>=8")
    r0, D = 0.61 / a, 2 * a
    if not Q > r0:
        raise ValueError("Q must exceed the main-lobe radius 0.61/a")
    # h(q): radial, piecewise constant; h<=0 inside r0, h>=0 on (r0,Q)
    nm = max(8, int(K * r0 / Q))
    e = np.r_[np.linspace(0, r0, nm + 1), np.linspace(r0, Q, K + 1)[1:]]
    area = np.pi * np.diff(e ** 2)
    n = area.size

    def ft(r):  # exact Fourier transform of each ring
        r = np.maximum(r, 1e-9)[:, None]
        return np.diff(e * j1(2 * np.pi * e * r) / r, axis=1)

    A = ft(np.linspace(d, D, m))
    sol = linprog(-np.r_[area / N, (N - 1) / N],          # max (hhat(0)+(N-1)t)/N
                  A_ub=np.c_[-A, np.ones(m)], b_ub=np.zeros(m),   # t <= hhat(r)
                  A_eq=np.r_[np.where(np.arange(n) >= nm, area, 0), 0][None, :], b_eq=[1],  # int h+ = 1
                  bounds=[(None, 0)] * nm + [(0, None)] * (n - nm) + [(None, None)],
                  method="highs")
    if not sol.success:
        raise RuntimeError(sol.message)
    h = sol.x[:n]
    # Certificate: minimum of hhat on a fine grid minus Lipschitz constant * half spacing.
    # |d hhat/dr| <= int |h(q)| 2*pi*q * 2*pi*q * J1MAX dq
    r = np.linspace(d, D, fine)
    low = min((ft(c) @ h).min() for c in np.array_split(r, 100))  # chunked to limit memory
    lip = J1MAX * 4 * np.pi ** 2 / 3 * np.sum(np.abs(h) * np.diff(e ** 3))
    t = low - lip * (r[1] - r[0]) / 2
    P = (area @ h + (N - 1) * t) / N  # ponytail: LP only; 3-point SDP bound is the upgrade path
    return P, (10 * np.log10(P) if P > 0 else float("-inf"))


def check(N, a, Q, d, P, trials=200):
    """Sanity test: random layouts in the disk must never beat the bound (d=0 case only)."""
    rng = np.random.default_rng(0)
    g = np.linspace(-Q, Q, 121)
    u, v = np.meshgrid(g, g)
    rad = np.hypot(u, v)
    q = np.c_[u.ravel(), v.ravel()][((rad > 0.61 / a) & (rad < Q)).ravel()]
    for _ in range(trials):
        rr, th = a * np.sqrt(rng.random(N)), 2 * np.pi * rng.random(N)
        x = np.c_[rr * np.cos(th), rr * np.sin(th)]
        assert (np.abs(np.exp(2j * np.pi * q @ x.T).mean(1)) ** 2).max() >= P


if __name__ == "__main__":
    N = 61
    a = 0.6 * np.sqrt(N / np.pi)
    for Q in (1.9, 3.0):
        for d in (0.0, 0.3, 0.5):
            P, db = bound(N, a, Q, d)
            print(f"Q={Q} d={d}: PSL >= {db:.2f} dB")
        check(N, a, Q, 0.0, bound(N, a, Q)[0])
