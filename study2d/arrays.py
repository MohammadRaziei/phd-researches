"""Layouts and metrics for planar arrays. Lengths in wavelengths, q = direction difference in (u, v).
ponytail: isotropic point elements, no mutual coupling, line of sight only; upgrade: embedded element patterns."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import j1, jv

DBAR = 0.6                                            # mean element spacing
N_DISK, N_SQ = 61, 64
A = DBAR * np.sqrt(N_DISK / np.pi)                    # disk radius
H = DBAR * np.sqrt(N_SQ) / 2                          # square half side
DMIN = 0.5                                            # element size (designed layouts only)
USER_R = 0.9                                          # users: |(u, v)| <= sin(64 deg)

# ---------- generators: all take a numpy Generator, return (N, 2) ----------
def poisson(rng, n=N_DISK):
    r, t = A * np.sqrt(rng.random(n)), 2 * np.pi * rng.random(n)
    return np.c_[r * np.cos(t), r * np.sin(t)]

def poisson_square(rng):
    return rng.uniform(-H, H, (N_SQ, 2))

def ginibre(rng):
    m = rng.standard_normal((N_DISK, N_DISK)) + 1j * rng.standard_normal((N_DISK, N_DISK))
    ev = np.linalg.eigvals(m / np.sqrt(2)) * A / np.sqrt(N_DISK)
    return np.c_[ev.real, ev.imag]

def hex_lattice():
    d = np.sqrt(2 * DBAR**2 / np.sqrt(3))
    i, j = np.mgrid[-4:5, -4:5]
    k = abs(i + j) <= 4
    return np.c_[d * (i[k] + j[k] / 2), d * np.sqrt(3) / 2 * j[k]]

def square_grid():
    t = DBAR * (np.arange(8) - 3.5)
    return np.array([(x, y) for x in t for y in t])

def _constraints(p, square, weight):
    """Penalty and gradient: minimum spacing, and staying inside the disk (square uses bounds)."""
    i, j = np.triu_indices(len(p), 1)
    d = p[i] - p[j]
    r = np.maximum(np.hypot(*d.T), 1e-9)
    o = np.maximum(0, DMIN - r)
    h = (-2 * weight * o / r)[:, None] * d
    g = np.zeros_like(p)
    np.add.at(g, i, h)
    np.add.at(g, j, -h)
    value = weight * (o**2).sum()
    if not square:
        rr = np.hypot(*p.T)
        o = np.maximum(0, rr - A)
        value += weight * (o**2).sum()
        g += (2 * weight * o / np.maximum(rr, 1e-9))[:, None] * p
    return value, g

def optimised_psl(rng, k=3.0, maxiter=250):
    """Random start, then minimise a smooth max of |AF(q)|^2 over r0 < |q| <= k (local optimum)."""
    r0, step = 0.61 / A, 1 / (6 * A)
    t = np.arange(-k, k + step, step)
    u, v = (m.ravel() for m in np.meshgrid(t, t))
    q = np.hypot(u, v)
    keep = (q > r0) & (q <= k) & ((v > 0) | ((v == 0) & (u > 0)))
    Q = 2 * np.pi * np.c_[u[keep], v[keep]]

    def f(z, sharp):
        p = z.reshape(-1, 2)
        E = np.exp(1j * (Q @ p.T))
        af = E.mean(1)
        power = abs(af)**2
        mx = power.max()
        w = np.exp(sharp * (power - mx) / mx)
        value = mx + mx / sharp * np.log(w.sum())
        grad = 2 * np.real((w / w.sum() * af.conj())[:, None] * 1j * E / len(p)).T @ Q
        c, cg = _constraints(p, False, 1)
        return value + c, (grad + cg).ravel()

    z = poisson(rng).ravel()
    for sharp in (10, 30, 100):
        z = minimize(f, z, args=(sharp,), jac=True, method="L-BFGS-B", options={"maxiter": maxiter}).x
    return z.reshape(-1, 2)

def pair_force(rng, square=False):
    """Random start relaxed under E|AF(u1-u2)|^2 for users uniform in a disk: a pure pair potential Phi^2."""
    c = 2 * np.pi * USER_R
    n = N_SQ if square else N_DISK
    i, j = np.triu_indices(n, 1)

    def f(z):
        p = z.reshape(-1, 2)
        d = p[i] - p[j]
        r = np.maximum(np.hypot(*d.T), 1e-6)
        phi, dphi = 2 * j1(c * r) / (c * r), -2 * jv(2, c * r) / r
        h = (2 * phi * dphi / r)[:, None] * d
        g = np.zeros_like(p)
        np.add.at(g, i, h)
        np.add.at(g, j, -h)
        cv, cg = _constraints(p, square, 100)
        return (phi**2).sum() + cv, (g + cg).ravel()

    x0 = (poisson_square(rng) if square else poisson(rng)).ravel()
    bounds = [(-H, H)] * x0.size if square else None
    return minimize(f, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500}).x.reshape(-1, 2)

def fit_aperture(p, square=False):
    """Fairness: the outermost element sits exactly on the aperture edge."""
    return p * (H / abs(p).max() if square else A / np.hypot(*p.T).max())

# ---------- metrics ----------
def _check(p):
    p = np.asarray(p, float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError(f"positions must be a finite (N, 2) array, got shape {p.shape}")
    return p

def pattern(p, square=False, windows=(1.9, 3.0)):
    """[PSL per window (dB)..., mean beamwidth (deg), directivity (dBi), min spacing]."""
    p = _check(p)
    n, top = len(p), max(windows)
    t = np.arange(-top, top + 1e-3, .025)
    u, v = np.meshgrid(t, t)
    q = np.hypot(u, v)
    main = np.maximum(abs(u), abs(v)) > 1 / (2 * H) if square else q > .61 / A
    power = abs(np.exp(2j * np.pi * np.outer(t, p[:, 1])) @ np.exp(2j * np.pi * np.outer(p[:, 0], t)) / n)**2
    levels = [10 * np.log10(power[main & (q <= w)].max()) for w in windows]
    ray, th = np.arange(0, 1, .002), np.linspace(0, np.pi, 36, endpoint=False)
    pts = ray[:, None, None] * np.c_[np.cos(th), np.sin(th)]
    cut = abs(np.exp(2j * np.pi * (pts @ p.T)).mean(-1))**2
    width = np.mean([2 * np.degrees(np.arcsin(ray[np.argmax(c < .5)])) for c in cut.T])
    r = np.hypot(*(p[:, None] - p[None]).transpose(2, 0, 1))
    directivity = 10 * np.log10(n**2 / np.sinc(2 * r).sum())
    return levels + [width, directivity, r[np.triu_indices(n, 1)].min()]

def rates(layouts, users=20, radius=USER_R, drops=600, snr=10.0):
    """Per-user rate samples (bit/s/Hz) for conjugate (MRT) and zero-forcing beamforming."""
    if users < 1 or drops < 1 or radius <= 0 or snr <= 0:
        raise ValueError("users, drops, radius and snr must be positive")
    rng = np.random.default_rng(0)
    r, t = radius * np.sqrt(rng.random((drops, users))), 2 * np.pi * rng.random((drops, users))
    uv = np.stack([r * np.cos(t), r * np.sin(t)], -1)
    out = {"MRT": [], "ZF": []}
    for p in map(_check, layouts):
        if users > len(p):
            raise ValueError("zero forcing needs users <= elements")
        h = np.exp(2j * np.pi * (uv @ p.T)).transpose(0, 2, 1) / np.sqrt(len(p))
        G = h.conj().transpose(0, 2, 1) @ h
        interference = (abs(G)**2).sum(-1) - 1
        out["MRT"].append(np.log2(1 + snr / (1 + snr * interference)))
        loss = np.linalg.inv(G + 1e-12 * np.eye(users)).diagonal(0, 1, 2).real
        out["ZF"].append(np.log2(1 + snr / np.maximum(loss, 1)))
    return {k: np.array(v) for k, v in out.items()}
