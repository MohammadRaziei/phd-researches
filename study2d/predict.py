"""PSL of hard-core disk arrays with no Monte Carlo and no fitting: Percus-Yevick S(q) + Euler-characteristic
peak statistics of a Gaussian field; checked against simulation.  python predict.py"""
import numpy as np
from scipy.special import j0, j1
from scipy.optimize import brentq
import arrays as ar

def py_structure(rho, d, q, n=600, L=12.0):
    """Percus-Yevick S(q) of hard disks, diameter d (q in cycles per wavelength)."""
    if d == 0:
        return np.ones_like(q)
    r = (np.arange(n) + .5) * L / n; dr = L / n
    k = (np.arange(n) + .5) * 2 * np.pi * 4 / n; dk = k[1] - k[0]
    J = j0(np.outer(k, r)); F = 2 * np.pi * J * r * dr; B = J.T * k * dk / (2 * np.pi)
    core = r < d; gam = np.zeros(n)
    for _ in range(4000):
        c = np.where(core, -1 - gam, 0.0)
        ck = F @ c
        new = B @ (rho * ck**2 / (1 - rho * ck))
        if np.abs(new - gam).max() < 1e-6:
            break
        gam += .2 * (new - gam)
    else:
        raise RuntimeError("Percus-Yevick iteration did not converge")
    return np.interp(2 * np.pi * q, k, 1 / (1 - rho * ck))

def predict(d, window, prob=0.5):
    """PSL quantile (dB) with P(PSL <= x) = prob (default: median): expected number of excursions above x equals -ln prob."""
    a, N = ar.A, ar.N_DISK
    q = np.linspace(.61 / a, window, 600)
    S = py_structure(N / (np.pi * a**2), d, q)
    W2 = (2 * j1(2 * np.pi * q * a) / (2 * np.pi * q * a))**2
    def excess(x):
        t = np.maximum(x - W2, 1e-9) * N / S
        density = np.pi * a**2 / 2 * np.maximum(2 * t - 1, 0) * np.exp(-t)
        return np.trapezoid(density * np.pi * q, q) + np.log(prob)      # half plane: |AF(q)| = |AF(-q)|
    xs = np.geomspace(1e-4, 1, 60)             # the formula is only valid on the upper tail:
    lo = max(i for i, x in enumerate(xs) if excess(x) > 0)    # bracket the last sign change
    return 10 * np.log10(brentq(excess, xs[lo], xs[lo + 1]))

def hard_core(rng, d, sweeps=100):
    a, N = ar.A, ar.N_DISK
    p = ar.poisson(rng, 1)
    while len(p) < N:
        x = ar.poisson(rng, 1)
        if np.hypot(*(p - x).T).min() >= d:
            p = np.vstack([p, x])
    for _ in range(sweeps):
        for i in range(N):
            x = p[i] + .2 * rng.standard_normal(2)
            r = np.hypot(*(p - x).T); r[i] = np.inf
            if x @ x <= a * a and r.min() >= d:
                p[i] = x
    return p

def predict_square(d, window, n=ar.N_SQ, h=ar.H):
    """Same predictor for a square aperture (side 2h): second spectral moment 4 pi^2 h^2 / 3 per axis."""
    step = .02
    t = np.arange(-window, window + step, step); u, v = np.meshgrid(t, t)
    q = np.hypot(u, v); keep = (np.maximum(abs(u), abs(v)) > 1 / (2 * h)) & (q <= window) & ((v > 0) | ((v == 0) & (u > 0)))
    qq, uu, vv = q[keep], u[keep], v[keep]
    S = py_structure(n / (4 * h * h), d, qq)
    W2 = (np.sinc(2 * h * uu) * np.sinc(2 * h * vv))**2
    lam = 4 * np.pi**2 * h**2 / 3
    def excess(x):
        tt = np.maximum(x - W2, 1e-9) * n / S
        return (lam / (2 * np.pi) * np.maximum(2 * tt - 1, 0) * np.exp(-tt)).sum() * step**2 - np.log(2)
    xs = np.geomspace(1e-4, 1, 60)
    lo = max(i for i, x in enumerate(xs) if excess(x) > 0)
    return 10 * np.log10(brentq(excess, xs[lo], xs[lo + 1]))

def hard_core_square(rng, d, sweeps=100, n=ar.N_SQ, h=ar.H):
    p = ar.poisson_square(rng)[:1]
    while len(p) < n:
        x = rng.uniform(-h, h, 2)
        if np.hypot(*(p - x).T).min() >= d:
            p = np.vstack([p, x])
    for _ in range(sweeps):
        for i in range(n):
            x = p[i] + .2 * rng.standard_normal(2)
            r = np.hypot(*(p - x).T); r[i] = np.inf
            if abs(x).max() <= h and r.min() >= d:
                p[i] = x
    return p

if __name__ == "__main__":
    rng = np.random.default_rng(5)
    print("r_min  eta   window  predicted  simulated(median)")
    for d in (0.0, 0.25, 0.35, 0.45):
        X = [hard_core(rng, d) for _ in range(60)]
        sim = np.median([ar.pattern(p, windows=(1.9, 3.0))[:2] for p in X], 0)
        eta = np.pi * ar.N_DISK / (np.pi * ar.A**2) * d**2 / 4
        for w, s in zip((1.9, 3.0), sim):
            print(f"{d:5.2f} {eta:5.2f}  {w:5.1f}  {predict(d, w):9.2f}  {s:9.2f}", flush=True)
