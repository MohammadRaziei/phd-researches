"""Where does the small-window bias come from? Flat disk, fixed density, radius a and window Q varied.
Median PSL: simulation vs area-term-only predictor vs predictor with the boundary (rho_1 L_1) term.
rho_0 * chi vanishes: the half annulus with q and -q identified is an annulus, chi = 0.
python size_test.py   -> out/size_test.csv, out/size_test.png"""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.special import i0e, i1e, j1
import arrays as ar
from predict import py_structure

RHO, DRAWS = ar.N_DISK / (np.pi * ar.A**2), 600

def layout(rng, a, n, d):
    p = np.empty((0, 2))
    while len(p) < n:                                   # random sequential (i.i.d. when d = 0)
        x = rng.uniform(-a, a, 2)
        if x @ x <= a * a and (not d or not len(p) or ((p - x)**2).sum(1).min() >= d * d):
            p = np.vstack([p, x])
    return p

def simulate(a, n, d, windows, inner=.61):
    h = 1 / (8 * a)
    u = h * np.arange(-int(max(windows) / h), int(max(windows) / h) + 1)
    v = u[u >= 0]
    q = np.hypot(*np.meshgrid(u, v))
    masks = [(q > inner / a) & (q <= Q) for Q in windows]
    out = []
    for i in range(DRAWS):
        p = layout(np.random.default_rng([11, i]), a, n, d)
        P = abs(np.exp(2j * np.pi * np.outer(v, p[:, 1])) @ np.exp(2j * np.pi * np.outer(u, p[:, 0])).T / n)**2
        out.append([P[m].max() for m in masks])
    return 10 * np.log10(np.median(out, axis=0))

def densities(x, mean2, var):
    """EC densities (rho_1, rho_2) of |m + Z|^2 >= x, from the Gaussian kinematic formula: derivatives of the Rice
    survival function. Exact for a locally constant mean; m = 0 gives the central formula sqrt(t/pi)e^-t, (2t-1)e^-t/2pi."""
    R, nu = np.sqrt(2 * x / var), np.sqrt(2 * mean2 / var)
    env = np.exp(-(R - nu)**2 / 2)
    rho1 = R * env * i0e(R * nu) / np.sqrt(2 * np.pi)
    rho2 = env * ((R * R - 1) * i0e(R * nu) - R * nu * i1e(R * nu)) / (2 * np.pi)
    return rho1, np.maximum(rho2, 0)

def predict(a, n, d, Q, boundary, rice=False, inner=.61):
    r0 = inner / a
    q = np.linspace(r0, Q, 600)
    S = py_structure(RHO, d, q)
    W2 = (2 * j1(2 * np.pi * q * a) / (2 * np.pi * q * a))**2
    lam = (np.pi * a)**2
    def excess(x):
        if rice:
            rho1, rho2 = densities(x, W2, S / n)
            count = np.trapezoid(lam * rho2 * np.pi * q, q) + sum(np.sqrt(lam) * rho1[k] * np.pi * q[k] / 2 for k in (0, -1))
            return count + np.log(.5)
        t = np.maximum(x - W2, 1e-9) * n / S
        count = np.trapezoid(lam / (2 * np.pi) * np.maximum(2 * t - 1, 0) * np.exp(-t) * np.pi * q, q)
        if boundary:                                    # L_1 = half the length of the two half circles
            count += sum(np.sqrt(lam * t[k] / np.pi) * np.exp(-t[k]) * np.pi * q[k] / 2 for k in (0, -1))
        return count + np.log(.5)
    xs = np.geomspace(1e-4, 1, 80)
    lo = max((i for i, x in enumerate(xs) if excess(x) > 0), default=None)
    if lo is None:                                      # expected count never reaches ln 2: no median prediction
        return np.nan
    return 10 * np.log10(brentq(excess, xs[lo], xs[lo + 1]))

if __name__ == "__main__":
    windows = (.6, 1.0, 1.9, 3.0)
    rows = [["layout", "a", "N", "Q", "cells", "sim_dB", "area_dB", "area_boundary_dB", "rice_dB", "err_area", "err_boundary", "err_rice"]]
    for d in (0, .3):
        for a in (1.5, ar.A, 4.0, 6.0):
            n = int(round(RHO * np.pi * a * a))
            for Q, s in zip(windows, simulate(a, n, d, windows)):
                p0, p1 = predict(a, n, d, Q, False), predict(a, n, d, Q, True)
                p2 = predict(a, n, d, Q, True, rice=True)
                rows.append([f"d={d}", round(a, 2), n, Q, round(np.pi**2 * a * a * Q * Q),
                             *np.round([s, p0, p1, p2, p0 - s, p1 - s, p2 - s], 2).tolist()])
                print(*rows[-1], flush=True)
                with open(ar.__file__.replace("arrays.py", "out/size_test.csv"), "w", newline="") as f:
                    csv.writer(f).writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, d in zip(axes, ("d=0", "d=0.3")):
        r = [x for x in rows[1:] if x[0] == d]
        for col, label in ((9, "area term"), (10, "area + boundary"), (11, "Rice mean + boundary")):
            ax.semilogx([x[4] for x in r], [x[col] for x in r], "o", label=label)
        ax.axhline(0, color=".6", lw=.6)
        ax.set(title=d, xlabel="resolution cells (aperture area x window area)")
    axes[0].set_ylabel("median error, predicted - simulated (dB)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(ar.__file__.replace("arrays.py", "out/size_test.png"), dpi=130)
