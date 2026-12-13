"""closed.py against equilibrium hard-disk Monte Carlo.  python validate_closed.py N spacing draws
(spacing = sqrt(area per element) in wavelengths). Appends to out/closed_validation.csv"""
import csv, sys
from pathlib import Path
import numpy as np
from closed import median_psl


def layout(rng, N, a, d, sweeps=100):
    p = np.empty((0, 2))
    while len(p) < N:
        x = rng.uniform(-a, a, 2)
        if x @ x <= a * a and (not len(p) or ((p - x)**2).sum(1).min() >= d * d):
            p = np.vstack([p, x])
    for _ in range(sweeps if d else 0):
        for i, step in enumerate(.2 * rng.standard_normal((N, 2))):
            x = p[i] + step
            if x @ x <= a * a:
                r = ((p - x)**2).sum(1); r[i] = np.inf
                if r.min() >= d * d:
                    p[i] = x
    return p


def main(N, spacing, draws):
    a = spacing * np.sqrt(N / np.pi)
    u = np.arange(-int(3 * 8 * a), int(3 * 8 * a) + 1) / (8 * a)
    v = u[u >= 0]
    q = np.hypot(*np.meshgrid(u, v))
    out = Path(__file__).parent / "out/closed_validation.csv"
    for d in (0.0, 0.3, 0.45):
        peaks = []
        for i in range(draws):
            p = layout(np.random.default_rng([21, i]), N, a, d)
            P = np.abs(np.exp(2j * np.pi * np.outer(v, p[:, 1])) @ np.exp(2j * np.pi * np.outer(u, p[:, 0])).T / N)**2
            peaks.append([P[(q > .61 / a) & (q <= Q)].max() for Q in (1.9, 3.0)])
        for Q, s in zip((1.9, 3.0), 10 * np.log10(np.median(peaks, 0))):
            c, t = median_psl(N, a, d, Q)
            row = [N, spacing, d, Q, draws, round(float(s), 2), round(c, 2), round(c - float(s), 2), round(t, 2)]
            print(*row, flush=True)
            with out.open("a", newline="") as f:
                csv.writer(f).writerow(row)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    N, spacing, draws = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
    if not (2 <= N <= 1000 and 0.55 <= spacing <= 3 and draws >= 1):
        sys.exit("need 2<=N<=1000, 0.55<=spacing<=3, draws>=1")
    main(N, spacing, draws)
