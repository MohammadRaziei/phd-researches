"""Untested families of the literature notebook, same disk (N=61) and metrics as run.py.
python families.py GROUP INDEX   (samplers | gibbs | gibbs03 | optim | combo, one family per call) -> out/families_GROUPINDEX.csv
Settings are tuned on seed 1 and reported on seed 2 (median PSL, 30 draws).
ponytail: coarse parameter grids, isotropic elements; upgrade: finer search around the winners, coupling."""
import csv, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import arrays as ar

HERE, A, N = Path(__file__).parent, ar.A, ar.N_DISK
D = ar.DMIN                                   # element size

def score(X):
    m = np.array([ar.pattern(p) for p in X])
    return np.median(m[:, 0]), np.median(m[:, 1]), np.median(m[:, -1])

def draws(gen, seed, n):
    return [ar.fit_aperture(gen(np.random.default_rng([seed, i]))) for i in range(n)]

# ---------- samplers ----------
def gibbs(v, core=D, sweeps=200):
    """Metropolis for N points in the disk, hard core + pair potential v(r) in units of kT."""
    def gen(rng):
        p = ar.hex_lattice()
        for _ in range(sweeps):
            for i in rng.permutation(N):
                x = p[i] + .25 * rng.standard_normal(2)
                if x @ x > A * A:
                    continue
                new, old = np.hypot(*(p - x).T), np.hypot(*(p - p[i]).T)
                new[i] = old[i] = np.inf
                if new.min() < core:
                    continue
                if np.log(rng.random()) < v(old).sum() - v(new).sum():
                    p[i] = x
        return p
    return gen

step = lambda eps, R: (lambda r: eps * (r < R))                          # Strauss / shoulder (eps>0), well (eps<0)
gauss = lambda eps, r0, s=.08: (lambda r: -eps * np.exp(-(r - r0)**2 / (2 * s * s)))   # LJ-Gauss second scale
dzug = lambda eps, R: (lambda r: eps * (r < R) - eps * ((r > 1.5 * R) & (r < 2 * R)))  # shoulder + far well

def matern2(d=.3):
    def gen(rng):
        while True:
            p = ar.poisson(rng, 250)
            m = rng.random(len(p))
            near = np.hypot(*(p[:, None] - p[None]).transpose(2, 0, 1)) < d
            p = p[~(near & (m[None] < m[:, None])).any(1)]
            if len(p) >= N:
                return p[rng.choice(len(p), N, replace=False)]
    return gen

def mitchell(m=20):
    def gen(rng):
        p = ar.poisson(rng, 1)
        while len(p) < N:
            c = ar.poisson(rng, m)
            p = np.vstack([p, c[np.argmax(np.hypot(*(c[:, None] - p[None]).transpose(2, 0, 1)).min(1))]])
        return p
    return gen

def lloyd(iters):
    def gen(rng):
        p, s = ar.poisson(rng), ar.poisson(rng, 6000)
        for _ in range(iters):
            own = ((s[:, None] - p[None])**2).sum(-1).argmin(1)
            p = np.array([s[own == i].mean(0) if (own == i).any() else p[i] for i in range(N)])
        return p
    return gen

def half_grid(K):
    t = np.arange(-K, K + 1e-9, 1 / (5 * A))
    u, v = (m.ravel() for m in np.meshgrid(t, t))
    q = np.hypot(u, v)
    keep = (q > .61 / A) & (q <= K) & ((v > 0) | ((v == 0) & (u > 0)))
    return 2 * np.pi * np.c_[u[keep], v[keep]]

def spectral_bc(K, power, m=60, d=.45):   # not D: 0.5 is the jamming limit of sequential placement
    """Mitchell's rule with a spectral score: add the candidate that least raises sum_q |AF|^power."""
    Q = half_grid(K)
    def gen(rng):
        p = ar.poisson(rng, 1)
        S = np.exp(1j * Q @ p[0])
        while len(p) < N:
            c = ar.poisson(rng, m)
            c = c[np.hypot(*(c[:, None] - p[None]).transpose(2, 0, 1)).min(1) >= d]
            if not len(c):
                continue
            E = np.exp(1j * c @ Q.T)
            k = np.argmin((abs(S + E)**power).sum(1))
            p, S = np.vstack([p, c[k]]), S + E[k]
        return p
    return gen

def sunflower(rng):
    k = np.arange(N) + .5
    t = k * np.pi * (3 - 5**.5) + rng.uniform(0, 2 * np.pi)
    return A * np.sqrt(k / N)[:, None] * np.c_[np.cos(t), np.sin(t)]

def jitter_hex(s):
    return lambda rng: ar.hex_lattice() + s * rng.standard_normal((N, 2))

def taper(gen, power):                          # radial density taper applied to any sampler
    def g(rng):
        p = gen(rng)
        r = np.hypot(*p.T)[:, None]
        return p * (r / r.max())**(power - 1)
    return g

# ---------- optimised ----------
def optimise(K, peak=False, extra=None, phi=0.0, movable=None, start=None):
    """Minimise windowed energy (or smooth peak) of |AF|^2 under |r_i-r_j|>=D inside the disk.
    extra(r)->(v, dv/dr): added pair potential. phi: weight of the MIMO user term. movable: free elements."""
    Q = half_grid(K)
    i, j = np.triu_indices(N, 1)
    c0 = 2 * np.pi * ar.USER_R
    def gen(rng):
        p0 = (start or ar.poisson)(rng)
        free = np.ones(N, bool)
        if movable:
            free[:] = False; free[rng.choice(N, movable, replace=False)] = True
        def f(z, sharp):
            p = p0.copy(); p[free] = z.reshape(-1, 2)
            E = np.exp(1j * (Q @ p.T)); af = E.mean(1); pw = abs(af)**2
            if peak:
                mx = pw.max(); w = np.exp(sharp * (pw - mx) / mx)
                val, w = mx + mx / sharp * np.log(w.sum()), w / w.sum()
            else:
                val, w = pw.mean() * N, np.full(len(pw), N / len(pw))
            g = 2 * np.real((w * af.conj())[:, None] * 1j * E / N).T @ Q
            d = p[i] - p[j]; r = np.maximum(np.hypot(*d.T), 1e-6)
            dv = np.zeros_like(r)
            if extra:
                v, dv = extra(r); val += v.sum()
            if phi:
                ph, dph = 2 * ar.j1(c0 * r) / (c0 * r), -2 * ar.jv(2, c0 * r) / r
                val += phi * (ph**2).sum(); dv = dv + phi * 2 * ph * dph
            h = (dv / r)[:, None] * d
            np.add.at(g, i, h); np.add.at(g, j, -h)
            cv, cg = ar._constraints(p, False, 100 if not peak else 1)
            return val + cv, (g + cg)[free].ravel()
        z = p0[free].ravel()
        for sharp in ((10, 30, 100) if peak else (0,)):
            z = minimize(f, z, args=(sharp,), jac=True, method="L-BFGS-B", options={"maxiter": 250}).x
        p0[free] = z.reshape(-1, 2)
        return p0
    return gen

def bump(eps, r0, s=.12):                       # second length scale for the stealthy energy
    def f(r):
        v = eps * np.exp(-(r - r0)**2 / (2 * s * s))
        return v, -v * (r - r0) / (s * s)
    return f

# ---------- catalogue: name -> {setting: generator} ----------
hd = gibbs(np.zeros_like)
GROUPS = {
    "samplers": {
        "Poisson (baseline)": {"-": ar.poisson},
        "Matern II d=0.3": {"-": matern2()},
        "Mitchell best-candidate": {f"m={m}": mitchell(m) for m in (5, 20, 80)},
        "Lloyd / CVT": {f"it={k}": lloyd(k) for k in (1, 3, 10)},
        "sunflower": {"-": sunflower},
        "jittered hex": {f"s={s}": jitter_hex(s) for s in (.08, .15, .25, .4)},
        "spectral best-candidate": {f"K={K},p={w}": spectral_bc(K, w) for K in (1.9, 3.0) for w in (2, 8)},
    },
    "gibbs": {
        "hard disk d=0.5 (baseline)": {"-": hd},
        "Strauss (soft, R>d)": {f"eps={e},R={R}": gibbs(step(e, R)) for e in (.5, 1.5) for R in (.6, .75, .9)},
        "square well": {f"eps={e},R={R}": gibbs(step(-e, R)) for e in (.3, .7, 1.2) for R in (.6, .7)},
        "LJ-Gauss (2 scales)": {f"eps={e},r0={r}": gibbs(gauss(e, r)) for e in (1., 2.) for r in (.62, .9, 1.1)},
        "Dzugutov-like": {f"eps={e},R={R}": gibbs(dzug(e, R)) for e in (.5, 1.) for R in (.6, .7)},
        "hard disk + taper": {f"p={w}": taper(hd, w) for w in (.85, 1.15, 1.35)},
    },
    "gibbs03": {                                 # same families with a 0.3 core (0.5 alone hurts the narrow window)
        "hard disk d=0.3": {"-": gibbs(np.zeros_like, .3)},
        "Strauss, core 0.3": {f"eps={e},R={R}": gibbs(step(e, R), .3) for e in (.5, 1.5) for R in (.45, .6)},
        "square well, core 0.3": {f"eps={e},R={R}": gibbs(step(-e, R), .3) for e in (.3, .7) for R in (.4, .5)},
        "LJ-Gauss, core 0.3": {f"eps={e},r0={r}": gibbs(gauss(e, r), .3) for e in (1., 2.) for r in (.45, .6, .9)},
    },
    "optim": {
        "stealthy energy": {f"K={K}": optimise(K) for K in (1.33, 1.9, 2.4, 3.0)},
        "stealthy + 2nd scale": {f"K={K},eps={e}": optimise(K, extra=bump(e, .87)) for K in (1.9, 3.0) for e in (.001, .005, .02, .2)},
        "energy K=3 + MIMO Phi2": {f"w={w}": optimise(3.0, phi=w) for w in (.001, .01, .1, 1.)},
        "hybrid: move 12 of 61": {f"K={K}": optimise(K, peak=True, movable=12, start=hd) for K in (1.9, 3.0)},
    },
    "combo": {
        "spectral BC, refined": {f"K={K},p={w},m={m},d={d}": spectral_bc(K, w, m, d)
                                 for K in (1.9, 2.4, 3.0) for w in (8, 16) for m in (60, 200) for d in (.45,)},
        "spectral BC + move 12": {f"K={K}": optimise(K, peak=True, movable=12, start=spectral_bc(K, 8)) for K in (1.9, 3.0)},
        "hard disk + move 30": {f"K={K}": optimise(K, peak=True, movable=30, start=hd) for K in (1.9, 3.0)},
    },
}

def main(group, i):
    out = HERE / "out" / f"families_{group}{i}.csv"
    n_tune, n_test = (4, 12) if group == "optim" or (group == "combo" and i) else (8, 30)
    rows = [["family", "setting", "PSL_1.9_dB", "PSL_3_dB", "min_spacing", "samples"]]
    for name, settings in list(GROUPS[group].items())[i:i + 1]:
        tuned = {k: score(draws(g, 1, n_tune))[:2] for k, g in settings.items()} if len(settings) > 1 else {"-": (0, 0)}
        for k_window in (0, 1):                  # best setting for the narrow and for the wide window
            best = min(tuned, key=lambda k: tuned[k][k_window]) if len(settings) > 1 else next(iter(settings))
            if any(r[0] == name and r[1] == best for r in rows):
                continue
            rows.append([name, best, *np.round(score(draws(settings[best], 2, n_test)), 2).tolist(), n_test])
            print(*rows[-1], flush=True)
            with open(out, "w", newline="") as f:
                csv.writer(f).writerows(rows)

if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in GROUPS or not sys.argv[2].isdigit() or int(sys.argv[2]) >= len(GROUPS[sys.argv[1]]):
        sys.exit(__doc__)
    main(sys.argv[1], int(sys.argv[2]))
