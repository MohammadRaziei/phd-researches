"""The same greedy + re-placement rule on odd planar shapes and curved surfaces (N=61, equal area).
python surfaces.py SHAPE   -> appended to out/surfaces.csv, layout saved in data/surf_SHAPE.npy
Planar shapes: isotropic elements, window |q|<=3. Curved: element gain sqrt(cos) about the local normal,
worst case over broadside and four 30-degree steering directions, visible hemisphere.
ponytail: p=16 and sweeps=5 taken from the disk study (no per-shape tuning); no coupling, no blockage."""
import csv, sys
import numpy as np
import arrays as ar

N, AREA, P = ar.N_DISK, np.pi * ar.A**2, 16
flat = lambda x, y: 0 * x
SHAPES = {   # name: (inside(x, y), height z(x, y))
    "star":    (lambda x, y: np.hypot(x, y) < 1 + .35 * np.cos(5 * np.arctan2(y, x)), flat),
    "L-shape": (lambda x, y: (abs(x) < 1) & (abs(y) < 1) & ~((x > 0) & (y > 0)), flat),
    "annulus": (lambda x, y: (np.hypot(x, y) < 1) & (np.hypot(x, y) > .6), flat),
    "dome":    (lambda x, y: np.hypot(x, y) < 1, lambda x, y: .6 * (1 - x * x - y * y)),
    "saddle":  (lambda x, y: np.hypot(x, y) < 1, lambda x, y: .4 * (x * x - y * y)),
    "wavy":    (lambda x, y: np.hypot(x, y) < 1, lambda x, y: .15 * np.sin(4 * x) * np.cos(3 * y)),
}

class Surface:
    """Unit-size graph z=f(x,y) over a domain, scaled so that its true area equals AREA."""
    def __init__(self, inside, f):
        self.inside, self.f = inside, f
        x, y = np.random.default_rng(0).uniform(-1.4, 1.4, (2, 400000))
        m = inside(x, y)
        j = self.jac(x[m], y[m])
        self.scale = np.sqrt(AREA / (2.8**2 * m.mean() * j.mean()))
        self.jmax = j.max() * 1.02

    def grad(self, x, y, h=1e-5):
        return ((self.f(x + h, y) - self.f(x - h, y)) / (2 * h), (self.f(x, y + h) - self.f(x, y - h)) / (2 * h))

    def jac(self, x, y):
        gx, gy = self.grad(x, y)
        return np.sqrt(1 + gx**2 + gy**2)

    def sample(self, rng, n):
        """n points uniform in surface area, as (positions, unit normals)."""
        got = np.empty((0, 2))
        while len(got) < n:
            x, y = rng.uniform(-1.4, 1.4, (2, 8 * n))
            k = self.inside(x, y) & (rng.uniform(0, self.jmax, 8 * n) < self.jac(x, y))
            got = np.vstack([got, np.c_[x[k], y[k]]])
        x, y = got[:n].T
        gx, gy = self.grad(x, y)
        nv = np.c_[-gx, -gy, np.ones(n)]
        return self.scale * np.c_[x, y, self.f(x, y)], nv / np.linalg.norm(nv, axis=1, keepdims=True)

def directions(curved, window=3.0, step=None):
    """Beams: list of (u0, q = u - u0, u) sample sets for the design score or the evaluation grid."""
    if not curved:
        h = step or 1 / (5 * ar.A)
        t = h * np.arange(-int(window / h), int(window / h) + 1)
        u, v = np.meshgrid(t, t)
        q = np.c_[u.ravel(), v.ravel(), 0 * u.ravel()]
        return [(np.array([0., 0, 1]), q, None, len(t))]
    h = step or .08
    t = h * np.arange(-int(1 / h + 1e-9), int(1 / h + 1e-9) + 1)
    u, v = (m.ravel() for m in np.meshgrid(t, t))
    uu = np.c_[u, v, np.sqrt(np.clip(1 - u * u - v * v, 0, None))]
    s, c = .5, np.cos(np.pi / 6)
    return [(u0, uu - u0, uu, len(t)) for u0 in np.array([[0, 0, 1], [s, 0, c], [-s, 0, c], [0, s, c], [0, -s, c]])]

def fields(x, n, beams):
    """Per element and beam: complex contribution at every direction, and gain toward the steering direction."""
    out = []
    for u0, q, u, _ in beams:
        E = np.exp(2j * np.pi * x @ q.T)
        if u is None:
            out.append((E, np.ones(len(x))))
        else:
            out.append((E * np.sqrt(np.clip(n @ u.T, 0, None)), np.sqrt(np.clip(n @ u0, 0, None))))
    return out

def layout(surf, curved, rng, d, greedy, sweeps=5, m=200):
    beams = directions(curved)
    keep = []                     # design region: outside the main lobe and, on curved surfaces, visible
    for u0, q, u, _ in beams:
        r = np.linalg.norm(q[:, :2], axis=1)
        k = r > .61 / ar.A
        k &= (r <= 3.0) if u is None else (np.hypot(*u[:, :2].T) <= 1)
        keep.append((u0, q[k], None if u is None else u[k], _))
    beams = keep
    for _restart in range(50):
        x, nv = surf.sample(rng, 1)
        fail = 0
        S = [E[0] for E, g in fields(x, nv, beams)]
        W = [g[0] for E, g in fields(x, nv, beams)]
        while len(x) < N and fail < 100:
            c, cn = surf.sample(rng, m if greedy else 20)
            ok = np.linalg.norm(c[:, None] - x[None], axis=2).min(1) >= d
            if not ok.any():
                fail += 1
                continue
            c, cn = c[ok], cn[ok]
            F = fields(c, cn, beams) if greedy else None
            k = np.argmin(sum((abs(s + E)**P).sum(1) / (w + g)**P for s, w, (E, g) in zip(S, W, F))) if greedy else 0
            if greedy:
                S = [s + E[k] for s, (E, g) in zip(S, F)]
                W = [w + g[k] for w, (E, g) in zip(W, F)]
            x, nv = np.vstack([x, c[k]]), np.vstack([nv, cn[k]])
        if len(x) == N:
            break
    else:
        raise RuntimeError(f"could not place {N} elements with spacing {d}")
    for _ in range(sweeps if greedy else 0):
        for i in rng.permutation(N):
            c, cn = surf.sample(rng, m)
            ok = np.linalg.norm(c[:, None] - np.delete(x, i, 0)[None], axis=2).min(1) >= d
            c, cn = np.vstack([x[i], c[ok]]), np.vstack([nv[i], cn[ok]])
            F, old = fields(c, cn, beams), fields(x[i:i + 1], nv[i:i + 1], beams)
            S = [s - E[0] for s, (E, g) in zip(S, old)]
            W = [w - g[0] for w, (E, g) in zip(W, old)]
            k = np.argmin(sum((abs(s + E)**P).sum(1) / (w + g)**P for s, w, (E, g) in zip(S, W, F)))
            S = [s + E[k] for s, (E, g) in zip(S, F)]
            W = [w + g[k] for w, (E, g) in zip(W, F)]
            x[i], nv[i] = c[k], cn[k]
    return x, nv

def psl(x, nv, curved, only=None):
    """Worst sidelobe (dB) over the beams; the main lobe is flood-filled downhill from the beam direction."""
    worst = 0
    for u0, q, u, side in directions(curved, step=.02 if curved else 1 / (10 * ar.A))[only or slice(None)]:
        (E, g), = fields(x, nv, [(u0, q, u, side)])
        P2 = (abs(E.sum(0) / g.sum())**2).reshape(side, side)
        vis = np.ones_like(P2, bool) if u is None else (np.hypot(*u[:, :2].T) <= 1).reshape(side, side)
        main = np.zeros_like(vis)
        i, j = divmod(int(np.argmin(np.linalg.norm(q, axis=1))), side)
        while True:                       # climb to the beam peak (element gain can shift it off u0)
            near = [(a, b) for a in (i - 1, i, i + 1) for b in (j - 1, j, j + 1) if 0 <= a < side and 0 <= b < side and vis[a, b]]
            a, b = max(near, key=lambda t: P2[t])
            if P2[a, b] <= P2[i, j]:
                break
            i, j = a, b
        main[i, j] = True
        while True:
            new = main.copy()
            for axis in (0, 1):
                for shift in (1, -1):
                    new |= np.roll(main, shift, axis) & (P2 <= np.roll(P2, shift, axis) + 1e-12) & vis
            if (new == main).all():
                break
            main = new
        worst = max(worst, P2[vis & ~main & ((u is not None) | (np.linalg.norm(q, axis=1).reshape(side, side) <= 3))].max())
    return 10 * np.log10(worst)

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in SHAPES:
        sys.exit(f"{__doc__}\nSHAPE: {', '.join(SHAPES)}")
    name = sys.argv[1]
    surf, curved = Surface(*SHAPES[name]), name in ("dome", "saddle", "wavy")
    for label, d, greedy in (("random d=0.3", .3, False), ("greedy+sweeps d=0.45", .45, True)):
        X = [layout(surf, curved, np.random.default_rng([3, i]), d, greedy) for i in range(8)]
        v = [psl(x, n, curved) for x, n in X]
        row = [name, label, round(float(np.median(v)), 2), round(float(min(v)), 2), round(float(max(v)), 2), len(v)]
        print(*row, flush=True)
        with open(ar.__file__.replace("arrays.py", "out/surfaces.csv"), "a", newline="") as f:
            csv.writer(f).writerow(row)
    np.save(ar.__file__.replace("arrays.py", f"data/surf_{name}.npy"), np.hstack(X[0]))
