"""ring_fix.py (disk) and its Rice + boundary part (square) on the cases already simulated for the proposal.
python revalidate.py   -> out/revalidate.txt ; run after validate.py and validate_square.py"""
import numpy as np
from scipy.optimize import brentq
import arrays as ar, predict as P, ring_fix as rf, size_test as st

def square(d, Q, n=ar.N_SQ, h=ar.H):            # sinc^2 mean pattern has no ring: Rice densities + boundary only
    step = .02
    t = np.arange(-Q, Q + step, step); u, v = np.meshgrid(t, t); q = np.hypot(u, v)
    keep = (np.maximum(abs(u), abs(v)) > 1 / (2 * h)) & (q <= Q) & ((v > 0) | ((v == 0) & (u > 0)))
    S = P.py_structure(n / (4 * h * h), d, q[keep]); W2 = (np.sinc(2 * h * u[keep]) * np.sinc(2 * h * v[keep]))**2
    S_edge = P.py_structure(n / (4 * h * h), d, np.array([Q]))[0]
    lam = 4 * np.pi**2 * h**2 / 3
    def excess(x):
        rho1, rho2 = st.densities(x, W2, S / n)
        edge = st.densities(x, 0, S_edge / n)[0] * np.pi * Q + st.densities(x, 0, P.py_structure(n / (4*h*h), d, np.array([1/(2*h)]))[0] / n)[0] * 2 / h
        return (lam * rho2).sum() * step**2 + np.sqrt(lam) * edge / 2 - np.log(2)
    xs = np.geomspace(1e-4, 1, 80)
    lo = max(i for i, x in enumerate(xs) if excess(x) > 0)
    return 10 * np.log10(brentq(excess, xs[lo], xs[lo + 1]))

def report(name, old, new, sim):
    for label, p in (("old", old), ("new", new)):
        e = np.array(p) - np.array(sim)
        print(f"{name:8s} {label}: cases {len(e)}, mean {e.mean():+.2f}, mean |err| {abs(e).mean():.2f}, max {abs(e).max():.2f} dB")

rows = [l.split() for l in open("out/validate.txt") if l.split() and l.split()[0].isdigit()]
new = []
for r in rows:
    n, dbar, d, w = int(r[0]), float(r[1]), float(r[2]), float(r[4])
    eta = float(r[3]); d = dbar * np.sqrt(4 * eta / np.pi); a = dbar * np.sqrt(n / np.pi)
    new.append(rf.predict(a, n, d, w, rho=1 / dbar**2))
report("disk", [float(r[5]) for r in rows], new, [float(r[6]) for r in rows])
for r, p in zip(rows, new):
    print(*r[:5], "old", r[5], "new", round(p, 2), "sim", r[6])
sq = [l.split() for l in open("out/validate_square.txt") if l.strip()[:1] == "0"]
report("square", [float(r[3]) for r in sq], [square(ar.DBAR * np.sqrt(4 * float(r[1]) / np.pi), float(r[2])) for r in sq], [float(r[4]) for r in sq])
print("\nproposal table (N=61): d window predicted_new")
for d, w in ((0, 1.9), (.25, 1.9), (.35, 1.9), (.45, 1.9), (.45, 3.0)):
    print(d, w, round(rf.predict(ar.A, ar.N_DISK, d, w), 2))
for w in (1.9, 3.0):
    ds = np.arange(0, .4501, .025)
    for label, f in (("old", lambda d: P.predict(d, w)), ("new", lambda d: rf.predict(ar.A, ar.N_DISK, d, w))):
        v = [f(d) for d in ds]; k = int(np.argmin(v))
        print(f"window {w} {label}: best d={ds[k]:.3f} PSL {v[k]:.2f}, Poisson {v[0]:.2f}")
