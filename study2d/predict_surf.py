"""PSL predictor on curved surfaces: the Euler-characteristic count of predict.py on the hemisphere of directions.
No Monte Carlo over arrays: mean, variance and gradient covariance of the pattern are surface integrals.
python predict_surf.py SHAPE   -> appended to out/predict_surf.csv (prediction vs 150 simulated layouts)
ponytail: Percus-Yevick on the local tangent plane, Gaussian field, no boundary term, no blockage;
upgrade: surface structure factor, Lipschitz-Killing boundary terms."""
import csv, sys
import numpy as np
from scipy.optimize import brentq
import arrays as ar
import surfaces as sf
from predict import py_structure

SHAPES = {"flat disk": (sf.SHAPES["dome"][0], sf.flat), "dome": sf.SHAPES["dome"],
          "deep dome": (sf.SHAPES["dome"][0], lambda x, y: 1.0 * (1 - x * x - y * y)),
          "saddle": sf.SHAPES["saddle"], "wavy": sf.SHAPES["wavy"]}
BEAMS = {"broadside": (0, 0.0), "steer 30": (1, np.pi / 6)}       # index in surfaces.directions, tilt
N, D = ar.N_DISK, .3

def moments(surf, tilt, hard, flat):
    """Mean power, fluctuation variance and sqrt(det Lambda) dtheta dphi on a (theta, phi) grid."""
    x, n = surf.sample(np.random.default_rng(0), 6000)
    u0 = np.array([np.sin(tilt), 0, np.cos(tilt)])
    nt, nph = 60, 144
    th = (np.arange(nt) + .5) * np.pi / 2 / nt
    ph = (np.arange(nph) + .5) * 2 * np.pi / nph
    T, F = (a.ravel() for a in np.meshgrid(th, ph, indexing="ij"))
    u = np.c_[np.sin(T) * np.cos(F), np.sin(T) * np.sin(F), np.cos(T)]
    dT = np.c_[np.cos(T) * np.cos(F), np.cos(T) * np.sin(F), -np.sin(T)]
    dF = np.c_[-np.sin(T) * np.sin(F), np.sin(T) * np.cos(F), 0 * T]
    q = u - u0
    q_grid = np.linspace(0, 2.5, 500)
    S_table = py_structure(N / sf.AREA, D, q_grid) if hard else np.ones_like(q_grid)
    g0 = np.sqrt(np.clip(n @ u0, 0, None)).mean()
    mean2, var, vol = (np.empty(len(u)) for _ in range(3))
    for a in range(0, len(u), 500):
        s = slice(a, a + 500)
        g = np.sqrt(np.clip(u[s] @ n.T, 0, None))
        m = (g * np.exp(2j * np.pi * q[s] @ x.T)).mean(1) / g0
        q_tan = np.sqrt(np.clip((q[s]**2).sum(1)[:, None] - (q[s] @ n.T)**2, 0, None))
        w = g**2 * np.interp(q_tan, q_grid, S_table)
        mean2[s] = abs(m)**2
        var[s] = w.mean(1) / (N * g0**2) - (0 if hard else mean2[s] / N)
        w = w / w.sum(1, keepdims=True)
        pa, pb = 2 * np.pi * dT[s] @ x.T, 2 * np.pi * dF[s] @ x.T
        pa -= (w * pa).sum(1, keepdims=True); pb -= (w * pb).sum(1, keepdims=True)
        det = (w * pa**2).sum(1) * (w * pb**2).sum(1) - (w * pa * pb).sum(1)**2
        vol[s] = np.sqrt(np.clip(det, 0, None)) * (np.pi / 2 / nt) * (2 * np.pi / nph)
    keep = np.linalg.norm(q - (q @ u0)[:, None] * u0, axis=1) > .61 / ar.A     # outside the main lobe
    if flat and tilt == 0:
        vol = vol / 2                              # |AF(u)| = |AF(-u)|: peaks come in identical pairs
    return mean2[keep], var[keep], vol[keep]

def quantile(mom, prob):
    mean2, var, vol = mom
    def excess(x):
        t = np.maximum(x - mean2, 1e-9) / var
        return (vol / (2 * np.pi) * np.maximum(2 * t - 1, 0) * np.exp(-t)).sum() + np.log(prob)
    xs = np.geomspace(1e-4, 1, 80)
    lo = max(i for i, v in enumerate(xs) if excess(v) > 0)
    return 10 * np.log10(brentq(excess, xs[lo], xs[lo + 1]))

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in SHAPES:
        sys.exit(f"{__doc__}\nSHAPE: {', '.join(SHAPES)}")
    name = sys.argv[1]
    surf = sf.Surface(*SHAPES[name])
    for hard in (False, True):
        X = []
        for i in range(150):
            rng = np.random.default_rng([7, i])
            X.append(sf.layout(surf, True, rng, D, False) if hard else surf.sample(rng, N))
        for beam, (k, tilt) in BEAMS.items():
            sim = np.quantile([sf.psl(x, n, True, only=slice(k, k + 1)) for x, n in X], (.1, .5, .9))
            mom = moments(surf, tilt, hard, name == "flat disk")
            pred = np.array([quantile(mom, p) for p in (.1, .5, .9)])
            row = [name, "hard core 0.3" if hard else "iid", beam, *np.round(pred, 2).tolist(),
                   *np.round(sim, 2).tolist(), round(float(pred[1] - sim[1]), 2)]
            print(*row, flush=True)
            with open(ar.__file__.replace("arrays.py", "out/predict_surf.csv"), "a", newline="") as f:
                csv.writer(f).writerow(row)
