"""Does the Euler-characteristic PSL formula work with a *measured* spectrum (spectral best-candidate)?
S is measured on seed 4, PSL quantiles are simulated on seed 5.  python validate_bc.py [INDEX]
ponytail: isotropic (radially averaged) mean and variance, Gaussian field; upgrade: S(u,v), skewness/kurtosis."""
import sys
import numpy as np
from scipy.optimize import brentq
import arrays as ar
import families as fm

CASES = [("hard disk d=0.3 (control)", fm.gibbs(np.zeros_like, .3)),
         ("spectral BC K=1.9 p=8", fm.spectral_bc(1.9, 8, 200)),
         ("spectral BC K=2.4 p=8", fm.spectral_bc(2.4, 8, 200)),
         ("spectral BC K=3 p=16", fm.spectral_bc(3.0, 16, 200)),
         ("spectral BC K=3 p=2", fm.spectral_bc(3.0, 2, 200)),
         ("hybrid: hard disk + move 45", fm.optimise(3.0, peak=True, movable=45, start=fm.hd))]

def spectrum(X, q):
    """Radial mean-pattern power and fluctuation variance of AF at radii q, over layouts X."""
    th = np.arange(24) * np.pi / 24
    Q = 2 * np.pi * (q[:, None, None] * np.c_[np.cos(th), np.sin(th)]).reshape(-1, 2)
    af = np.array([np.exp(1j * Q @ p.T).mean(1) for p in X])
    mean2 = abs(af.mean(0))**2
    var = af.var(0, ddof=1)
    return mean2.reshape(len(q), -1).mean(1), var.reshape(len(q), -1).mean(1), (2 * np.pi)**2 * (X**2).mean()

def predict(sp, q, window, prob):
    mean2, var, lam = sp
    k = q <= window
    def excess(x):
        t = np.maximum(x - mean2[k], 1e-9) / var[k]
        density = lam / (2 * np.pi) * np.maximum(2 * t - 1, 0) * np.exp(-t)
        return np.trapezoid(density * np.pi * q[k], q[k]) + np.log(prob)
    xs = np.geomspace(1e-4, 1, 60)
    lo = max(i for i, x in enumerate(xs) if excess(x) > 0)
    return 10 * np.log10(brentq(excess, xs[lo], xs[lo + 1]))

if __name__ == "__main__":
    if len(sys.argv) > 2 or (len(sys.argv) == 2 and sys.argv[1] not in map(str, range(len(CASES)))):
        sys.exit(__doc__)
    q = np.linspace(.61 / ar.A, 3.0, 200)
    for name, gen in ([CASES[int(sys.argv[1])]] if len(sys.argv) == 2 else CASES):
        n = 40 if "hybrid" in name else 200
        S = np.array(fm.draws(gen, 4, n))
        sim = np.array([ar.pattern(p)[:2] for p in fm.draws(gen, 5, n)])
        for label, m in (("all", n), ("20", 20)):
            sp = spectrum(S[:m], q)
            for w, window in enumerate((1.9, 3.0)):
                pred = [predict(sp, q, window, pr) for pr in (.1, .5, .9)]
                real = np.quantile(sim[:, w], (.1, .5, .9))
                print(f"{name}|S from {m}|{window}|pred {np.round(pred, 2)}|sim {np.round(real, 2)}|err {np.round(pred - real, 2)}", flush=True)
