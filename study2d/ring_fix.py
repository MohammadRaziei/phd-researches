"""Fix for the small-window / large-array bias: the first mean sidelobe is a ring (Euler characteristic 0), which
the area count misses. P(PSL <= x) = P(ring) * P(rest):
  ring: circle of radius 5.136/(2 pi a) (first Airy sidelobe), P = F * exp(-rho_1 * half length / F), F = Rice CDF
  rest: q beyond the second null 7.016/(2 pi a), area + boundary terms. No fitted parameter.
ponytail: ring treated as one circle (no radial freedom); upgrade: maxima density of the non-central field.
python ring_fix.py   -> out/ring_fix.csv (flat disk, medians)"""
import csv
import numpy as np
from scipy.optimize import brentq
from scipy.special import j1
from scipy.stats import rice
import arrays as ar
import size_test as st
from predict import py_structure

def predict(a, n, d, Q, prob=.5, rho=st.RHO):
    ring, edge = 5.136 / (2 * np.pi * a), 7.016 / (2 * np.pi * a)
    q = np.r_[ring, np.linspace(edge, Q, 600)]
    var = py_structure(rho, d, q) / n
    W2 = (2 * j1(2 * np.pi * q * a) / (2 * np.pi * q * a))**2
    lam = (np.pi * a)**2
    def excess(x):
        rho1, rho2 = st.densities(x, W2, var)
        F = rice.cdf(np.sqrt(2 * x / var[0]), np.sqrt(2 * W2[0] / var[0]))
        if F < 1e-12:
            return 1e9
        count = -np.log(F) + np.sqrt(lam) * rho1[0] * np.pi * ring / F
        count += np.trapezoid(lam * rho2[1:] * np.pi * q[1:], q[1:])
        count += sum(np.sqrt(lam) * rho1[k] * np.pi * q[k] / 2 for k in (1, -1))
        return count + np.log(prob)
    xs = np.geomspace(1e-4, 1, 120)
    lo = max(i for i, x in enumerate(xs) if excess(x) > 0)
    return 10 * np.log10(brentq(excess, xs[lo], xs[lo + 1]))

if __name__ == "__main__":
    old = {(r["layout"], r["a"], r["Q"]): r for r in csv.DictReader(open(ar.__file__.replace("arrays.py", "out/size_test.csv")))}
    rows = [["layout", "a", "Q", "sim_dB", "old_dB", "new_dB", "err_old", "err_new"]]
    for (lay, a, Q), r in old.items():
        a_, Q_ = (ar.A if a == "2.64" else float(a)), float(Q)
        if Q_ <= 7.016 / (2 * np.pi * a_) + .1:              # window holds only the ring
            continue
        p, s = predict(a_, int(r["N"]), float(lay[2:]), Q_), float(r["sim_dB"])
        o = float(r["area_dB"])
        rows.append([lay, a, Q, s, o, round(p, 2), round(o - s, 2), round(p - s, 2)])
        print(*rows[-1], flush=True)
    csv.writer(open(ar.__file__.replace("arrays.py", "out/ring_fix.csv"), "w", newline="")).writerows(rows)
    e = np.array([r[6:] for r in rows[1:]], float)
    print("mean |err| old/new", np.round(np.nanmean(abs(e), 0), 2), "max", np.round(np.nanmax(abs(e), 0), 2))
