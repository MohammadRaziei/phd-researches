"""Optional support cap in SA-IMAT. Run from codes/: python3 cap_test.py"""
import numpy as np
from scipy.stats import norm
from sa_imat import solve
from scenarios import SCENARIOS, make


def rho_dt(d):  # Donoho-Tanner l1 weak transition k/m at d = m/N
    z = np.linspace(1e-4, 8, 80000)
    q = (1 + z * z) * norm.cdf(-z) - z * norm.pdf(z)
    return np.max((1 - 2 * q / d) / (1 + z * z - 2 * q))


for name, fac in [("none", None), ("K", 1.0), ("1.2K", 1.2), ("2K", 2.0), ("DT", "dt")]:
    for scn in ("S3a", "X2"):
        K, target = SCENARIOS[scn][0]["K"], SCENARIOS[scn][1]
        hits = []
        for sd in range(800000, 800200):
            prob = make(scn, sd)[0]
            k = None if fac is None else int(rho_dt(prob.p) * prob.m) if fac == "dt" else int(fac * K)
            hits.append(solve("sa", prob, None, 200, target, min_it=0, k_max=k)["hit"])
        print(name, scn, 100 * np.mean([h is not None for h in hits]), flush=True)
