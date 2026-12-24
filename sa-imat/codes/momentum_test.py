"""Momentum factor of SA-IMAT: 2b/(1+b^2) (Chebyshev, used) against 2b/(1+b) and b. Run from codes/."""
import numpy as np
import sa_imat
from scenarios import SCENARIOS, make

original = sa_imat.step_params
MAPS = {"cheb": lambda b: 2 * b / (1 + b * b), "2b/(1+b)": lambda b: 2 * b / (1 + b), "b": lambda b: b}


def with_map(f):
    def step_params(method, p, s, eta=0.85):
        step, bt, rho = original(method, p, s, eta)
        gamma, new = step / (eta * (1 + bt)), f(rho ** 2)
        return eta * (1 + new) * gamma, new, rho
    return step_params


for scn, (_, target) in SCENARIOS.items():
    row = [scn]
    for name, f in MAPS.items():
        sa_imat.step_params = with_map(f)
        hits = [sa_imat.solve("sa", make(scn, sd)[0], None, 200, target, min_it=0)["hit"] for sd in range(600000, 600200)]
        row.append(f"{name}: {100 * np.mean([h is not None for h in hits]):.0f}% {np.mean([h or 200 for h in hits]):.1f}")
    print(*row, sep=" | ", flush=True)
