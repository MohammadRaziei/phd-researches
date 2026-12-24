"""SA-IMAT without and with the Donoho-Tanner support cap. Run from codes/: python3 cap_test.py"""
import json
import numpy as np
from sa_imat import solve
from scenarios import SCENARIOS, TEST_SEEDS, make


def rates(scn, seeds, cap):
    hits = []
    for sd in seeds:
        prob, target = make(scn, sd)
        hits.append(solve("sa", prob, None, 200, target, min_it=0, cap=cap)["hit"])
    return 100 * np.mean([h is not None for h in hits]), np.mean([h or 200 for h in hits])


for scn in list(SCENARIOS):
    print(scn, *("succ %.0f it %.1f" % rates(scn, TEST_SEEDS, cap) for cap in (False, True)), sep=" | ")

up = down = same = 0
for key, cell in json.load(open("phase_results.json")).items():   # grid of run_phase.py
    p, rho = map(float, key.split("|"))
    SCENARIOS["P" + key] = (dict(K=cell["K"], p=p), 40)
    a, b = (rates("P" + key, range(300000, 300020), cap)[0] for cap in (False, True))
    up, down, same = up + (b > a), down + (b < a), same + (a == b)
    if a != b: print(f"p={p} rho={rho}: {a:.0f} -> {b:.0f}")
print("phase cells: up", up, "down", down, "same", same)
