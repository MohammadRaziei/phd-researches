"""Predicted vs simulated PSL quantiles (disk, N=61, hard-core d=0.30, window 1.9).  python validate_tail.py"""
import numpy as np
import arrays as ar, predict as P
rng = np.random.default_rng(3)
sim = np.array([ar.pattern(P.hard_core(rng, 0.30), windows=(1.9,))[0] for _ in range(300)])
print("prob  predicted  simulated")
for pr in (.05, .25, .5, .75, .95):
    print(f"{pr:4.2f} {P.predict(0.30, 1.9, pr):10.2f} {np.quantile(sim, pr):10.2f}")
