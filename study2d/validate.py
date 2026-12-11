"""predict.py on other N, densities and r_min, none used to build it.  python validate.py"""
import numpy as np
import arrays as ar, predict as P

err = []
print("   N  dbar  r_min  eta  window  predicted  simulated  error")
for N, dbar, trials in ((31, .6, 80), (127, .6, 40), (253, .6, 20), (61, 1.0, 50), (127, .8, 40)):
    ar.N_DISK, ar.A = N, dbar * np.sqrt(N / np.pi)
    for eta in (0.0, 0.25, 0.45):
        d = dbar * np.sqrt(4 * eta / np.pi)        # eta = pi d^2 rho / 4, rho = 1 / dbar^2
        rng = np.random.default_rng(1000 + N)
        sim = np.median([ar.pattern(P.hard_core(rng, d), windows=(1.9, 3.0))[:2] for _ in range(trials)], 0)
        for w, s in zip((1.9, 3.0), sim):
            p = P.predict(d, w)
            err.append(p - s)
            print(f"{N:4d} {dbar:5.1f} {d:6.2f} {eta:4.2f} {w:7.1f} {p:10.2f} {s:10.2f} {p - s:6.2f}", flush=True)
e = np.array(err)
print(f"cases {len(e)}: mean error {e.mean():+.2f} dB, mean |error| {abs(e).mean():.2f} dB, max |error| {abs(e).max():.2f} dB")
