"""Square-aperture check of predict.predict_square.  python validate_square.py"""
import numpy as np
import arrays as ar, predict as P
err = []
print("r_min  eta  window  predicted  simulated  error")
rng = np.random.default_rng(77)
for eta in (0.0, 0.25, 0.45):
    d = ar.DBAR * np.sqrt(4 * eta / np.pi)
    sim = np.median([ar.pattern(P.hard_core_square(rng, d), True, (1.9, 3.0))[:2] for _ in range(40)], 0)
    for w, s in zip((1.9, 3.0), sim):
        p = P.predict_square(d, w); err.append(p - s)
        print(f"{d:5.2f} {eta:4.2f} {w:6.1f} {p:10.2f} {s:10.2f} {p - s:6.2f}", flush=True)
e = np.array(err); print(f"mean |error| {abs(e).mean():.2f} dB, max {abs(e).max():.2f} dB")
