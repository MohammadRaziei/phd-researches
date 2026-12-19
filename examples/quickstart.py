"""Minimal usage: estimate the number and directions of sparse targets without knowing K or the noise variance."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sparse_doa import FullArray, CompressiveRIS, estimate_doa, draw_angles

rng = np.random.default_rng(0)

# 1) Full 25-element array, one snapshot, 3 targets (two of them off the 2-degree grid), 15 dB
model = FullArray(M=25, step_deg=2.0)
truth = np.array([-12.5, 43.85, 76.8])
s = np.exp(2j * np.pi * rng.random(3))
sig2 = 3 / 10 ** (15 / 10)
y = model.eff(np.deg2rad(truth)) @ s + np.sqrt(sig2 / 2) * (rng.standard_normal(25) + 1j * rng.standard_normal(25))
th, k = estimate_doa(model, y, generator="omp")           # or generator="imat"
print("array : K_hat =", k, " angles [deg] =", np.round(np.rad2deg(th), 2), " truth =", truth)

# 2) Compressive RIS: 64 elements, only 48 random phase patterns, 7 random targets, 15 dB per measurement
ris = CompressiveRIS(N=64, T=48)
truth = draw_angles(7, rng)
s = np.exp(2j * np.pi * rng.random(7))
sig2 = 7 * 64 / 10 ** (15 / 10)
y = ris.eff(np.deg2rad(truth)) @ s + np.sqrt(sig2 / 2) * (rng.standard_normal(48) + 1j * rng.standard_normal(48))
th, k = estimate_doa(ris, y, generator="imat", kmax=12)
print("RIS   : K_hat =", k, " max |error| [deg] =", np.round(np.max(np.abs(np.rad2deg(th) - truth)), 3) if k == 7 else "K_hat != K")
