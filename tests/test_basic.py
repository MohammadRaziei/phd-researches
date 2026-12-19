"""Sanity checks.  Run with:  python tests/test_basic.py   (or pytest)."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sparse_doa import (steer, steer_deriv, FullArray, CompressiveRIS, imat_path, omp_path,
                        estimate_doa, draw_angles, scores, lnC)


def test_steer_derivative_matches_finite_difference():
    m, th, h = np.arange(16), np.deg2rad(np.array([-30.0, 12.0, 55.0])), 1e-6
    fd = (steer(th + h, m) - steer(th - h, m)) / (2 * h)
    assert np.allclose(steer_deriv(th, m), fd, atol=1e-6)


def test_models_are_consistent():
    fa, ris = FullArray(25), CompressiveRIS(N=64, T=24)
    assert fa.A0.shape == (25, 90) and ris.A0.shape == (24, 180)
    assert np.allclose(np.linalg.norm(fa.An, axis=0), 1) and np.allclose(np.linalg.norm(ris.An, axis=0), 1)
    assert np.allclose(fa.eff(fa.thg), fa.A0)


def test_noiseless_off_grid_target_is_refined_below_grid_spacing():
    model = FullArray(25)
    truth = np.deg2rad(np.array([43.85]))
    y = (model.eff(truth) @ np.array([1.0 + 0j]))
    for fn in (imat_path, omp_path):
        th = fn(model, y, 3)[0]
        assert abs(np.rad2deg(th[0]) - 43.85) < 1e-3, fn.__name__


def test_pipeline_finds_k_on_an_easy_case():
    model = FullArray(25)
    rng = np.random.default_rng(0)
    truth = np.array([-12.5, 43.85, 76.8])
    ok = 0
    for _ in range(20):
        s = np.exp(2j * np.pi * rng.random(3))
        sig2 = 3 / 10 ** (20 / 10)
        y = model.eff(np.deg2rad(truth)) @ s + np.sqrt(sig2 / 2) * (rng.standard_normal(25) + 1j * rng.standard_normal(25))
        for gen in ("imat", "omp"):
            th, k = estimate_doa(model, y, gen)
            ok += (k == 3 and np.all(np.abs(np.rad2deg(th) - truth) < 1.0))
    assert ok >= 36, ok          # >= 90 % of 40 runs at 20 dB


def test_draw_angles_respects_separation():
    rng = np.random.default_rng(1)
    for K in (4, 7, 10):
        a = draw_angles(K, rng)
        assert np.all(np.diff(a) >= 8.0 - 1e-9) and a.min() >= -70 and a.max() <= 70


def test_order_scores_shapes():
    ks = np.arange(1, 6)
    s = scores(np.linspace(5, 1, 5), ks, M=25, G=90, gamma=1.5)
    assert all(v.shape == (5,) for v in s.values()) and lnC(90, 3) > 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
