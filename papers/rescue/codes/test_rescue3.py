"""Sanity tests for rescue3.py.  python test_rescue3.py"""
import numpy as np
from core import make_problem
from rescue2 import rescue2
from rescue3 import rescue3, rescue_h


def _pair(**kw):
    return make_problem(**kw), make_problem(**kw)


def test_event_beta_min_one_is_first_pass():
    """beta_min = 1 never lowers beta: same coefficients as RESCUE2's first pass (pairs may differ by 0.5 for an all-zero result)."""
    for kw in (dict(K=30, p=0.3), dict(K=60, p=0.3), dict(K=30, p=0.15), dict(K=30, p=0.7)):
        for L in (40, 10, None):
            for s in range(4):
                a, b = _pair(noise_snr_db=L, seed=s, amp="flat", **kw)
                with np.errstate(all="ignore"): c2, _ = rescue2(a, beta_min=1.0); c3, _ = rescue3(b, beta_min=1.0)
                assert np.allclose(c2, c3, atol=1e-9)
    print("ok test_event_beta_min_one_is_first_pass")


def test_gated_f_is_first_pass_on_easy_problems():
    """On an easy problem rho stays below the gate, so H must equal the plain first pass."""
    for s in range(6):
        a, b = _pair(K=30, p=0.3, amp="flat", noise_snr_db=40, seed=s)
        with np.errstate(all="ignore"): c2, _ = rescue2(a, beta_min=1.0); ch, _ = rescue_h(b)
        assert np.allclose(c2, ch, atol=1e-9)
    print("ok test_gated_f_is_first_pass_on_easy_problems")


if __name__ == "__main__":
    test_event_beta_min_one_is_first_pass(); test_gated_f_is_first_pass_on_easy_problems()
