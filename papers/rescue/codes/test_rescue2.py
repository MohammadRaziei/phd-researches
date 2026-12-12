"""Quick regression test of rescue2.py (a few seconds):  python test_rescue2.py"""
import numpy as np
from core import make_problem
from rescue2 import rescue2, beta_star

def test_beta_star():
    assert beta_star(0.0) == 1.0 and beta_star(0.3) == 1.0 and abs(beta_star(0.6) - 0.5) < 1e-12 and beta_star(1.0) == 0.5
    xs = np.linspace(0, 1, 201); b = np.array([beta_star(x) for x in xs]); assert (np.diff(b) <= 1e-12).all()      # monotone, continuous

def test_easy_one_pass():
    for seed in range(3):
        pr = make_problem(K=30, p=0.3, amp="flat", noise_snr_db=40, seed=seed)
        c, info = rescue2(pr); assert not info["second_pass"] and info["rho"] < 0.3 and info["stopped"]
        assert set(np.flatnonzero(c)) == set(np.flatnonzero(pr.c_true))

def test_hard_second_pass():
    hits = 0
    for seed in range(6):
        pr = make_problem(K=30, p=0.15, amp="flat", noise_snr_db=40, seed=seed)
        c, info = rescue2(pr); hits += int(info["second_pass"] and pr.snr(c) > 30)
    assert hits >= 2, hits          # the second pass rescues a good part of these problems (about 78% in the paper's protocol)

def test_one_pass_is_beta_min_one():
    pr = make_problem(K=30, p=0.15, amp="flat", noise_snr_db=40, seed=1); c, info = rescue2(pr, beta_min=1.0); assert not info["second_pass"]

if __name__ == "__main__":
    for f in (test_beta_star, test_easy_one_pass, test_hard_second_pass, test_one_pass_is_beta_min_one): f(); print("ok", f.__name__)
