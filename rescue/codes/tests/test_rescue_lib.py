"""Tests of rescue_lib.  Run from ``codes/``:  python -m pytest tests -q"""
import numpy as np
import pytest

import rescue_lib as rl
from rescue_lib.bases import get_basis
from rescue_lib.cg import cg_on_support
from rescue_lib.rescue import RescueConfig, beta_star, smoothstep, threshold_constant


def easy(seed=0, snr=None):
    return rl.SCENARIOS["S1"].make(seed, snr)


# --- operators and cost counting ---------------------------------------------------------------------------
def test_bases_are_orthonormal():
    for name, n in (("dct", 64), ("dht", 64), ("hadamard", 64), ("rand", 32)):
        synthesis, analysis = get_basis(name, n)
        x = np.random.default_rng(0).normal(size=n)
        assert np.allclose(analysis(synthesis(x)), x)
        assert np.isclose(np.linalg.norm(synthesis(x)), np.linalg.norm(x))


def test_pair_counting():
    prob = easy()
    c = np.zeros(prob.N)
    prob.reset_cost()
    prob.forward(c); prob.adjoint(prob.y)
    assert prob.pairs == 1.0
    prob.gradient(c)
    assert prob.pairs == 2.0
    prob.gram_apply(np.arange(5), np.ones(5))
    assert prob.pairs == 3.0


def test_instances_are_reproducible():
    a, b = easy(3, 20), easy(3, 20)
    assert np.array_equal(a.y, b.y) and np.array_equal(a.mask, b.mask) and a.sigma == b.sigma
    assert not np.array_equal(a.y, easy(4, 20).y)


def test_input_snr_is_as_requested():
    prob = easy(1, 20)
    clean = prob.mask * get_basis("dct", prob.N)[0](prob.c_true)
    realised = 10 * np.log10(np.sum(clean ** 2) / np.sum((prob.y - clean) ** 2))
    assert abs(realised - 20) < 1.0


# --- the pieces of the method --------------------------------------------------------------------------------
def test_lemma1_richardson_converges_on_fixed_support():
    prob = easy()
    idx = np.flatnonzero(prob.c_true)
    f = np.column_stack([prob.gram_apply(idx, e) for e in np.eye(len(idx))])
    b = prob.adjoint(prob.y)[idx]
    x_ls = np.linalg.solve(f, b)
    lam = 1.0 / np.linalg.eigvalsh(f).max()
    x = np.zeros(len(idx))
    for _ in range(400):
        x = x + lam * (b - f @ x)
    assert np.allclose(x, x_ls, atol=1e-6)


def test_cg_solves_the_normal_equations():
    prob = easy()
    idx = np.flatnonzero(prob.c_true)
    b = prob.adjoint(prob.y)[idx]
    x, r, _ = cg_on_support(prob, idx, np.zeros(len(idx)), b, 1e-10, 200, np.linalg.norm(b))
    assert np.allclose(x, prob.c_true[idx], atol=1e-6) and np.linalg.norm(r) < 1e-8


def test_threshold_constant():
    prob = easy()
    expected = np.sqrt(2 * np.log(1024)) * np.sqrt((1 - prob.p) / 1024)
    assert np.isclose(threshold_constant(prob), expected)
    dense = rl.SCENARIOS["H3"].make(0)
    assert np.isclose(threshold_constant(dense), np.sqrt(2 * np.log(1024)) * np.sqrt(0.7 / 1024))


def test_smoothstep_and_beta_star():
    assert smoothstep(-1) == 0 and smoothstep(2) == 1 and np.isclose(smoothstep(0.5), 0.5)
    cfg = RescueConfig()
    assert beta_star(0.0) == 1.0 and beta_star(0.3) == 1.0 and np.isclose(beta_star(0.6), cfg.beta_min)
    assert np.isclose(beta_star(0.45), 1 - (1 - cfg.beta_min) * 0.5)
    grid = np.linspace(0, 1, 200)
    values = [beta_star(r) for r in grid]
    assert all(a >= b - 1e-12 for a, b in zip(values, values[1:]))       # non-increasing


# --- the algorithms ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(3))
def test_noise_free_exact_support(seed):
    prob = easy(seed)
    for fn in (rl.rescue_1p, rl.rescue):
        res = fn(prob)
        assert res.stopped
        assert set(np.flatnonzero(res.c)) == set(np.flatnonzero(prob.c_true))
        assert prob.snr(res.c) > 40


def test_cost_ordering_and_pass_structure():
    prob = easy(0, 20)
    core, one, full = rl.rescue_c(prob), rl.rescue_1p(prob), rl.rescue(prob)
    assert core.pairs < one.pairs
    if not full.info["second_pass"]:                    # ... then RESCUE is RESCUE-1P
        assert np.array_equal(full.c, one.c) and full.pairs == one.pairs
    assert one.info["rho"] <= 0.3


def test_no_ramp_only_matters_in_the_second_pass():
    prob = easy(0, 20)
    a, b = rl.rescue(prob), rl.rescue(prob, RescueConfig(ramp=None))
    if not a.info["second_pass"]:
        assert np.array_equal(a.c, b.c)


def test_second_pass_is_used_when_few_measurements():
    ran = [rl.rescue(rl.SCENARIOS["H1"].make(s, 20)).info["second_pass"] for s in range(10)]
    assert any(ran)


def test_imat_target_stop_and_history():
    prob = easy()
    history = []
    res = rl.imat(prob, alpha=0.14, target_db=40, history=history)
    assert prob.snr(res.c) >= 40 and len(history) > 1 and history[-1][0] == res.pairs


def test_baselines_recover_with_known_k_and_sigma():
    prob = easy(0, 40)
    k = int(np.count_nonzero(prob.c_true))
    for fn in (rl.htp, rl.cgiht_restarted, rl.niht):
        res = fn(prob, k, prob.sigma)
        assert res.stopped and prob.snr(res.c) > 25


# --- Proposition 3: the leakage bound holds in simulation -----------------------------------------------------
def test_leakage_bound_holds_empirically():
    n, p, delta = 1024, 0.3, 0.1
    rng = np.random.default_rng(1)
    synthesis, _ = get_basis("dct", n)
    eps = np.zeros(n)
    eps[rng.choice(n, 30, replace=False)] = rng.uniform(1, 2, 30)
    e = synthesis(eps)
    off = np.flatnonzero(eps == 0)
    psi = np.column_stack([synthesis(np.eye(n)[:, j]) for j in off])           # atoms outside the error support
    w = n * (psi ** 2 * e[:, None] ** 2).sum(0) / np.sum(e ** 2)
    mu_e, mu_psi = w.max(), n * np.max(psi ** 2)
    rho_e = np.sum(e ** 2) / np.max(np.abs(e)) ** 2
    eta = np.sqrt(2 * np.log(2 / delta) / (p * rho_e))
    assert eta < 1
    ell = np.log(4 * n / delta)
    nu_star = (np.sqrt(mu_e / (1 - eta)) * np.sqrt(ell / np.log(n))
               + np.sqrt(mu_psi) * ell / (3 * np.sqrt(2 * p * (1 - p) * (1 - eta) * rho_e * np.log(n))))
    kappa = nu_star * np.sqrt(2 * np.log(n)) * np.sqrt((1 - p) / n)
    violations = 0
    for _ in range(300):
        omega = rng.random(n) < p
        r = omega * e
        leak = np.abs(psi.T @ r).max()
        violations += leak > kappa * np.linalg.norm(r)
    assert violations / 300 <= delta
