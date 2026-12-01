import numpy as np
import pytest

from algorithms import hard_threshold, htp, imat, niht, omp, snr_db
from problems import make_problem
from qsim import ErrorModel, QuantumEmulator


def test_hard_threshold_keeps_s_largest():
    u = np.array([0.1, -5.0, 2.0, 0.0, 3.0])
    out = hard_threshold(u, 2)
    assert set(np.flatnonzero(out)) == {1, 4}
    assert out[1] == -5.0 and out[4] == 3.0


def test_classical_niht_recovers_noiseless_signal():
    Phi, y, x = make_problem(200, 700, 40, seed=1)
    xh, _ = niht(Phi, y, 40)
    assert snr_db(x, xh) > 60


def test_emulator_with_zero_error_matches_classical():
    Phi, y, x = make_problem(200, 700, 40, seed=2)
    x_c, _ = niht(Phi, y, 40)
    emu = QuantumEmulator(ErrorModel(eps_i=0.0, eps_f=0.0), y_norm=np.linalg.norm(y))
    x_q, _ = niht(Phi, y, 40, emu=emu)
    assert np.allclose(x_c, x_q)
    assert emu.n_sweeps > 0


def test_relative_error_model_still_recovers():
    Phi, y, x = make_problem(200, 700, 40, seed=3)
    emu = QuantumEmulator(ErrorModel(eps_i=1e-2, eps_f=1e-3, mode="relative", seed=7),
                          y_norm=np.linalg.norm(y))
    xh, _ = niht(Phi, y, 40, emu=emu)
    assert snr_db(x, xh) > 40


def test_invalid_mode_raises():
    with pytest.raises(ValueError):
        QuantumEmulator(ErrorModel(mode="nope"))


def test_classical_omp_recovers_exact_support():
    Phi, y, x = make_problem(200, 700, 40, seed=1)
    xh, h = omp(Phi, y, 40)
    assert set(h["support"]) == set(np.flatnonzero(x))
    assert snr_db(x, xh) > 100


def test_qomp_emulator_zero_error_matches_classical_and_records_gamma():
    Phi, y, x = make_problem(200, 700, 40, seed=2)
    x_c, h_c = omp(Phi, y, 40)
    emu = QuantumEmulator(ErrorModel(), y_norm=np.linalg.norm(y))
    x_q, h_q = omp(Phi, y, 40, emu=emu)
    assert h_c["support"] == h_q["support"]
    assert len(h_q["gamma"]) == h_q["iterations"] and h_q["gamma"][0] == 1.0
    assert all(0 < g <= 1.0 + 1e-9 for g in h_q["gamma"])


def test_classical_htp_recovers_with_few_iterations():
    Phi, y, x = make_problem(200, 700, 40, seed=1)
    xh, h = htp(Phi, y, 40)
    assert snr_db(x, xh) > 100
    assert h["iterations"] <= 15


def test_emulator_records_effective_precision_per_sweep():
    Phi, y, x = make_problem(200, 700, 40, seed=2)
    ynorm = np.linalg.norm(y)
    rel = QuantumEmulator(ErrorModel(eps_i=1e-2, eps_f=1e-3, mode="relative"), y_norm=ynorm)
    _, h = omp(Phi, y, 40, emu=rel)
    assert len(rel.sweep_eps) == len(h["gamma"])
    assert rel.sweep_eps[0] == pytest.approx(1e-2)            # first residual is y itself
    assert rel.sweep_eps[-1] < rel.sweep_eps[0]               # precision tightens as r shrinks
    ab = QuantumEmulator(ErrorModel(eps_i=1e-2, eps_f=1e-3, mode="absolute"), y_norm=ynorm)
    omp(Phi, y, 40, emu=ab)
    assert all(e == pytest.approx(1e-2) for e in ab.sweep_eps)


def test_patience_stops_noisy_niht_early():
    Phi, y, x = make_problem(200, 700, 40, seed=3)
    emu = QuantumEmulator(ErrorModel(eps_i=1e-3, eps_f=1e-4, mode="absolute", seed=1),
                          y_norm=np.linalg.norm(y))
    _, h = niht(Phi, y, 40, iters=300, emu=emu, patience=3)
    assert len(h["residual"]) < 300


def test_htp_sparsity_schedule_is_followed():
    Phi, y, x = make_problem(200, 700, 40, seed=1)
    xh, h = htp(Phi, y, 40, s_schedule=[10, 20, 40])
    assert h["s_used"][:3] == [10, 20, 40]
    assert max(h["s_used"]) == 40
    assert snr_db(x, xh) > 100


def test_make_problem_input_snr_is_as_requested():
    Phi, y, x = make_problem(200, 700, 40, seed=5, input_snr_db=20)
    noise = y - Phi @ x
    snr = 20 * np.log10(np.linalg.norm(Phi @ x) / np.linalg.norm(noise))
    assert snr == pytest.approx(20.0, abs=1e-6)


def test_perturbation_bound_one_step_inequality_has_no_violations():
    from check_perturbation_bound import check
    total, viol, worst = check(trials=40, steps=10, seed=3)
    assert total == 400 and viol == 0 and worst <= 1.0


def test_classical_imat_recovers_support_and_marks_grow_from_one():
    Phi, y, x = make_problem(200, 700, 40, seed=1)
    xh, h = imat(Phi, y, 40, lam=0.5, beta=0.1)
    assert set(h["support"]) == set(np.flatnonzero(x))
    assert snr_db(x, xh) > 40
    assert h["marked"][0] == 1 and max(h["marked"]) <= 40


def test_qimat_emulator_zero_error_matches_classical():
    Phi, y, x = make_problem(200, 700, 40, seed=2)
    x_c, _ = imat(Phi, y, 40, lam=0.5, beta=0.1)
    emu = QuantumEmulator(ErrorModel(), y_norm=np.linalg.norm(y))
    x_q, h = imat(Phi, y, 40, lam=0.5, beta=0.1, emu=emu)
    assert np.allclose(x_c, x_q)
    assert len(emu.sweep_eps) == 0 or len(emu.sweep_eps) == len(h["marked"])


# ---- Qiskit demonstrators (small, fast)
def test_swap_test_matches_true_overlap():
    from qiskit_primitives import swap_test_overlap_sq
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal(8), rng.standard_normal(8)
    true = (a @ b / np.linalg.norm(a) / np.linalg.norm(b)) ** 2
    est = swap_test_overlap_sq(a, b, shots=40000, seed=1)
    assert abs(est - true) < 0.05


def test_grover_threshold_amplifies_marked_items():
    from qiskit_primitives import grover_threshold
    u = np.zeros(64)
    u[[5, 17, 40]] = [3.0, -2.5, 4.0]
    out = grover_threshold(u, tau=2.0)
    assert out["M"] == 3
    assert out["p_success"] > 0.9
    assert out["iterations"] < out["N"]
