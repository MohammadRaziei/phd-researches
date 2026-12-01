"""Random compressed-sensing test problems."""
import numpy as np


def make_problem(n_meas: int, n_atoms: int, s: int, seed: int = 0, input_snr_db=None):
    """Gaussian dictionary with unit-norm columns, s-sparse Gaussian signal.

    Returns (Phi, y, x_true). If input_snr_db is given, white Gaussian noise
    at that SNR is added to y.
    """
    rng = np.random.default_rng(seed)
    Phi = rng.standard_normal((n_meas, n_atoms))
    Phi /= np.linalg.norm(Phi, axis=0, keepdims=True)
    x = np.zeros(n_atoms)
    idx = rng.choice(n_atoms, size=s, replace=False)
    x[idx] = rng.standard_normal(s)
    y = Phi @ x
    if input_snr_db is not None:
        noise = rng.standard_normal(n_meas)
        noise *= np.linalg.norm(y) / (np.linalg.norm(noise) * 10 ** (input_snr_db / 20))
        y = y + noise
    return Phi, y, x
