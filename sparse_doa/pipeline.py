"""Candidate generators and the end-to-end estimator."""
import numpy as np
from .recovery import imat, peaks_all
from .refine import gauss_newton, energy
from .order import scores


def imat_path(model, y, kmax, **imat_kw):
    """IMAT-seq: one IMAT run; the k-th model refines the k strongest local maxima of |s|."""
    pk = peaks_all(imat(y, model.A0, **imat_kw))[:kmax]
    return [gauss_newton(model, model.thg[pk[:k]], y) for k in range(1, len(pk) + 1)]


def omp_path(model, y, kmax):
    """OMP-seq: add the best grid atom for the current refined residual, re-refine all angles."""
    ths, r, out = np.array([]), y.copy(), []
    for _ in range(kmax):
        j = int(np.argmax(np.abs(model.An.conj().T @ r)))
        ths = gauss_newton(model, np.append(ths, model.thg[j]), y)
        out.append(ths.copy())
        A = model.eff(ths)
        x, *_ = np.linalg.lstsq(A, y, rcond=None)
        r = y - A @ x
    return out


def estimate_doa(model, y, generator="imat", gamma=1.5, kmax=10):
    """K-free, sigma-free estimate.  Returns (angles in radians, K_hat).  Rule: V2 with search penalty gamma."""
    path = (imat_path if generator == "imat" else omp_path)(model, y, kmax)
    if not path:
        return np.array([]), 0
    e = np.array([energy(model, th, y) for th in path])
    ks = np.arange(1, len(path) + 1)
    k = int(np.argmin(scores(e, ks, model.n_meas, model.G, gamma)["v2"])) + 1
    return np.sort(path[k - 1]), k
