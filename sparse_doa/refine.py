"""Off-grid refinement: joint Gauss-Newton on the variable-projection cost  f(theta) = ||P_perp(theta) y||^2."""
import numpy as np
from .array import steer, steer_deriv


def energy(model, th, y):
    """Residual energy after a least-squares fit of the amplitudes for angles th."""
    A = model.eff(th)
    x, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ x
    return np.vdot(r, r).real


def gauss_newton(model, th0, y, iters=12, tol=1e-6):
    """Refine k angles jointly (Kaufman approximation of the Jacobian, relative ridge, step clipping to
    model.max_step, up to 5 backtracking halvings).  Step: (Re(D^H P_perp D) + ridge) dtheta = Re(D^H r),
    D_k = (d a_k / d theta_k) x_k,  r = P_perp y.
    """
    th = np.array(th0, float)
    k = len(th)
    I = np.eye(k)
    for _ in range(iters):
        a = steer(th, model.m)
        A = model.apply(a)
        x, *_ = np.linalg.lstsq(A, y, rcond=None)
        r = y - A @ x
        Dm = model.apply(steer_deriv(th, model.m, a)) * x[None, :]
        PD = Dm - A @ np.linalg.lstsq(A, Dm, rcond=None)[0]
        H, b = np.real(Dm.conj().T @ PD), np.real(Dm.conj().T @ r)
        step = np.clip(np.linalg.solve(H + 1e-6 * (np.trace(H) / k + 1e-12) * I, b),
                       -model.max_step, model.max_step)
        c0, t = energy(model, th, y), 1.0
        for _ in range(5):
            if energy(model, th + t * step, y) <= c0:
                break
            t *= 0.5
        th = th + t * step
        if np.max(np.abs(t * step)) < tol:
            break
    return th
