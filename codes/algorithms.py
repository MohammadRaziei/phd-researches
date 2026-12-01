"""NIHT (classical) and QNIHT (emulated) sharing one implementation.

Normalized Iterative Hard Thresholding (Blumensath and Davies):
    x_{k+1} = H_s( x_k + mu_k * Phi^T (y - Phi x_k) ),
    mu_k    = ||g_G||^2 / ||Phi g_G||^2,   g = Phi^T r,  G = supp(x_k),
with the usual backtracking when the support changes.

Passing `emu=None` gives the classical algorithm. Passing a QuantumEmulator
replaces (i) the sweep Phi^T r and (ii) every norm used for the step size and
stopping rule by their noisy quantum-style estimates. The residual, Phi g_G and
Phi (x_new - x) are computed exactly: on a quantum computer they would be
prepared as states (e.g. by linear combination of a few atoms), which is not
emulated here.
"""
import numpy as np


def hard_threshold(u: np.ndarray, s: int) -> np.ndarray:
    """Keep the s largest-magnitude entries (quantum: repeated max finding)."""
    out = np.zeros_like(u)
    keep = np.argpartition(-np.abs(u), s - 1)[:s]
    out[keep] = u[keep]
    return out


def snr_db(x: np.ndarray, xhat: np.ndarray) -> float:
    err = np.linalg.norm(x - xhat)
    if err == 0:
        return float("inf")
    return 20.0 * np.log10(np.linalg.norm(x) / err)


def niht(Phi, y, s, iters=100, tol=1e-8, emu=None, c=0.01, kappa=2.0, max_backtrack=20, patience=None):
    """Return (x_hat, history). history has residual norms per iteration.

    patience: if set, stop once the support has been unchanged for that many
    consecutive iterations (useful when noise prevents the residual from vanishing).
    """
    n_atoms = Phi.shape[1]
    nrm = (lambda v: emu.norm(v)) if emu is not None else (lambda v: float(np.linalg.norm(v)))
    sweep = (lambda r: emu.sweep(Phi, r)) if emu is not None else (lambda r: Phi.T @ r)

    x = np.zeros(n_atoms)
    y_norm = float(np.linalg.norm(y))
    hist = {"residual": []}
    support = None
    prev_supp, same = None, 0

    for _ in range(iters):
        r = y - Phi @ x
        rn = nrm(r)
        hist["residual"].append(rn)
        if rn <= tol * y_norm:
            break
        g = sweep(r)
        if support is None:                       # first iteration: use top-s of the sweep
            support = np.argpartition(-np.abs(g), s - 1)[:s]
        gG = np.zeros_like(g)
        gG[support] = g[support]
        denom = nrm(Phi @ gG)
        if denom <= 0:
            break
        mu = (nrm(gG) ** 2) / (denom ** 2)

        x_new = hard_threshold(x + mu * g, s)
        new_support = np.flatnonzero(x_new)
        if set(new_support) != set(support):      # backtracking (Blumensath-Davies)
            for _bt in range(max_backtrack):
                d = x_new - x
                dn = nrm(Phi @ d)
                if dn <= 0:
                    break
                omega = (1 - c) * (nrm(d) ** 2) / (dn ** 2)
                if mu <= omega:
                    break
                mu /= kappa * (1 - c)
                x_new = hard_threshold(x + mu * g, s)
        x = x_new
        support = np.flatnonzero(x)
        if support.size == 0:                     # degenerate: restart support from the sweep
            support = np.argpartition(-np.abs(g), s - 1)[:s]
        cur = frozenset(int(j) for j in support)
        same = same + 1 if cur == prev_supp else 0
        prev_supp = cur
        if patience is not None and same >= patience:
            break
    hist["support"] = list(np.flatnonzero(x))
    return x, hist


def debias(Phi, y, support):
    """Exact least-squares coefficients on a given support."""
    x = np.zeros(Phi.shape[1])
    support = np.asarray(sorted(set(int(j) for j in support)), dtype=int)
    if support.size:
        x[support] = np.linalg.lstsq(Phi[:, support], y, rcond=None)[0]
    return x


def omp(Phi, y, s, tol=1e-6, emu=None):
    """Orthogonal Matching Pursuit; with an emulator it follows the QOMP structure.

    QOMP-style choices (Bellante et al., arXiv:2510.06925):
      * projection-based residual r = y - Phi_L Phi_L^+ y is recomputed exactly from
        (y, support) every iteration ("error-resetting": no error carried over);
      * only the sweep <phi_j, r> (inner-product estimation + max finding) and the
        norm used for the exit test are noisy;
      * the output is the support; coefficients are then obtained by exact least
        squares here. In the quantum-state-input setting estimating them costs extra
        (their Sec. VIII) and is NOT counted.
    Returns (x_hat, hist); hist has 'support', 'gamma' (sigma_min of Phi_L before each
    selection, 1.0 for the empty set) and 'iterations'.
    """
    nrm = (lambda v: emu.norm(v)) if emu is not None else (lambda v: float(np.linalg.norm(v)))
    sweep = (lambda r: emu.sweep(Phi, r)) if emu is not None else (lambda r: Phi.T @ r)
    y_norm = float(np.linalg.norm(y))
    support, gammas = [], []
    r = y.copy()
    for _ in range(s):
        if nrm(r) <= tol * y_norm:
            break
        z = np.abs(sweep(r))
        z[support] = -np.inf                       # search the complement only
        j = int(np.argmax(z))
        gammas.append(1.0 if not support else float(np.linalg.svd(Phi[:, support], compute_uv=False)[-1]))
        support.append(j)
        coef = np.linalg.lstsq(Phi[:, support], y, rcond=None)[0]
        r = y - Phi[:, support] @ coef
    x = debias(Phi, y, support)
    return x, {"support": list(support), "gamma": gammas, "iterations": len(support)}


def htp(Phi, y, s, iters=100, tol=1e-6, emu=None, patience=None, s_schedule=None):
    """Normalized Hard Thresholding Pursuit; with an emulator it is QHTP.

    Each iteration: noisy sweep g = Phi^T r, normalized step mu (as in NIHT), support
    S = top-s of |x + mu g|, then coefficients by exact least squares on S
    (projection; on a quantum computer this is the QOMP-style QSVT projection).
    The least-squares step resets the coefficient error every iteration, like
    QOMP's error-resetting. Returns (x_hat, hist) with 'support', 'gamma' (sigma_min of
    the support used to build Phi x before each sweep, 1.0 for the empty set), 'size'
    (that support's cardinality), 's_used' (target sparsity at each iteration) and
    'iterations'.

    s_schedule: optional list of target sparsities, one per iteration (the last value
    repeats); e.g. [10, 20, 40] grows the support gradually. The stagnation stop only
    applies once the target equals s.
    """
    nrm = (lambda v: emu.norm(v)) if emu is not None else (lambda v: float(np.linalg.norm(v)))
    sweep = (lambda r: emu.sweep(Phi, r)) if emu is not None else (lambda r: Phi.T @ r)
    n_atoms = Phi.shape[1]
    x = np.zeros(n_atoms)
    y_norm = float(np.linalg.norm(y))
    hist = {"gamma": [], "size": [], "s_used": [], "iterations": 0}
    support, prev_supp, same = None, None, 0

    for it in range(iters):
        s_it = s if s_schedule is None else min(s, int(s_schedule[min(it, len(s_schedule) - 1)]))
        r = y - Phi @ x
        if nrm(r) <= tol * y_norm:
            break
        g = sweep(r)
        cur_supp = np.flatnonzero(x)
        hist["size"].append(int(cur_supp.size))
        hist["s_used"].append(s_it)
        hist["gamma"].append(1.0 if cur_supp.size == 0
                             else float(np.linalg.svd(Phi[:, cur_supp], compute_uv=False)[-1]))
        if support is None:
            support = np.argpartition(-np.abs(g), s_it - 1)[:s_it]
        gG = np.zeros_like(g)
        gG[support] = g[support]
        denom = nrm(Phi @ gG)
        if denom <= 0:
            break
        mu = (nrm(gG) ** 2) / (denom ** 2)
        S = np.argpartition(-np.abs(x + mu * g), s_it - 1)[:s_it]
        x = debias(Phi, y, S)
        support = np.flatnonzero(x)
        if support.size == 0:
            support = S
        hist["iterations"] += 1
        cur = frozenset(int(j) for j in S)
        same = same + 1 if cur == prev_supp else 0
        prev_supp = cur
        if patience is not None and same >= patience and s_it == s:
            break
    hist["support"] = [int(j) for j in np.flatnonzero(x)]
    return x, hist


def imat(Phi, y, s, iters=150, lam=1.0, beta=0.1, tol=1e-8, emu=None, patience=None, cap=True):
    """Iterative Method with Adaptive Thresholding (IMAT), sparse-state form; QIMAT with an emulator.

    x_{k+1} = T_{thr_k}( x_k + lam * Phi^T (y - Phi x_k) ),  thr_k = thr_0 * exp(-beta * k),
    T_thr(u) = u * (|u| >= thr). thr_0 is the largest entry of the first update, so the support starts
    with one atom and grows as the threshold decays. If cap is True the support is limited to the s largest
    entries (sparsity-aware variant). x_k stays sparse, so the controller can store it classically.
    Returns (x_hat, hist) with 'support', 'iterations', 'marked' (entries passing the threshold at each
    sweep, used for the Grover cost sqrt(m * marked)) and 'residual'.
    """
    nrm = (lambda v: emu.norm(v)) if emu is not None else (lambda v: float(np.linalg.norm(v)))
    sweep = (lambda r: emu.sweep(Phi, r)) if emu is not None else (lambda r: Phi.T @ r)
    x = np.zeros(Phi.shape[1])
    y_norm = float(np.linalg.norm(y))
    hist = {"residual": [], "marked": [], "iterations": 0}
    thr, prev_supp, same = None, None, 0
    for k in range(iters):
        r = y - Phi @ x
        rn = nrm(r)
        hist["residual"].append(rn)
        if rn <= tol * y_norm:
            break
        u = x + lam * sweep(r)
        if thr is None:
            thr = float(np.max(np.abs(u)))            # first sweep: one atom passes (one max finding)
        mask = np.abs(u) >= thr
        if cap and mask.sum() > s:
            keep = np.argpartition(-np.abs(u), s - 1)[:s]
            mask = np.zeros_like(mask)
            mask[keep] = True
        hist["marked"].append(int(mask.sum()))
        x = np.where(mask, u, 0.0)
        thr *= np.exp(-beta)
        hist["iterations"] += 1
        cur = frozenset(np.flatnonzero(x).tolist())
        same = same + 1 if cur == prev_supp else 0
        prev_supp = cur
        if patience is not None and same >= patience and len(cur) >= s:
            break
    hist["support"] = [int(j) for j in np.flatnonzero(x)]
    return x, hist
