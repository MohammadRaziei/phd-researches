"""
Quantum Chernoff bound (QCB) for target detection with Gaussian states.

Convention: hbar = 2, vacuum covariance matrix = I, Omega = [[0,1],[-1,0]] per mode.
Hypotheses (Tan et al., PRL 101, 253601 (2008)):
  H0: no target -> return mode is thermal with N_B photons (idler untouched)
  H1: target    -> return = sqrt(kappa) * signal + thermal noise, total noise photons N_B
Transmitters:
  QI : two-mode squeezed vacuum (signal+idler), N_S photons per mode, idler stored with loss eta_I
  CS : coherent state with N_S photons per mode (same energy)

For zero-mean Gaussian states:
  Tr(rho0^s rho1^(1-s)) = prod Z_s(nu0) * prod Z_(1-s)(nu1) / sqrt(det((V_A + V_B)/2))
where V_A, V_B are the covariance matrices of rho0^s and rho1^(1-s) renormalised
(same symplectic frames, symplectic eigenvalues nu -> nu(s)), Z_s = Tr rho^s.
"""
import numpy as np
from scipy.linalg import schur, sqrtm, fractional_matrix_power
from scipy.optimize import minimize_scalar


def omega(n):
    return np.kron(np.eye(n), np.array([[0.0, 1.0], [-1.0, 0.0]]))


def _nu_to_n(nu):
    return max((nu - 1.0) / 2.0, 0.0)


def _nu_s(nu, s):
    """symplectic eigenvalue of rho^s (renormalised) and Z_s = Tr rho^s, for one mode."""
    n = _nu_to_n(nu)
    if n < 1e-12:
        return 1.0, 1.0
    q = n / (n + 1.0)
    qs = q ** s
    ns = qs / (1.0 - qs)
    Zs = 1.0 / ((n + 1.0) ** s - n ** s)
    return 2.0 * ns + 1.0, Zs


def williamson(V):
    """V = T diag(nu) T^T style decomposition. returns T (2n x 2n) and nu (n,) with V = T T^T."""
    n = V.shape[0] // 2
    Om = omega(n)
    w, U = np.linalg.eigh(V)
    Vh = U @ np.diag(np.sqrt(w)) @ U.T
    Vmh = U @ np.diag(1 / np.sqrt(w)) @ U.T
    A = Vmh @ Om @ Vmh
    A = (A - A.T) / 2
    Tm, O = schur(A, output="real")
    # enforce 2x2 blocks [[0,b],[-b,0]] with b>0
    nus = []
    for j in range(n):
        b = Tm[2 * j, 2 * j + 1]
        if b < 0:
            O[:, [2 * j, 2 * j + 1]] = O[:, [2 * j + 1, 2 * j]]
            b = -b
        nus.append(1.0 / b)
    return Vh @ O, np.array(nus)


def log_Qs(V0, V1, s):
    """log Tr(rho0^s rho1^(1-s)) for zero-mean Gaussian states."""
    T0, nu0 = williamson(V0)
    T1, nu1 = williamson(V1)
    n = len(nu0)
    d0 = np.repeat(nu0, 2)
    d1 = np.repeat(nu1, 2)
    nu0s, Z0 = zip(*[_nu_s(v, s) for v in nu0])
    nu1s, Z1 = zip(*[_nu_s(v, 1.0 - s) for v in nu1])
    VA = T0 @ np.diag(np.repeat(nu0s, 2) / d0) @ T0.T
    VB = T1 @ np.diag(np.repeat(nu1s, 2) / d1) @ T1.T
    sign, logdet = np.linalg.slogdet((VA + VB) / 2.0)
    return float(np.sum(np.log(Z0)) + np.sum(np.log(Z1)) - 0.5 * logdet)


def qcb_exponent(V0, V1, grid=41):
    """-log min_s Q_s (per copy)."""
    ss = np.linspace(0.02, 0.98, grid)
    vals = np.array([log_Qs(V0, V1, s) for s in ss])
    k = int(np.argmin(vals))
    lo, hi = ss[max(k - 1, 0)], ss[min(k + 1, grid - 1)]
    r = minimize_scalar(lambda s: log_Qs(V0, V1, s), bounds=(lo, hi), method="bounded",
                        options={"xatol": 1e-6})
    return float(-min(r.fun, vals.min()))


# ------------------------------------------------------------------ transmitters
def qi_cms(kappa, Ns, Nb, etaI=1.0):
    """H0 / H1 covariance matrices of (idler, return) for TMSV illumination; idler efficiency etaI."""
    Z = np.diag([1.0, -1.0])
    nI = etaI * Ns
    cI = 2.0 * np.sqrt(etaI * Ns * (Ns + 1.0))
    VI = (2 * nI + 1) * np.eye(2)
    V0 = np.block([[VI, np.zeros((2, 2))], [np.zeros((2, 2)), (2 * Nb + 1) * np.eye(2)]])
    c = np.sqrt(kappa) * cI
    V1 = np.block([[VI, c * Z], [c * Z, (2 * (kappa * Ns + Nb) + 1) * np.eye(2)]])
    return V0, V1


def xi_qi(kappa, Ns, Nb, etaI=1.0):
    V0, V1 = qi_cms(kappa, Ns, Nb, etaI)
    return qcb_exponent(V0, V1)


def xi_cs(kappa, Ns, Nb):
    """coherent-state transmitter: thermal(Nb) vs displaced thermal(Nb), mean photons kappa*Ns."""
    nu = 2 * Nb + 1

    def logQ(s):
        nA, ZA = _nu_s(nu, s)
        nB, ZB = _nu_s(nu, 1 - s)
        return np.log(ZA) + np.log(ZB) - np.log((nA + nB) / 2.0) - 2.0 * kappa * Ns / (nA + nB)

    ss = np.linspace(0.02, 0.98, 49)
    v = np.array([logQ(s) for s in ss])
    k = int(np.argmin(v))
    r = minimize_scalar(logQ, bounds=(ss[max(k - 1, 0)], ss[min(k + 1, 48)]), method="bounded",
                        options={"xatol": 1e-7})
    return float(-min(r.fun, v.min()))


# ------------------------------------------------------------------ validation
def _fock_thermal(n, dim):
    q = n / (n + 1.0)
    p = (1 - q) * q ** np.arange(dim)
    return np.diag(p)


def validate():
    out = {}
    # (a) coherent vs thermal, brute force in Fock space
    from scipy.linalg import expm, eigh
    dim, Nb, alpha2 = 160, 1.0, 0.3
    a = np.diag(np.sqrt(np.arange(1, dim)), 1)
    al = np.sqrt(alpha2)
    D = expm(al * (a.T - a))
    r0 = _fock_thermal(Nb, dim)
    r1 = D @ r0 @ D.T
    def mpow(r, p):
        w, U = eigh(r)
        w = np.clip(w, 1e-300, None)
        return (U * w ** p) @ U.T
    for s in (0.3, 0.5):
        q_brute = np.trace(mpow(r0, s) @ mpow(r1, 1 - s))
        nA, ZA = _nu_s(2 * Nb + 1, s)
        nB, ZB = _nu_s(2 * Nb + 1, 1 - s)
        q_form = ZA * ZB / ((nA + nB) / 2.0) * np.exp(-2.0 * alpha2 / (nA + nB))
        out[f"coherent_s={s}"] = (float(q_brute), float(q_form))
    # (b) pure TMSV vs product thermal, closed form
    Ns = 0.4
    cI = 2 * np.sqrt(Ns * (Ns + 1))
    Z = np.diag([1.0, -1.0])
    V1 = np.block([[(2 * Ns + 1) * np.eye(2), cI * Z], [cI * Z, (2 * Ns + 1) * np.eye(2)]])
    V0 = (2 * Ns + 1) * np.eye(4)
    q = Ns / (Ns + 1)
    for s in (0.3, 0.5):
        closed = (1 - q) ** (1 + 2 * s) / (1 - q ** (1 + 2 * s))
        out[f"pureTMSV_s={s}"] = (float(closed), float(np.exp(log_Qs(V0, V1, s))))
    # (c) asymptotics: QI exponent ~ kappa Ns / Nb and ratio ~ 4 (6 dB) for Ns<<1, Nb>>1
    kappa, Ns, Nb = 0.05, 1e-3, 30.0
    xq, xc = xi_qi(kappa, Ns, Nb), xi_cs(kappa, Ns, Nb)
    out["asymptotic"] = {"xi_QI": xq, "kNs/Nb": kappa * Ns / Nb, "xi_CS": xc, "ratio": xq / xc}
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(validate(), indent=1))
