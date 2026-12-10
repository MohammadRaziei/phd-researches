"""
Front-end (RIS / BD-RIS / SIM) + Rydberg-cell DoA CRB study.

Model (see main.tex):  y_kq = Re{ exp(-j psi_k) * [H Omega_q a(theta)]_k * s } + w,  w ~ N(0, sigma^2)
Unknowns xi = (theta, Re s, Im s).  CRB_theta from the Fisher matrix, averaged over the phase of s.
Everything is lossless/passive (spectral norm of each propagation matrix = 1); no coupling model.
"""
import json, sys, time
import numpy as np
import jax, jax.numpy as jnp
from jax.scipy.linalg import expm

jax.config.update("jax_enable_x64", True)

LAM = 1.0
N_DEFAULT = 24


# ---------------------------------------------------------------- geometry
def prop(x_from, x_to, dz):
    """Simplified 2-D Rayleigh-Sommerfeld propagation, normalised to spectral norm 1 (passive)."""
    dx = x_to[:, None] - x_from[None, :]
    r = np.sqrt(dx ** 2 + dz ** 2)
    W = (dz / r) * np.exp(-2j * np.pi * r / LAM) / np.sqrt(LAM * r)
    return W / np.linalg.norm(W, 2)


def build_geometry(N, K, L, dz_layer=2.0, dz_cell=8.0, cell_pitch=1.0):
    xs = (np.arange(N) - (N - 1) / 2) * 0.5 * LAM
    xc = (np.arange(K) - (K - 1) / 2) * cell_pitch * LAM
    W = prop(xs, xs, dz_layer)            # layer -> layer
    H = prop(xs, xc, dz_cell)             # last layer -> cells  (K x N)
    return jnp.array(W), jnp.array(H)


def steering(sin_grid, N):
    n = (np.arange(N) - (N - 1) / 2)
    A = np.exp(1j * np.pi * n[:, None] * sin_grid[None, :])          # N x T
    # d a / d theta = j*pi*n*cos(theta) * a
    cos = np.sqrt(1 - sin_grid ** 2)
    dA = 1j * np.pi * n[:, None] * cos[None, :] * A
    return jnp.array(A), jnp.array(dA)


# ---------------------------------------------------------------- front ends
def make_omega_apply(family, W, H, L):
    """returns f(params, A) -> (Q, K, T) field at the cells for each of Q configurations."""
    if family == "RIS":
        def f(p, A):
            ph = jnp.exp(1j * p["phi"])                                # Q x N
            return jnp.einsum("kn,qn,nt->qkt", H, ph, A)
    elif family == "BD":
        def f(p, A):
            def one(a, b):
                S = (a + 1j * b)
                Ahm = S - S.conj().T
                U = expm(Ahm)
                T = U @ U.T                                            # symmetric unitary
                return H @ T
            G = jax.vmap(one)(p["a"], p["b"])                          # Q x K x N
            return jnp.einsum("qkn,nt->qkt", G, A)
    elif family == "SIM":
        def f(p, A):
            ph = jnp.exp(1j * p["phi"])                                # Q x L x N
            x = ph[:, 0, :, None] * A[None]                            # Q x N x T
            for l in range(1, L):
                x = ph[:, l, :, None] * jnp.einsum("nm,qmt->qnt", W, x)
            return jnp.einsum("kn,qnt->qkt", H, x)
    elif family == "ARRAY":   # cells directly on the aperture, no front end (first K elements = cells)
        def f(p, A):
            return jnp.broadcast_to(A[None, :K_ARRAY[0]], (1, K_ARRAY[0], A.shape[1]))
    else:
        raise ValueError(family)
    return f


K_ARRAY = [0]


def init_params(family, key, Q, N, L, scale=1.0):
    k1, k2, k3 = jax.random.split(key, 3)
    if family == "RIS":
        return {"phi": 2 * jnp.pi * jax.random.uniform(k1, (Q, N))}
    if family == "BD":
        return {"a": scale * jax.random.normal(k1, (Q, N, N)) / jnp.sqrt(N),
                "b": scale * jax.random.normal(k2, (Q, N, N)) / jnp.sqrt(N)}
    if family == "SIM":
        return {"phi": 2 * jnp.pi * jax.random.uniform(k1, (Q, L, N))}
    return {}


# ---------------------------------------------------------------- CRB
def crb_theta(E, dE, psi, sigma2, s_phases):
    """E, dE: (Q,K,T) complex.  psi: (K,).  Returns CRB_theta (T,) averaged over phases of s (|s|=1)."""
    Q, K, T = E.shape
    rot = jnp.exp(-1j * psi)[None, :, None]
    Er, dEr = E * rot, dE * rot
    out = 0.0
    for ph in s_phases:
        s = jnp.exp(1j * ph)
        d_th = jnp.real(dEr * s)
        d_sr = jnp.real(Er)
        d_si = -jnp.imag(Er)
        D = jnp.stack([d_th, d_sr, d_si], axis=-1)                     # Q,K,T,3
        D = jnp.transpose(D, (2, 0, 1, 3)).reshape(T, Q * K, 3)
        J = jnp.einsum("tmi,tmj->tij", D, D) / sigma2 + 1e-12 * jnp.eye(3)
        out = out + jnp.linalg.inv(J)[:, 0, 0]
    return out / len(s_phases)


def smooth_max(x, tau=0.5):
    lx = jnp.log(x)
    return tau * jax.scipy.special.logsumexp(lx / tau) - tau * jnp.log(x.shape[0])


def ambiguity(E, psi, excl):
    """Largest mean-cos^2 between response subspaces of far-apart angles (1 = fully ambiguous)."""
    Q, K, T = E.shape
    Er = E * jnp.exp(-1j * psi)[None, :, None]
    B = jnp.stack([jnp.real(Er), -jnp.imag(Er)], axis=-1)              # Q,K,T,2
    B = jnp.transpose(B, (2, 0, 1, 3)).reshape(T, Q * K, 2)
    G = jnp.einsum("tmi,tmj->tij", B, B) + 1e-9 * jnp.eye(2)
    P = jnp.einsum("tmi,tij,tnj->tmn", B, jnp.linalg.inv(G), B)
    C = jnp.einsum("tmn,umn->tu", P, P) / 2.0
    idx = jnp.arange(T)
    far = jnp.abs(idx[:, None] - idx[None, :]) >= excl
    Cm = jnp.where(far, C, -1e3)
    tau = 0.03
    return tau * jax.scipy.special.logsumexp(Cm / tau) - tau * jnp.log(T * T)


# ---------------------------------------------------------------- optimiser
def adam_opt(loss_fn, params, steps, lr=0.05):
    grad_fn = jax.jit(jax.value_and_grad(loss_fn))
    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    b1, b2, eps = 0.9, 0.999, 1e-8
    best = (np.inf, params)
    for t in range(1, steps + 1):
        val, g = grad_fn(params)
        if float(val) < best[0]:
            best = (float(val), params)
        m = jax.tree_util.tree_map(lambda m_, g_: b1 * m_ + (1 - b1) * g_, m, g)
        v = jax.tree_util.tree_map(lambda v_, g_: b2 * v_ + (1 - b2) * g_ ** 2, v, g)
        lrt = lr * (0.1 ** (t / steps))
        params = jax.tree_util.tree_map(
            lambda p_, m_, v_: p_ - lrt * (m_ / (1 - b1 ** t)) / (jnp.sqrt(v_ / (1 - b2 ** t)) + eps),
            params, m, v)
    return best


def design(family, N, K, Q, L=3, snr_db=10.0, steps=300, restarts=2, seed=0, sin_max=0.8, nT=41, amb_weight=0.0, excl=5):
    sin_grid = np.linspace(-sin_max, sin_max, nT)
    A, dA = steering(sin_grid, N)
    sigma2 = 10 ** (-snr_db / 10)
    s_phases = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    if family == "ARRAY":
        K_ARRAY[0] = K
        Kc, Qc = K, 1
        W = H = None
    else:
        W, H = build_geometry(N, K, L)
        Kc, Qc = K, Q
    f = make_omega_apply(family, W, H, L)

    def eval_crb(p):
        E = f(p["f"], A)
        dE = f(p["f"], dA)
        return crb_theta(E, dE, p["psi"], sigma2, s_phases)

    def loss(p):
        val = smooth_max(eval_crb(p))
        if amb_weight > 0:
            E = f(p["f"], A)
            val = val + amb_weight * ambiguity(E, p["psi"], excl)
        return val

    best = (np.inf, None)
    key = jax.random.PRNGKey(seed)
    for r in range(restarts):
        key, sub, sub2 = jax.random.split(key, 3)
        p0 = {"f": init_params(family, sub, Qc, N, L),
              "psi": 2 * jnp.pi * jax.random.uniform(sub2, (Kc,))}
        res = adam_opt(loss, p0, steps)
        if res[0] < best[0]:
            best = res
    p = best[1]
    c = np.array(eval_crb(p))
    amb = float(ambiguity(f(p["f"], A), p["psi"], excl))
    return {"amb": amb, "amb_weight": amb_weight, "family": family, "N": N, "K": K, "Q": Q, "L": L, "snr_db": snr_db,
            "rmse_deg_mean": float(np.degrees(np.sqrt(c.mean()))),
            "rmse_deg_worst": float(np.degrees(np.sqrt(c.max()))),
            "crb_per_theta": c.tolist()}, p, (f, A, dA, sin_grid, sigma2)


# ---------------------------------------------------------------- ML check
def ml_rmse(p, ctx, N, true_sin=(-0.5, 0.0, 0.4), trials=300, seed=1):
    """Monte-Carlo ML estimate of theta (s profiled out) to check the CRB is not hiding ambiguity."""
    f, _, _, _, sigma2 = ctx
    rng = np.random.default_rng(seed)
    grid = np.linspace(-0.8, 0.8, 801)
    Ag, _ = steering(grid, N)
    Eg = np.array(f(p["f"], Ag))                                       # Q,K,T
    rot = np.exp(-1j * np.array(p["psi"]))[None, :, None]
    Eg = Eg * rot
    Q, K, T = Eg.shape
    # linear model in (sr, si):  mu = Re(E)*sr - Im(E)*si
    B = np.stack([Eg.real, -Eg.imag], axis=-1)                         # Q,K,T,2
    B = np.transpose(B, (2, 0, 1, 3)).reshape(T, Q * K, 2)
    P = np.einsum("tmi,tij,tnj->tmn", B, np.linalg.pinv(np.einsum("tmi,tmj->tij", B, B) + 1e-12 * np.eye(2)), B)
    out = {}
    for ts in true_sin:
        idx = int(np.argmin(abs(grid - ts)))
        mu = B[idx] @ np.array([np.cos(0.7), np.sin(0.7)])             # s = e^{j0.7}
        errs = []
        for _ in range(trials):
            y = mu + np.sqrt(sigma2) * rng.standard_normal(mu.shape)
            res = np.einsum("m,tmn,n->t", y, np.eye(len(y))[None] - P, y)
            errs.append(np.arcsin(grid[np.argmin(res)]) - np.arcsin(ts))
        out[str(ts)] = float(np.degrees(np.sqrt(np.mean(np.square(errs)))))
    return out


if __name__ == "__main__":
    spec = json.loads(sys.argv[1])
    ml = spec.pop("ml", False)
    t0 = time.time()
    res, p, ctx = design(**spec)
    if ml:
        res["ml_rmse_deg"] = ml_rmse(p, ctx, spec["N"])
    res["time_s"] = time.time() - t0
    res.pop("crb_per_theta")
    print(json.dumps(res))
