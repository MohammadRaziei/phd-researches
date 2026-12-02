"""Faster K-graphs variants.
kgraphs_prune : EXACT acceleration of batch K-graphs (same labels/graphs as kgraphs_batch up to float rounding).
   Hamerly-style bounds on the normalised cost c_k(x)=x^T M_k x, M_k=L_k/tr(L_k):
   |c_k^new(x)-c_k^old(x)| <= ||M_k^new-M_k^old||_2 * ||x||^2.  Keep per signal an upper bound u on the cost of its
   cluster and a lower bound l on the cost of every other cluster; if u<=l the label cannot change, so skip the signal.
   Second-moment sums are updated by rank-n corrections for the signals that really moved.
"""
import numpy as np, time
from kg import GL, lap_from, assign_costs

def _M(Ws):
    out = []
    for W in Ws:
        L = lap_from(W); out.append(L / np.trace(L))
    return out

def kgraphs_prune(X, K, gl, S0, max_epochs=60, gl_iters=60, init_iters=300, tol=1e-4, slack=1e-6, init=None):
    """init=(Ws, states): warm start (skips the initial graph solves; S0 unused)."""
    N, m = X.shape
    t0 = time.perf_counter(); tgl = 0.0
    states, Ws = [], []
    if init is not None:
        Ws, states = [w.copy() for w in init[0]], list(init[1])
    else:
        for k in range(K):
            t = time.perf_counter(); W, st = gl.solve(S0[k], None, init_iters)
            states.append(st); Ws.append(W); tgl += time.perf_counter() - t
    nx2 = np.einsum('ij,ij->i', X, X)                     # ||x||^2 (one pass)
    Mold = None; a = None; u = l = None; Ssum = [None]*K; cnt = np.zeros(K); surv = []
    for ep in range(1, max_epochs + 1):
        M = _M(Ws); M32 = [Mk.astype(np.float32) for Mk in M]; ones = [1.0]*K
        if a is None:                                     # first epoch: full pass
            C = assign_costs(X, M32, ones)
            part = np.partition(C, 1, axis=1)
            a = C.argmin(1); u = part[:, 0].copy(); l = part[:, 1].copy()
            changed = 1.0; surv.append(1.0)
            Xd = X.astype(np.float64)
            for k in range(K):
                Xk = Xd[a == k]; Ssum[k] = Xk.T @ Xk; cnt[k] = len(Xk)
            del Xd
        else:
            delta = np.array([np.linalg.norm(M[k] - Mold[k], 2) for k in range(K)]) * (1 + 1e-3)
            u += delta[a].astype(np.float32) * nx2 + slack * nx2
            l -= delta.max() * nx2 + slack * nx2
            idx = np.nonzero(u > l)[0]; surv.append(len(idx) / N)
            if len(idx):
                Cs = assign_costs(X[idx], M32, ones)
                an = Cs.argmin(1); ps = np.partition(Cs, 1, axis=1)
                u[idx] = ps[:, 0]; l[idx] = ps[:, 1]
                mv = an != a[idx]; ch = idx[mv]; new = an[mv]; old = a[ch]
                changed = len(ch) / N
                if len(ch):
                    Xc = X[ch].astype(np.float64)
                    for k in range(K):
                        o = old == k; n_ = new == k
                        if o.any(): Ssum[k] -= Xc[o].T @ Xc[o]; cnt[k] -= o.sum()
                        if n_.any(): Ssum[k] += Xc[n_].T @ Xc[n_]; cnt[k] += n_.sum()
                    a[ch] = new
            else:
                changed = 0.0
        Mold = M
        if changed < tol: break
        for k in range(K):
            if cnt[k] < 5: continue
            t = time.perf_counter(); Ws[k], states[k] = gl.solve(Ssum[k] / cnt[k], states[k], gl_iters)
            tgl += time.perf_counter() - t
    total = time.perf_counter() - t0
    Sfin = [Ssum[k] / max(1, cnt[k]) for k in range(K)]
    return dict(a=a, S=Sfin, states=states, epochs=ep, time=total, t_gl=tgl, surv=surv)

def graphs_from(res, gl):
    """graphs (W) and warm-start states from a finished run, using its final sufficient statistics"""
    K = len(res['S']); Ws = [gl.solve(res['S'][k], res['states'][k], 0)[0] for k in range(K)]
    return Ws, res['states']

def cheap_obj(Xs, res, gl, iters=100):
    """label-free selection score: mean min normalised cost after a few extra solver steps"""
    K = len(res['S'])
    Ms = [lap_from(gl.solve(res['S'][k], res['states'][k], iters)[0]) for k in range(K)]
    Ms = [(M / np.trace(M)).astype(np.float32) for M in Ms]
    return float(assign_costs(Xs, Ms, [1.0]*K).min(1).mean())
