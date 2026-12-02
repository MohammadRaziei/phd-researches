import numpy as np, time
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import average_precision_score

# ---------------------------------------------------------------- data
def make_graph(m, rng, knn=5):
    pts = rng.random((m, 2))
    d2 = ((pts[:, None] - pts[None]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    W = np.zeros((m, m))
    idx = np.argsort(d2, axis=1)[:, :knn]
    s2 = np.mean(d2[np.arange(m)[:, None], idx])
    for i in range(m):
        W[i, idx[i]] = np.exp(-d2[i, idx[i]] / (2 * s2))
    W = np.maximum(W, W.T)
    L = np.diag(W.sum(1)) - W
    sc = m / np.trace(L)           # trace-normalise all graphs to tr(L)=m
    return W * sc

def lap(W):
    return np.diag(W.sum(1)) - W

def gen_data(Ws, N, snr_db, rng, dtype=np.float32):
    K, m = len(Ws), Ws[0].shape[0]
    As, trp = [], 0.0
    for W in Ws:
        lam, V = np.linalg.eigh(lap(W))
        inv = np.where(lam > 1e-8, 1 / np.sqrt(np.maximum(lam, 1e-8)), 0.0)
        As.append((V * inv) @ V.T)
        trp += np.sum(np.where(lam > 1e-8, 1 / np.maximum(lam, 1e-8), 0.0))
    sig2 = trp / (K * m * 10 ** (snr_db / 10))
    y = rng.integers(0, K, N)
    X = np.empty((N, m), dtype=dtype)
    for k in range(K):
        nk = int((y == k).sum())
        w = rng.standard_normal((nk, m))
        X[y == k] = (w @ As[k].T + np.sqrt(sig2) * rng.standard_normal((nk, m))).astype(dtype)
    return X, y

# ---------------------------------------------------------------- graph learning (Kalofolias 2016, primal-dual)
class GL:
    def __init__(self, m, alpha=1.0, beta=0.5):
        self.m, self.alpha, self.beta = m, alpha, beta
        self.i, self.j = np.triu_indices(m, 1)
        self.normS = np.sqrt(2 * (m - 1))
        self.n_calls_iters = 0

    def deg(self, w):
        return np.bincount(self.i, w, self.m) + np.bincount(self.j, w, self.m)

    def solve(self, S, state=None, iters=200):
        """S: normalised second-moment matrix (E[x x^T]). returns W matrix and warm-start state."""
        m, i, j, a, b = self.m, self.i, self.j, self.alpha, self.beta
        d = np.diag(S)
        z = (d[:, None] + d[None, :] - 2 * S)[i, j]
        if state is None:
            w = np.zeros(len(i)); v = np.zeros(m)
        else:
            w, v = state
        mu = 2 * b + self.normS
        g = 0.999 / mu
        for _ in range(iters):
            y = w - g * (2 * b * w + v[i] + v[j])
            yb = v + g * self.deg(w)
            p = np.maximum(0, y - 2 * g * z)
            pb = (yb - np.sqrt(yb * yb + 4 * a * g)) / 2
            q = p - g * (2 * b * p + pb[i] + pb[j])
            qb = pb + g * self.deg(p)
            w = w - y + q
            v = v - yb + qb
        self.n_calls_iters += iters
        W = np.zeros((m, m)); W[i, j] = w; W = W + W.T
        return W, (w, v)

def lap_from(W):
    return np.diag(W.sum(1)) - W

# ---------------------------------------------------------------- helpers
def assign_costs(X, Ls, trs, chunk=200000):
    N = X.shape[0]; K = len(Ls)
    C = np.empty((N, K), dtype=np.float32)
    for s in range(0, N, chunk):
        xb = X[s:s + chunk]
        for k in range(K):
            C[s:s + chunk, k] = np.einsum('ij,ij->i', xb @ Ls[k], xb) / trs[k]
    return C

def init_stats(X, K, n0, rng):
    """seed each cluster from a small disjoint random subset (like e-means seeds centroids from data rows)"""
    idx = rng.permutation(X.shape[0])[:K * n0].reshape(K, n0)
    return [(X[ix].T.astype(np.float64) @ X[ix].astype(np.float64)) / n0 for ix in idx]

# ---------------------------------------------------------------- batch K-graphs (Lloyd-style)
def kgraphs_batch(X, K, gl, S0, max_epochs=40, gl_iters=60, init_iters=300, tol=1e-4):
    N, m = X.shape
    t0 = time.perf_counter(); tgl = 0.0
    states, Ws = [], []
    for k in range(K):
        t = time.perf_counter()
        W, st = gl.solve(S0[k], None, init_iters); states.append(st); Ws.append(W)
        tgl += time.perf_counter() - t
    prev = None; hist = []
    for ep in range(1, max_epochs + 1):
        Ls = [lap_from(W) for W in Ws]; trs = [np.trace(L) for L in Ls]
        C = assign_costs(X, [L.astype(np.float32) for L in Ls], trs)
        a = C.argmin(1)
        changed = 1.0 if prev is None else float((a != prev).mean())
        prev = a
        hist.append((ep, time.perf_counter() - t0, a.copy() if ep <= 0 else None))
        if changed < tol:
            break
        for k in range(K):
            Xk = X[a == k]
            if len(Xk) < 5: continue
            Sk = (Xk.T.astype(np.float64) @ Xk.astype(np.float64)) / len(Xk)
            t = time.perf_counter()
            Ws[k], states[k] = gl.solve(Sk, states[k], gl_iters)
            tgl += time.perf_counter() - t
    total = time.perf_counter() - t0
    Sfin = [(X[a == k].T.astype(np.float64) @ X[a == k].astype(np.float64)) / max(1, (a == k).sum()) for k in range(K)]
    return dict(a=a, S=Sfin, states=states, epochs=ep, time=total, t_gl=tgl)

# ---------------------------------------------------------------- online EMA variant ("e-graphs")
def egraphs(X, K, gl, S0, n0, T=3, B=4096, alpha0=0.15, eps=0.1, R=2, gl_iters=30,
            init_iters=300, revive=True, seed=0, finalize='last', soft=None):
    rng = np.random.default_rng(seed)
    N, m = X.shape
    t0 = time.perf_counter(); tgl = 0.0
    Nk = np.full(K, float(n0)); Sk = [S0[k] * n0 for k in range(K)]
    states, Ws = [], []
    for k in range(K):
        t = time.perf_counter()
        W, st = gl.solve(S0[k], None, init_iters); states.append(st); Ws.append(W)
        tgl += time.perf_counter() - t
    nb = N // B; M = T * nb; t_upd = 0
    Ls = [lap_from(W).astype(np.float32) for W in Ws]; trs = [np.trace(L) for L in Ls]
    last_n = np.zeros(K); last_S = [np.zeros((m, m)) for _ in range(K)]
    for ep in range(T):
        perm = rng.permutation(N)
        for bi in range(nb):
            xb = X[perm[bi * B:(bi + 1) * B]]
            al = alpha0 * (eps + (1 - eps) * 0.5 * (1 + np.cos(np.pi * t_upd / M)))
            C = assign_costs(xb, Ls, trs)
            nk = np.zeros(K); sk = []
            if soft is None:
                a = C.argmin(1)
                for k in range(K):
                    xk = xb[a == k]; nk[k] = len(xk)
                    sk.append(xk.T.astype(np.float64) @ xk.astype(np.float64) if len(xk) else np.zeros((m, m)))
            else:   # soft responsibilities (exploratory ablation, not He & Wai's model)
                lg = -soft * C / (C.mean() + 1e-12)
                lg = lg - lg.max(1, keepdims=True)
                Rr = np.exp(lg); Rr /= Rr.sum(1, keepdims=True)
                xb64 = xb.astype(np.float64)
                for k in range(K):
                    nk[k] = Rr[:, k].sum()
                    sk.append((xb64 * Rr[:, k:k + 1]).T @ xb64)
            for k in range(K):
                Nk[k] = (1 - al) * Nk[k] + al * nk[k]
                Sk[k] = (1 - al) * Sk[k] + al * sk[k]
            if ep == T - 1:
                last_n += nk
                for k in range(K): last_S[k] += sk[k]
            t_upd += 1
            if revive and t_upd % 5 == 0:
                dead = np.where(Nk < 0.1 * Nk.mean())[0]
                if len(dead):
                    cmin = C.min(1); worst = np.argsort(-cmin)[:max(8, B // (4 * K))]
                    xw = xb[worst].astype(np.float64)
                    for k in dead:
                        Sk[k] = (xw.T @ xw) / len(worst) * Nk.mean(); Nk[k] = Nk.mean()
                        states[k] = None
                    for k in dead:
                        t = time.perf_counter()
                        Ws[k], states[k] = gl.solve(Sk[k] / Nk[k], None, init_iters)
                        tgl += time.perf_counter() - t
                    Ls = [lap_from(W).astype(np.float32) for W in Ws]; trs = [np.trace(L) for L in Ls]
            if t_upd % R == 0:
                for k in range(K):
                    t = time.perf_counter()
                    Ws[k], states[k] = gl.solve(Sk[k] / Nk[k], states[k], gl_iters)
                    tgl += time.perf_counter() - t
                Ls = [lap_from(W).astype(np.float32) for W in Ws]; trs = [np.trace(L) for L in Ls]
    # finalisation: last-epoch mean
    if finalize == 'last':
        Sfin = [last_S[k] / max(1.0, last_n[k]) if last_n[k] > 5 else Sk[k] / Nk[k] for k in range(K)]
    else:
        Sfin = [Sk[k] / Nk[k] for k in range(K)]
    total = time.perf_counter() - t0
    return dict(S=Sfin, states=states, epochs=T, time=total, t_gl=tgl)

def oracle_car(X, y, Ws_true):
    Ls = [lap_from(W).astype(np.float32) for W in Ws_true]
    a = assign_costs(X, Ls, [np.trace(L) for L in Ls]).argmin(1)
    return float((a == y).mean())

# ---------------------------------------------------------------- evaluation
def evaluate(X, y, Ws_true, res, gl, polish_iters=600):
    K = len(Ws_true); m = X.shape[1]
    Wl, sts = [], []
    for k in range(K):
        W, st = gl.solve(res['S'][k], res['states'][k], polish_iters)
        Wl.append(W)
    Ls = [lap_from(W).astype(np.float32) for W in Wl]; trs = [np.trace(L) for L in Ls]
    a = assign_costs(X, Ls, trs).argmin(1)
    conf = np.zeros((K, K))
    np.add.at(conf, (y, a), 1)
    r, c = linear_sum_assignment(-conf)
    car = conf[r, c].sum() / len(y)
    aps, snrl_num, snrl_den = [], 0.0, 0.0
    for t, k in zip(r, c):
        iu = np.triu_indices(m, 1)
        aps.append(average_precision_score((Ws_true[t][iu] > 0).astype(int), Wl[k][iu]))
        Lt = lap(Ws_true[t]); Lt = Lt / np.trace(Lt)
        Le = lap_from(Wl[k]); Le = Le / np.trace(Le)
        snrl_num += np.sum(Lt ** 2); snrl_den += np.sum((Lt - Le) ** 2)
    return dict(car=car, aps=float(np.mean(aps)), snrl=10 * np.log10(snrl_num / snrl_den))
