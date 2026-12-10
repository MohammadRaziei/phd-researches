"""Twin audit: from the graph alone (no eigenvectors, no probing) predict how uniform sampling will do and build a twin-stratified mask.
  python3 ell2_twin_audit.py validate    # RGG N=500: predicted vs observed uniform-sampling success for 5 settings (K,p), 70 graphs x 4 masks
  python3 ell2_twin_audit.py families    # RGG / BA / ER / WS: twins, predicted vs observed success (30 graphs x 4 masks) and twin_full success
As a module:  from ell2_twin_audit import twin_classes, audit, twin_full_mask
Model: a class of s twins (identical closed or open neighbourhoods) of which k members are sampled hides max(s-k-1,0) of its s-1 localized
eigenvectors.  h = expected number of hidden dimensions per uniform mask;  P(success) ~ (1 - h/N)^K  (a random K-support avoids all of them).
No fitted parameter.  Validity so far: RGG only, N=500, noiseless (see report Section VI-P)."""
import sys, numpy as np, networkx as nx, scipy.sparse as sp
from math import comb
import phase as P
N = P.N

def twin_classes(A):
    """Classes (lists of vertices, size >= 2) with identical closed neighbourhoods (adjacent twins) or identical open neighbourhoods (non-adjacent twins).
    Hashing of CSR neighbour lists: O(|E|) time and O(|E|) memory; the adjacency matrix is never made dense."""
    A = sp.csr_matrix(A); A.sort_indices(); n = A.shape[0]; closed = {}; opened = {}
    for v in range(n):
        nb = A.indices[A.indptr[v]:A.indptr[v + 1]]
        if len(nb) == 0: continue
        nbt = tuple(nb.tolist()); opened.setdefault(nbt, []).append(v)
        closed.setdefault(tuple(sorted(nbt + (v,))), []).append(v)
    return [c for c in closed.values() if len(c) > 1] + [c for c in opened.values() if len(c) > 1]

def hidden(s, p):
    """expected number of invisible eigenvector dimensions of a class of s twins when each member is sampled with probability p"""
    return sum(comb(s, k) * p ** k * (1 - p) ** (s - k) * max(s - k - 1, 0) for k in range(s + 1))

def audit(A, K, p):
    cl = twin_classes(A); n = A.shape[0]; h = sum(hidden(len(c), p) for c in cl); T = sum(len(c) - 1 for c in cl)
    return dict(classes=len(cl), T=T, hidden=h, predicted_success=(1 - h / n) ** K, forced_samples=T, forced_share=T / (p * n))

def twin_full_mask(A, p, rng):
    """Bernoulli(q) mask on the vertices outside twin classes plus s-1 random members of every class of size s; expected number of samples p*N.
    If T >= p*N the budget cannot be met: then only the forced samples are returned (check audit()['forced_share'])."""
    cl = twin_classes(A); n = A.shape[0]; T = sum(len(c) - 1 for c in cl); inc = {v for c in cl for v in c}
    q = float(np.clip((p * n - T) / max(n - len(inc), 1), 0, 1)); m = (rng.random(n) < q).astype(float)
    for c in cl: m[c] = 0; m[rng.permutation(c)[:len(c) - 1]] = 1
    return m

if __name__ == "__main__":
    mode = sys.argv[1]; B = 4
    if mode == "validate":
        from ell2_common import make_rgg, basis
        print(f"{'K,p':10s} {'T':>5s} {'E[hidden]':>10s} {'predicted':>10s} {'observed':>9s}   (70 RGGs x 4 uniform masks; same stream as ell2_kappa_move.py)")
        for K, p in ((30, .4), (30, .3), (30, .5), (15, .4), (45, .4)):
            pr = []; ob = []; Ts = []; hs = []
            for i in range(70):
                rng = np.random.default_rng(95_000 + i); G = make_rgg(rng); U, lam, Lt, A, d = basis(G); a = audit(A, K, p); pr.append(a['predicted_success']); Ts.append(a['T']); hs.append(a['hidden'])
                S = rng.choice(N, K, replace=False); c = np.zeros(N); c[S] = rng.uniform(.5, 1.5, K) * rng.choice([-1, 1], K); x = U @ c
                for _ in range(B): m = (rng.random(N) < p).astype(float); ob.append(P.snr(x, P.imat(U, x, m, p)) > 30)
            print(f"K={K},p={p}  {np.mean(Ts):5.1f} {np.mean(hs):10.1f} {np.mean(pr):10.2f} {np.mean(ob):9.2f}")
    elif mode == "families":
        p, K = 0.4, 30
        print(f"{'family':6s} {'T':>5s} {'E[hidden]':>10s} {'pred. unif.':>11s} {'obs. unif.':>10s} {'obs. twin_full':>14s} {'forced/budget':>14s}   (30 graphs x 4 masks; K=30, p=0.4)")
        for name in P.GRAPHS:
            Ts = []; hs = []; pr = []; ou = []; ot = []; fs = []
            for i in range(30):
                rng = np.random.default_rng(777 + i); G = P.make_graph(name, rng); U, d = P.basis(G); A = nx.to_numpy_array(G); a = audit(A, K, p)
                Ts.append(a['T']); hs.append(a['hidden']); pr.append(a['predicted_success']); fs.append(a['forced_share'])
                S = rng.choice(N, K, replace=False); c = np.zeros(N); c[S] = rng.uniform(.5, 1.5, K) * rng.choice([-1, 1], K); x = U @ c; r2 = np.random.default_rng(i)
                for _ in range(B):
                    m = (rng.random(N) < p).astype(float); ou.append(P.snr(x, P.imat(U, x, m, p)) > 30)
                    mt = twin_full_mask(A, p, r2); ot.append(P.snr(x, P.imat(U, x, mt, p)) > 30)
            print(f"{name:6s} {np.mean(Ts):5.1f} {np.mean(hs):10.1f} {np.mean(pr):11.2f} {np.mean(ou):10.2f} {np.mean(ot):14.2f} {np.mean(fs):14.2f}")
