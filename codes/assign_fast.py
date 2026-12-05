"""Cache-friendly assignment costs c_k(x) = x^T L_k x / tr(L_k) for all k.
assign_costs (kg.py, chunk=200000) builds ~24 MB temporaries per cluster and is memory-bound.
Here: one GEMM against [L_1/tr_1 | ... | L_K/tr_K] on small blocks that stay in cache, with a reused buffer.
Not bitwise equal to assign_costs (different summation order, relative difference ~5e-7 in float32),
labels agree except possibly at exact ties."""
import numpy as np

def assign_costs_fused(X, Ls, trs, chunk=1024):
    N, m = X.shape; K = len(Ls)
    Lcat = np.ascontiguousarray(np.concatenate([L / t for L, t in zip(Ls, trs)], axis=1), dtype=np.float32)   # m x (K*m)
    C = np.empty((N, K), np.float32)
    buf = np.empty((min(chunk, N), K * m), np.float32)
    for s in range(0, N, chunk):
        xb = X[s:s + chunk]
        if xb.dtype != np.float32: xb = xb.astype(np.float32)
        n = len(xb); b = buf[:n]
        np.matmul(xb, Lcat, out=b)
        np.einsum('nkj,nj->nk', b.reshape(n, K, m), xb, out=C[s:s + n])
    return C
