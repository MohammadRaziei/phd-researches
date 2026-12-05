"""Check assign_costs_fused / assign_costs(chunk=small) against assign_costs (labels and relative cost difference)."""
import numpy as np
from kg import assign_costs, lap_from
from assign_fast import assign_costs_fused
from exp_common import data
for m, K, N in [(30, 5, 50000), (60, 8, 20000), (7, 3, 1001)]:
    rng, Ws, X, y = data(m, K, N, 15, 1)
    Ls = [lap_from(W).astype(np.float32) for W in Ws]; trs = [float(np.trace(lap_from(W))) for W in Ws]
    C0 = assign_costs(X, Ls, trs)
    for name, C in [('blocked 1024', assign_costs(X, Ls, trs, chunk=1024)), ('fused 1024', assign_costs_fused(X, Ls, trs, 1024)),
                    ('fused 333 (ragged)', assign_costs_fused(X, Ls, trs, 333))]:
        rel = float(np.max(np.abs(C - C0) / (np.abs(C0) + 1e-30))); lab = float((C.argmin(1) == C0.argmin(1)).mean())
        print(f"m={m:3d} K={K} N={N:6d} {name:20s} max rel diff {rel:.1e}  label agreement {lab:.6f}")
        assert rel < 1e-4 and lab > 0.9999
print('ok')
