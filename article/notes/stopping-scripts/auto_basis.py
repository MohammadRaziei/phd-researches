"""Does the F rule depend on the sparsifying basis Psi?  Same success-vs-F curves as auto_F_grid.py, for Psi in {dct, dht, hadamard, haar, rand}, scenarios sparse + burst
(the others use a frequency-domain filter / low-pass support, which only makes sense for dct), noise 40/20/10 dB.  Also prints the coherence of every basis with point sampling.
python auto_basis.py basis N K1,K2,...   (AP_OUT=file)           python auto_basis.py coherence"""
import os, sys, pickle, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "imat_accel"))
from imat_accel import *
from bases import get_basis
import auto_F_grid as G


def coherence(N=256, p=0.3, seed=0):
    rng = np.random.default_rng(seed); mask = rng.random(N) < p
    print(f"N={N}: mu(Psi) = sqrt(N) max|Psi_ij| (1 = best), and mutual coherence of the masked, column-normalised A = M Psi (p={p})")
    for b in ("dct", "dht", "hadamard", "haar", "rand"):
        syn, _ = get_basis(b, N); P = np.stack([syn(e) for e in np.eye(N)], 1); A = P[mask]; A = A / np.linalg.norm(A, axis=0); Gm = np.abs(A.T @ A); np.fill_diagonal(Gm, 0)
        print(f"  {b:9s} mu(Psi) = {np.sqrt(N) * np.abs(P).max():6.2f}   mutual coherence of A = {Gm.max():.3f}   (m = {mask.sum()}, Welch bound {np.sqrt((N - mask.sum()) / (mask.sum() * (N - 1))):.3f})")


if __name__ == "__main__":
    if sys.argv[1] == "coherence": coherence(); sys.exit()
    basis, N = sys.argv[1], int(sys.argv[2]); Ks = [int(k) for k in sys.argv[3].split(",")]; out = {}; t0 = time.time()
    for K in Ks:
        for sc in ("sparse", "burst"):
            for L in G.LEVELS: out[(K, sc, L)] = G.point(N, K, sc, L, basis=basis)
        print(f"{basis} N={N} K={K} [{time.time()-t0:.0f}s]", flush=True)
    if os.environ.get("AP_OUT"): pickle.dump(out, open(os.environ["AP_OUT"], "wb"))
