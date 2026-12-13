"""Is the Jacobi (Wachter) model of the article's eq. (edges) right for F_S = A_S^H A_S?

For a random mask M (Bernoulli p) and a support S of size sN, compare the measured extreme
eigenvalues of F_S = Psi_S^T M Psi_S (Psi = orthonormal DCT synthesis) with
    a,b = (sqrt(p(1-s)) -/+ sqrt(s(1-p)))^2 .
Also: relative error of the edges, and what the *step* would be if edges were measured.
    python3 spectral_check.py
"""
import numpy as np
from scipy.fft import idct

N = 1024
Psi = idct(np.eye(N), axis=0, norm="ortho")      # columns = synthesis atoms


def edges_model(p, s):
    a = (np.sqrt(p * (1 - s)) - np.sqrt(s * (1 - p))) ** 2
    b = (np.sqrt(p * (1 - s)) + np.sqrt(s * (1 - p))) ** 2
    return a, b


def measured(p, K, support, rng, reps=40):
    lo, hi = [], []
    for _ in range(reps):
        m = rng.random(N) < p
        S = rng.choice(N, K, replace=False) if support == "random" else np.arange(K)
        P = Psi[:, S]
        w = np.linalg.eigvalsh(P.T @ (m[:, None] * P))
        lo.append(w[0]); hi.append(w[-1])
    return np.mean(lo), np.std(lo), np.mean(hi), np.std(hi)


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    print(f"{'p':>4} {'K':>4} {'s':>6} {'support':>8} | {'a model':>8} {'a meas':>14} | {'b model':>8} {'b meas':>14} | {'b_meas/b_mod':>12}  safe(a+b)/b_meas")
    for p in (0.3, 0.4):
        for K in (30, 60, 80, 90, 120):
            s = K / N
            if s >= p:
                continue
            for support in ("random", "lowpass"):
                a, b = edges_model(p, s)
                am, asd, bm, bsd = measured(p, K, support, rng)
                print(f"{p:4.1f} {K:4d} {s:6.3f} {support:>8} | {a:8.3f} {am:7.3f}±{asd:5.3f} | {b:8.3f} {bm:7.3f}±{bsd:5.3f} | {bm / b:12.3f}  {(a + b) / bm:8.3f}")
