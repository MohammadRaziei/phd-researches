"""Numerical sanity checks of the constants in the rigorous results of items 18 and 18a.
   python check_rigorous_bounds.py  > results/rigorous_bounds.txt
(1) Fourier series of |sin|;  (2) sum_{i<j} r_i r_j |sin(th_i-th_j)| <= (sum r)^2/pi;
(3) max_{tournaments, k<=6} ||M|| = cot(pi/2k) <= 2k/pi, and random/interval subsets of Z_q obey ||X_S|| <= 2k/pi;
(4) Theorem 'runs': delta_S >= 1-(4/(pi k)) cot(pi w/q) against the true delta_S of the interval;
(5) Weil count N >= q/2^L-(L/2-1+2^-L)sqrt(q)-L/2 against brute force.
"""
import itertools, math, numpy as np
from common import legendre_matrix, sub

rng = np.random.default_rng(1)

# (1)
n = np.arange(1, 200001)
for ff in rng.uniform(0, 2 * np.pi, 5):
    s = 2 / np.pi - (4 / np.pi) * np.sum(np.cos(2 * n * ff) / (4 * n ** 2 - 1))
    assert abs(s - abs(np.sin(ff))) < 1e-9
print("(1) Fourier series of |sin| verified to 1e-9 at 5 random points")

# (2)
worst = 0.0
for _ in range(2000):
    k = int(rng.integers(2, 40)); r = rng.random(k) * rng.choice([1, 5]); th = rng.uniform(0, np.pi, k)
    S = sum(r[i] * r[j] * abs(np.sin(th[i] - th[j])) for i in range(k) for j in range(i + 1, k))
    worst = max(worst, S / (r.sum() ** 2 / np.pi))
print(f"(2) max over 2000 random configurations of sum_(i<j) / ((sum r)^2/pi) = {worst:.4f} (< 1)")

# (3a) all tournaments k <= 6
for k in range(2, 7):
    pairs = list(itertools.combinations(range(k), 2)); best = 0.0
    for bits in range(2 ** len(pairs)):
        M = np.zeros((k, k))
        for b, (i, j) in enumerate(pairs):
            sg = 1 if (bits >> b) & 1 else -1
            M[i, j] = sg; M[j, i] = -sg
        best = max(best, np.linalg.norm(M, 2))
    print(f"(3a) k={k}: max tournament norm {best:.6f}   cot(pi/2k)={1/math.tan(math.pi/(2*k)):.6f}   2k/pi={2*k/math.pi:.4f}")
# (3b) subsets of Z_q
for q in (1019, 2003):
    X = legendre_matrix(q)
    for k in (50, 133):
        mx = max(np.linalg.norm(sub(X, rng.choice(q, k, replace=False)), 2) for _ in range(20))
        iv = np.linalg.norm(sub(X, np.arange(k)), 2)
        print(f"(3b) q={q} k={k}: random max {mx:.2f}, interval {iv:.2f}, bound 2k/pi={2*k/math.pi:.2f}")

# (4)
def longest_run(q, chi):
    best = (0, 0); cur = 0
    for b in range(1, q):
        cur = cur + 1 if (cur > 0 and chi[b] == chi[b - 1]) else 1
        if cur > best[0]: best = (cur, b - cur + 1)
    return best
for q in (1019, 2003, 4003):
    X = legendre_matrix(q); chi = X[0].astype(int)
    L, _ = longest_run(q, chi); w = (L - 1) // 2
    for k in (int(0.9 * q / w), int(1.2 * q / w), int(2 * q / w)):
        d = np.linalg.norm(sub(X, np.arange(k)), 2) / math.sqrt(q)
        lb = 1 - 4 / (math.pi * k) / math.tan(math.pi * w / q)
        print(f"(4) q={q} L={L} w={w} k={k}: true {d:.4f}, rigorous {lb:.4f}, ok={lb <= d + 1e-9}")

# (5)
for q in (1019, 2003, 4003, 10007):
    chi = legendre_matrix(q)[0].astype(int)
    for L in range(3, 8):
        for eps in (1, -1):
            N = sum(1 for x in range(q) if all(chi[(x + i) % q] == eps for i in range(L)))
            assert N >= q / 2 ** L - (L / 2 - 1 + 2 ** -L) * math.sqrt(q) - L / 2 - 1e-9
print("(5) Weil count lower bound holds against brute force (q in 1019,2003,4003,10007; L=3..7; both signs)")
