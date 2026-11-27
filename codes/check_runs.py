"""Test-vector lower bound for interval subsets (see tex, section 'A route to a rigorous negative result').

For S={0..k-1}, x_j=e(a j/q):  delta_S >= |sum_b chi(b) K_k((a+b)/q)| / (q k)   (Fejer kernel K_k).
We pick the longest run of equal Legendre symbols (length L, centre c), put the kernel peak on it
(a = -c mod q) and use lobe half-width w = (L-1)//2, k = ceil(q/w).
usage: python3 check_runs.py [q1 q2 ...]   (primes q = 3 mod 4);  eigenvalue check only if k <= 3000
"""
import sys, numpy as np, sympy
def chi_vec(q):
    qr = np.zeros(q, dtype=bool); x = np.arange(1, q); qr[(x*x) % q] = True
    c = np.where(qr, 1.0, -1.0); c[0] = 0; return c
def fejer(k, q):
    th = np.arange(q)/q; s = np.sin(np.pi*th)
    with np.errstate(all='ignore'): K = (np.sin(np.pi*k*th)/s)**2
    K[0] = k*k; return K
def longest_run(chi):
    best, cur, prev, start, bstart = 0, 0, 0, 1, 1
    for m in range(1, len(chi)):
        if chi[m] == prev: cur += 1
        else: prev, cur, start = chi[m], 1, m
        if cur > best: best, bstart = cur, start
    return best, bstart
qs = [int(a) for a in sys.argv[1:]] or [2003, 8011, 20011, 40031, 100003, 1000003]
print("q, L (longest run of equal symbols), log2 q | w=(L-1)//2, k=ceil(q/w), k/q | test-vector LB | actual delta(interval) if k<=3000 || k=floor(q/L): delta(interval)")
for q in qs:
    assert sympy.isprime(q) and q % 4 == 3, q
    chi = chi_vec(q); L, st = longest_run(chi); c = st + L//2; w = (L-1)//2
    k = int(np.ceil(q/w)); K = fejer(k, q); a = (-c) % q
    LB = abs(np.sum(chi*K[(a+np.arange(q)) % q]))/(q*k)
    act = ""
    if k <= 3000:
        S = np.arange(k); M = chi[(S[None, :]-S[:, None]) % q]
        act = "%.3f" % np.abs(np.linalg.eigvalsh(1j*M/np.sqrt(q))).max()
    k2 = q // L; act2 = ""
    if k2 <= 3000:
        S = np.arange(k2); M = chi[(S[None, :]-S[:, None]) % q]
        act2 = "%.3f" % np.abs(np.linalg.eigvalsh(1j*M/np.sqrt(q))).max()
    print(f"{q:8d}  L={L:2d}  log2q={np.log2(q):5.1f} | w={w:2d} k={k:6d} k/q={k/q:.3f} | LB={LB:.3f} | actual={act or 'n/a'}"
          f" || k=floor(q/L)={k2}: delta(interval)={act2 or 'n/a'}")
