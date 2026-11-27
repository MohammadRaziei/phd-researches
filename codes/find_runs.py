"""Smallest primes q = 3 (mod 4) containing a run of >= T consecutive equal non-zero Legendre symbols
(anywhere in 1..q-1), and the exact check behind tex item 18c(ii) (q = 18191, Theorem 4, no Weil).
usage: python find_runs.py [bound]   (default bound 40000; runs in about a second)"""
import sys, math, numpy as np

def primes(n):
    s = np.ones(n + 1, bool); s[:2] = False
    for i in range(2, int(n ** .5) + 1):
        if s[i]: s[i * i::i] = False
    return np.nonzero(s)[0]

def longest_run(q):
    c = -np.ones(q, np.int8); c[0] = 0
    x = np.arange(1, q // 2 + 1, dtype=np.int64); c[(x * x) % q] = 1
    b = np.concatenate(([-1], np.flatnonzero(np.diff(c[1:]) != 0), [q - 2]))
    r = np.diff(b); i = int(np.argmax(r))
    return int(r[i]), int(b[i] + 2), int(c[b[i] + 2])          # length, first b, sign

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
    targets = [17, 19, 21, 23, 25, 27, 29]; best = {}
    for q in primes(N):
        q = int(q)
        if q % 4 != 3 or q < 50: continue
        L, s, e = longest_run(q)
        for T in targets:
            if T not in best and L >= T:
                best[T] = q; print(f"first q=3 mod 4 with a run >= {T}: q={q} (longest run {L}, starts at b={s}, sign {e:+d})")
    # exact check of tex item 18c(ii)
    q, w, c = 18191, 13, 14
    assert all(q % p for p in range(2, int(q ** .5) + 1)) and q % 4 == 3
    chi = lambda a: 0 if a % q == 0 else (1 if pow(a, (q - 1) // 2, q) == 1 else -1)
    assert all(chi(b) == 1 for b in range(1, 29)) and chi(29) == -1
    k = q // 15
    bound = 1 - 4 * q / (math.pi ** 2 * w * k)                  # uses cot x <= 1/x
    print(f"q={q}: chi(1..28)=+1; k={k}; delta_S >= 1-4q/(pi^2 w k) = {bound:.5f} > 1/2: {bound > .5}")
