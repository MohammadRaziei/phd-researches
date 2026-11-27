"""delta_S for structured k-subsets of Z_q (k = floor(q/15)), no search involved.
delta_S = || (1/sqrt q) X_S ||_2 with X_S = [chi(l-k)]; equals ||Phi_S^H Phi_S - I|| by the Gram formula.
usage: python3 check_structured.py [q1 q2 ...]   (primes q = 3 mod 4)
"""
import sys, numpy as np, sympy
def chi_vec(q):
    qr = np.zeros(q, dtype=bool); x = np.arange(1, q); qr[(x*x) % q] = True
    c = np.where(qr, 1.0, -1.0); c[0] = 0; return c
def delta(chi, q, S):
    S = np.asarray(S); M = chi[(S[None, :] - S[:, None]) % q]
    return float(np.abs(np.linalg.eigvalsh(1j*M/np.sqrt(q))).max())
qs = [int(a) for a in sys.argv[1:]] or [1019, 2003, 4003, 8011]
for q in qs:
    assert sympy.isprime(q) and q % 4 == 3
    chi = chi_vec(q); k = q // 15; g = sympy.primitive_root(q)
    qrs = np.array(sorted({(t*t) % q for t in range(1, q)})); nqs = np.array([t for t in range(1, q) if chi[t] == -1])
    rnd = np.mean([delta(chi, q, np.random.default_rng(i).choice(q, k, replace=False)) for i in range(5)])
    # odd divisors m of q-1 give subgroups of the squares; use one with k/2 <= m <= 2k if it exists
    cand = [d for d in sympy.divisors(q-1) if d % 2 == 1 and k/2 <= d <= 2*k]
    m = min(cand, key=lambda d: abs(d - k)) if cand else None
    print(f"q={q} k={k}")
    print(f"  random subsets (mean of 5)      {rnd:.3f}   (limit edge 2*sqrt(a(1-a)) = {2*np.sqrt((k/q)*(1-k/q)):.4f})")
    print(f"  interval {{0..k-1}}               {delta(chi, q, np.arange(k)):.3f}")
    print(f"  first k quadratic residues      {delta(chi, q, qrs[:k]):.3f}")
    print(f"  first k non-residues            {delta(chi, q, nqs[:k]):.3f}")
    if m is None: print("  mult. subgroup                  n/a (no odd divisor of q-1 in [k/2, 2k])")
    else:
        H = np.array(sorted({pow(g, ((q-1)//m)*i, q) for i in range(m)}))
        print(f"  mult. subgroup, order m={m:<4d}      {delta(chi, q, H):.3f}   (|S|={m}, not exactly k)")
