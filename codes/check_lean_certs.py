"""Independent exact re-check of the Lean certificates: reads v from RIPCert/Q<q>.lean and verifies
4*|X_S v|^2 > q*|v|^2 in integer arithmetic, with chi from Euler's criterion (no table, no Lean).  usage: python check_lean_certs.py"""
import re, os
base = os.path.join(os.path.dirname(__file__), "lean", "ripproof", "RIPCert")
for q in (1019, 2003, 4003, 8011):
    t = open(os.path.join(base, f"Q{q}.lean")).read()
    v = eval(re.search(rf"def v{q} : List Int := (\[.*?\])", t).group(1)); k = q // 15; assert len(v) == k
    chi = lambda a: 0 if a % q == 0 else (1 if pow(a, (q - 1) // 2, q) == 1 else -1)
    Xv = [sum(chi(l - i) * v[l] for l in range(k)) for i in range(k)]
    lhs, rhs = 4 * sum(u * u for u in Xv), q * sum(u * u for u in v)
    print(q, k, "4|Xv|^2 > q|v|^2:", lhs > rhs)
