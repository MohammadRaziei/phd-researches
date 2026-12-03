"""python auto_F_rules.py g256.pkl ... : which simple F(N,K) rule loses least success vs the best F per (N,K)?  Success curves are linearly interpolated between grid values of F.
Descriptive (curves and rules are evaluated on the same seeds); ~25 (N,K) points, so rules with 2 parameters are only mildly over-fitted."""
import sys, pickle, itertools, numpy as np
FS = np.array([3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 34, 40, 50], float)
D = {}
for f in sys.argv[1:]:
    d = pickle.load(open(f, "rb")); D.update({(int(f.split("/")[-1][1:].split(".")[0].rstrip("abc")),) + k: v for k, v in d.items()})
pts = sorted({(k[0], k[1]) for k in D}); C = {p: np.mean([D[k]["ok"].mean(0) for k in D if (k[0], k[1]) == p], axis=0) for p in pts}
best = np.array([C[p].max() for p in pts])
def score(rule):
    s = np.array([np.interp(np.clip(rule(N, K), 3, 50), FS, C[(N, K)]) for N, K in pts]); return s.mean(), (best - s).max(), s
print(f"best F per point: mean {best.mean():.3f}   |   points: {len(pts)}")
for a in (14, 16, 18, 20, 22, 24): m, w, _ = score(lambda N, K, a=a: a); print(f"  F = {a:2d}                      mean {m:.3f}  worst loss {w:.3f}")
res = []
for a in np.arange(1.5, 4.01, 0.25):
    m, w, _ = score(lambda N, K, a=a: a * np.log(N)); res.append((m, w, f"F = {a:.2f} ln N"))
for a, b in itertools.product(np.arange(1.0, 6.01, 0.5), np.arange(-4, 16.1, 2.0)):
    m, w, _ = score(lambda N, K, a=a, b=b: a * np.log(N / K) + b); res.append((m, w, f"F = {a:.1f} ln(N/K) + {b:.0f}"))
for a, b in itertools.product(np.arange(1.0, 6.01, 0.5), np.arange(-4, 16.1, 2.0)):
    m, w, _ = score(lambda N, K, a=a, b=b: a * np.log(N) - b * np.log(K) + 8); res.append((m, w, f"F = {a:.1f} ln N - {b:.0f}?"))  # placeholder, replaced below
res = [r for r in res if "?" not in r[2]]
for a, b, c in itertools.product(np.arange(0.5, 5.01, 0.5), np.arange(0, 4.01, 0.5), (0, 4, 8, 12)):
    m, w, _ = score(lambda N, K, a=a, b=b, c=c: a * np.log(N) - b * np.log(K) + c); res.append((m, w, f"F = {a:.1f} ln N - {b:.1f} ln K + {c}"))
print("\nbest rules (by mean success, then worst loss):")
for m, w, name in sorted(res, key=lambda r: (-round(r[0], 4), r[1]))[:12]: print(f"  {name:34s} mean {m:.3f}  worst loss {w:.3f}")
print("\nbest single-parameter rules in each family:")
for fam in ("ln N", "ln(N/K)"):
    r = [x for x in res if fam in x[2] and x[2].count("ln") == 1]; r.sort(key=lambda x: (-round(x[0], 4), x[1])); print(f"  {r[0][2]:34s} mean {r[0][0]:.3f}  worst loss {r[0][1]:.3f}")
