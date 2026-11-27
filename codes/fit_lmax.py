"""Spectral-norm objective: read results/sweep_lmax.jsonl (+ results/sweep.jsonl for the
tr comparison), fit L(x)=a*x^-b per q on x>=1, write ../img/lmax_fit.png and results/fit_lmax.json.
L = ||A_S||^4 / k^3 = delta^4 q^2 / k^3."""
import json, math, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

raw = [json.loads(l) for l in open("results/sweep_lmax.jsonl")]
seen, rows = set(), []
for r in raw:
    key = (r["q"], r["k"], r["run"])
    if key not in seen:
        seen.add(key); rows.append(r)
g = collections.defaultdict(list)
for r in rows:
    g[(r["q"], r["k"])].append(r)
trbest = collections.defaultdict(float)
for l in open("results/sweep.jsonl"):
    r = json.loads(l)
    trbest[(r["q"], r["k"])] = max(trbest[(r["q"], r["k"])], r["climbed"])

pts = []
for (q, k), v in sorted(g.items()):
    L = [r["L"] for r in v]
    d = max(r["delta"] for r in v)
    pts.append(dict(q=q, k=k, x=v[0]["x"], n=len(v), Lbest=max(L), Lmean=float(np.mean(L)),
                    delta=d, ratio=d / math.sqrt(k / q), Lrnd=float(np.mean([r["L_random"] for r in v])),
                    tr_over_2L=(trbest[(q, k)] / (2 * max(L))) if trbest.get((q, k)) else None))
qs = sorted({p["q"] for p in pts})
cols = dict(zip(qs, ["tab:blue", "tab:orange", "tab:green", "tab:red"]))
f_pow = lambda t, a, b: a * t ** (-b)

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
out = {"n_runs_total": len(rows), "fit_powerlaw_x_ge_1": {}, "points": pts}
xs = np.linspace(0.45, 4.2, 200)
for q in qs:
    P = [p for p in pts if p["q"] == q]
    x = np.array([p["x"] for p in P]); y = np.array([p["Lbest"] for p in P])
    ax.scatter(x, y, color=cols[q], s=24, label=f"q={q}")
    s = x >= 1.0
    if s.sum() >= 3:
        popt, _ = curve_fit(f_pow, x[s], y[s], p0=[2, 1.5])
        rm = float(np.sqrt(np.mean((y[s] - f_pow(x[s], *popt)) ** 2)))
        out["fit_powerlaw_x_ge_1"][q] = dict(a=float(popt[0]), b=float(popt[1]), rmse=rm, npts=int(s.sum()))
        ax.plot(xs[xs >= 1.0], f_pow(xs[xs >= 1.0], *popt), color=cols[q], lw=1)
    kq = np.array([p["k"] / p["q"] for p in P]); dl = np.array([p["delta"] for p in P])
    ax2.plot(kq, dl, "o-", color=cols[q], ms=4, lw=1, label=f"q={q}")
ax.set_yscale("log"); ax.set_xlabel(r"$x=k/\sqrt{q}$")
ax.set_ylabel(r"best found $\|A_S\|^4/k^3$"); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8)
ax.set_title(r"Spectral-norm objective vs $k/\sqrt{q}$")
ax2.axhline(0.5, ls="--", c="gray", lw=1); ax2.text(0.002, 0.52, r"$\delta=1/2$", color="gray")
ax2.set_xlabel(r"$k/q$"); ax2.set_ylabel(r"best found $\delta_S=\|X_S\|/\sqrt{q}$"); ax2.grid(alpha=.3)
ax2.set_title(r"Best found $\delta_S$ vs $k/q$"); ax2.legend(fontsize=8)
fig.tight_layout(); fig.savefig("../img/lmax_fit.png", dpi=150)
json.dump(out, open("results/fit_lmax.json", "w"), indent=1, default=float)
print("runs", len(rows))
for q, e in out["fit_powerlaw_x_ge_1"].items():
    print(q, {k: round(v, 3) for k, v in e.items()})
print("q k x best_L delta delta/sqrt(k/q) L_rand tr/(2L)")
for p in pts:
    print(p["q"], p["k"], "%.2f %.3f %.3f %.2f %.3f" % (p["x"], p["Lbest"], p["delta"], p["ratio"], p["Lrnd"]),
          None if p["tr_over_2L"] is None else round(p["tr_over_2L"], 2))
