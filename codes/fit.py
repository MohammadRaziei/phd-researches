"""Read results/sweep.jsonl, fit curves, write ../img/*.png and results/fit.json."""
import json, collections, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, brentq

raw = [json.loads(l) for l in open("results/sweep.jsonl")]
seen, rows = set(), []
for r in raw:                                   # drop duplicate (q,k,run) records
    key = (r["q"], r["k"], r["run"])
    if key not in seen:
        seen.add(key); rows.append(r)
g = collections.defaultdict(list)
for r in rows:
    g[(r["q"], r["k"])].append(r)
pts = []
for (q, k), v in sorted(g.items()):
    c = [r["climbed"] for r in v]
    pts.append(dict(q=q, k=k, x=v[0]["x"], n=len(v), cmax=max(c), cmean=float(np.mean(c)),
                    rnd=float(np.mean([r["random"] for r in v]))))
Q = np.array([p["q"] for p in pts]); x = np.array([p["x"] for p in pts])
y = np.array([p["cmax"] for p in pts])

f_exp = lambda t, c, a, b: c + a * np.exp(-b * t)
f_pow = lambda t, c, a, b: c + a / t ** b
out = {"n_runs_total": len(rows), "per_q": {}, "pooled": {}}
qs = sorted(int(t) for t in set(Q))
cols = dict(zip(qs, ["tab:blue", "tab:orange", "tab:green", "tab:red"]))
fig, ax = plt.subplots(figsize=(8.2, 5.4))
xs = np.linspace(1.0, 5.6, 200)
for q in qs:
    s = (Q == q) & (x >= 1.0)
    ax.scatter(x[Q == q], y[Q == q], color=cols[q], s=22, label=f"q={q}")
    entry = {}
    for name, f, p0 in [("exp", f_exp, [2, 6, 1]), ("pow", f_pow, [2, 2, 1.5])]:
        try:
            p, _ = curve_fit(f, x[s], y[s], p0=p0, maxfev=40000)
            rm = float(np.sqrt(np.mean((y[s] - f(x[s], *p)) ** 2)))
            entry[name] = dict(params=[float(t) for t in p], rmse=rm)
        except Exception as e:
            entry[name] = dict(error=str(e))
    out["per_q"][q] = entry
    if "params" in entry["exp"]:
        p = entry["exp"]["params"]
        ax.plot(xs, f_exp(xs, *p), color=cols[q], lw=1)
        try:
            entry["x_at_e"] = float(brentq(lambda t: f_exp(t, *p) - math.e, 0.8, 8))
        except ValueError:
            entry["x_at_e"] = None
ax.axhline(math.e, ls="--", c="gray", lw=1); ax.text(5.55, math.e + .04, "e", color="gray", ha="right")
ax.axhline(2, ls=":", c="gray", lw=1); ax.text(5.55, 2.04, "2", color="gray", ha="right")
ax.set_xlabel(r"$x=k/\sqrt{q}$"); ax.set_ylabel(r"best found $\mathrm{tr}(A_S^4)/k^3$")
ax.set_title(r"Best found $\mathrm{tr}(A_S^4)/k^3$ vs $k/\sqrt{q}$ (lower bounds on the sup)")
ax.grid(alpha=.3); ax.legend(fontsize=8); fig.tight_layout()
fig.savefig("../img/tr4_fit.png", dpi=150)

# value at fixed x as a function of q (interpolate linearly in x on each q's points)
fig2, ax2 = plt.subplots(figsize=(6.2, 4.4))
tab = {}
for xv, m in [(1.0, "o"), (1.5, "s"), (2.0, "^"), (2.5, "v")]:
    vals = []
    for q in qs:
        s = Q == q
        if x[s].min() <= xv <= x[s].max():
            vals.append(float(np.interp(xv, x[s], y[s])))
        else:
            vals.append(None)
    tab[xv] = vals
    qq = [q for q, v in zip(qs, vals) if v is not None]; vv = [v for v in vals if v is not None]
    ax2.plot(qq, vv, marker=m, label=f"x={xv}")
ax2.set_xscale("log"); ax2.set_xlabel("q"); ax2.set_ylabel(r"best found $\mathrm{tr}(A_S^4)/k^3$")
ax2.axhline(math.e, ls="--", c="gray", lw=1); ax2.grid(alpha=.3); ax2.legend(fontsize=8)
ax2.set_title("Dependence on q at fixed k/sqrt(q)"); fig2.tight_layout()
fig2.savefig("../img/tr4_vs_q.png", dpi=150)
out["fixed_x_table"] = {"qs": qs, "values": {str(k): v for k, v in tab.items()}}
out["random_mean"] = float(np.mean([p["rnd"] for p in pts if p["k"] >= 60]))
out["points"] = pts
json.dump(out, open("results/fit.json", "w"), indent=1, default=float)
print("runs:", len(rows))
for q in qs:
    e = out["per_q"][q]
    print(q, {k: (np.round(v["params"], 3).tolist(), round(v["rmse"], 3)) if "params" in v else v for k, v in e.items() if k in ("exp", "pow")}, "x_at_e=", e.get("x_at_e"))
print("fixed-x table (rows x, cols q=%s):" % qs)
for k, v in tab.items(): print(k, [None if t is None else round(t, 3) for t in v])
print("random mean (k>=60): %.3f" % out["random_mean"])
