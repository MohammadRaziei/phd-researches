"""Aggregation of the ell2 / mask-statistic simulations.  python3 ell2_agg.py {1|1b|2|2b|model|twin}
Expects the JSON files written by ell2_sim1.py (r1a.json, r1b.json), ell2_sim1b.py (r1b_a.json, r1b_b.json),
ell2_sim2.py (r2a.json, r2b.json), ell2_sim2b.py (r2c_a.json, r2c_b.json), ell2_twin.py (twin.json) in the current directory."""
import json, sys, numpy as np
from math import comb
def load(*fs): return sum((json.load(open(f)) for f in fs), [])
def auc(s, y):
    s1, s0 = s[y == 1], s[y == 0]; return (s1[:, None] > s0[None]).mean() + 0.5 * (s1[:, None] == s0[None]).mean()
mode = sys.argv[1]
if mode == "1":
    R = load('r1a.json', 'r1b.json'); n = len(R); names = list(R[0].keys()); base = np.array([r['uniform']['ok'] for r in R], float)
    print(f"{n} RGG graphs, N=500 K=30 p=0.4 eta=0.5, Bernoulli, IMATGI success (SNR>30)\n")
    print(f"{'method':26s} {'succ':>5s} {'se':>5s} {'Spearman':>8s} {'top5%':>6s} {'ident':>5s} {'#samp':>6s} | {'gain vs unif':>12s} {'paired se':>9s}")
    rows = []
    for nm in names:
        s = np.array([r[nm]['ok'] for r in R], float); d = s - base
        sp = [r[nm]['sp'] for r in R if r[nm]['sp'] is not None]; tp = [r[nm]['top'] for r in R if r[nm]['top'] is not None]
        rows.append((s.mean(), nm, s.std() / np.sqrt(n), np.mean(sp) if sp else np.nan, np.mean(tp) if tp else np.nan,
                     np.mean([r[nm]['smin'] > 0.05 for r in R]), np.mean([r[nm]['ns'] for r in R]), d.mean(), d.std() / np.sqrt(n)))
    for r in sorted(rows, key=lambda z: -z[0]):
        print(f"{r[1]:26s} {r[0]:5.2f} {r[2]:5.2f} {r[3]:8.2f} {r[4]:6.2f} {r[5]:5.2f} {r[6]:6.0f} | {r[7]:+12.2f} {r[8]:9.2f}")
elif mode == "1b":
    R = load('r1b_a.json', 'r1b_b.json'); print(len(R), "graphs; uniform:", round(np.mean([r['uniform'] for r in R]), 2))
    ests = ["exact mu2", "exact sumU4", "l2 M=300 S=100", "l2 M=600 S=100", "l2 M=1200 S=100"]
    print(f"{'estimator':18s}" + "".join(f"{'g='+str(g)+' eta='+str(e):>15s}" for g in (1, 2) for e in (0.5, 1.0)))
    for e in ests: print(f"{e:18s}" + "".join(f"{np.mean([r[f'{e} | g={g} eta={et}'] for r in R]):15.2f}" for g in (1, 2) for et in (0.5, 1.0)))
elif mode == "2":
    R = load('r2a.json', 'r2b.json'); n = len(R); stats = ["smin", "omin", "wex0.021", "wex0.050", "west300", "west600"]
    rows = [r for g in R for r in g['rows']]; ok = np.array([r['ok'] for r in rows], float)
    print(f"{n} graphs x 8 uniform fixed-size masks (m=200, p=0.4), K=30. Mean success of a random uniform mask: {ok.mean():.2f}\n")
    print(f"{'statistic':10s} {'pooled AUC':>11s} | best-of-k success: k=2   k=4   k=8")
    for st in stats:
        bk = [np.mean([max(g['rows'][q:q + k], key=lambda r: r[st])['ok'] for g in R for q in range(0, 8, k)]) for k in (2, 4, 8)]
        print(f"{st:10s} {auc(np.array([r[st] for r in rows]), ok):11.2f} |                  {bk[0]:.2f}  {bk[1]:.2f}  {bk[2]:.2f}")
    print("\nreferences (same graphs/supports, Bernoulli, budget ~200):")
    for k in ("coh_exact", "coh_l2", "coh_l2_eta1"): print(f"  {k:12s}", round(np.mean([g['ref'][k] for g in R]), 2))
elif mode == "2b":
    R = load('r2c_a.json', 'r2c_b.json'); rows = [r for g in R for r in g]; ok = np.array([r['ok'] for r in rows], float)
    print(f"{len(R)} graphs x 8 masks; baseline success {ok.mean():.2f}\n{'statistic (higher = better mask)':36s} {'pooled AUC':>10s} | best-of-k: k=2   k=4   k=8")
    out = []
    for k in [k for k in rows[0] if k != "ok"]:
        bk = [np.mean([max(g[q:q + kk], key=lambda r: r[k])['ok'] for g in R for q in range(0, 8, kk)]) for kk in (2, 4, 8)]
        out.append((auc(np.array([r[k] for r in rows]), ok), k, bk))
    for a1, k, bk in sorted(out, reverse=True): print(f"{k:36s} {a1:10.2f} |            {bk[0]:.2f}  {bk[1]:.2f}  {bk[2]:.2f}")
elif mode == "model":
    R = load('r2c_a.json', 'r2c_b.json'); rows = [r for g in R for r in g]; N, K = 500, 30
    pred = lambda b: comb(N - b, K) / comb(N, K) if b <= N - K else 0.0
    print(f"uniform fixed-size masks: observed success {np.mean([r['ok'] for r in rows]):.2f}")
    for tau in (0.05, 0.1, 0.15, 0.2):
        b = np.array([-r[f'cnt_ex{tau}'] for r in rows]); print(f"  tau={tau}: mean b={b.mean():.1f}  predicted success {np.mean([pred(int(x)) for x in b]):.2f}")
elif mode == "twin":
    R = load('twin.json'); g = lambda k: np.array([r[k] for r in R]); sc = g('sc'); ok = (g('snr') > 30).astype(float); kap = g('kappa'); n = int((sc == 'uniform').sum())
    print(f"{n} masks per scheme (100 RGGs x 4 paired masks), N=500, K=30, expected budget 200; mean number of twin classes {g('F')[sc=='twin'].mean():.1f}\n")
    print(f"{'scheme':10s} {'#samples':>8s} {'success':>8s} {'se':>5s} {'P(k>=3)':>8s} {'#eig o<.07':>10s} {'#eig o<.2':>10s}")
    for s_ in ('uniform', 'twin', 'twin_full', 'coherence'):
        m = sc == s_; print(f"{s_:10s} {g('n')[m].mean():8.1f} {ok[m].mean():8.2f} {ok[m].std()/np.sqrt(m.sum()):5.2f} {(kap[m]>=3).mean():8.2f} {g('b07')[m].mean():10.2f} {g('b02')[m].mean():10.2f}")
    u, c, t, tf = (ok[sc == s_] for s_ in ('uniform', 'coherence', 'twin', 'twin_full'))
    for nm, d in (("twin_full - uniform", tf - u), ("twin_full - twin", tf - t), ("coherence - twin_full", c - tf), ("coherence - uniform", c - u)):
        print(f"paired diff {nm:22s} {d.mean():+.2f} +- {d.std()/np.sqrt(len(d)):.2f}")
    for s_ in ('twin', 'twin_full'):
        f = ok[sc == s_] == 0; k = kap[sc == s_]; print(f"{s_}: failures {int(f.sum())}; with kappa>=3: {int((k[f]>=3).sum())}; with kappa<3: {int((k[f]<3).sum())}")
