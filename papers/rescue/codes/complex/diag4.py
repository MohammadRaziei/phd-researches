# DIAGNOSTIC: where does pruning destroy the support in the failing cell (pdft, K=51, p=0.2, 10 dB, rho=5% core + prune a=5)?
# Instrumented copy of cx.prune (same logic); asserts identical output to cx.prune.
import numpy as np, cx, run_main as R
from cx import _re, cg_support

def prune_log(prob, c, a=5.0, tol=1e-9, ncg=80, fmax=60.0):
    N = prob.N; idx = np.flatnonzero(c); log = dict(s0=len(idx), true0=int(np.isin(idx, np.flatnonzero(prob.c_true)).sum()))
    b = prob.At(prob.y); yy = _re(prob.y, prob.y)
    def fit(idx, x):
        bS = b[idx]; r = bS - prob.Fmv(idx, x)
        x, r = cg_support(prob, idx, x, r, tol, ncg, max(np.linalg.norm(bS), 1e-300)); return x, yy - _re(x, bS) - _re(x, r)
    x, rss = fit(idx, c[idx].copy()); s = len(idx); sig2 = rss / max(prob.m - s, 1); log["sig2_ratio0"] = sig2 / prob.sigma ** 2
    drop = (prob.m / N * np.abs(x) ** 2 / sig2 <= a * np.log(N / s)); T = np.isin(idx, np.flatnonzero(prob.c_true))
    log["batch_dropped"] = int(drop.sum()); log["batch_dropped_true"] = int((drop & T).sum())
    if drop.any() and (~drop).sum() >= 1:
        idx, x = idx[~drop], x[~drop]; x, rss = fit(idx, x)
    log["s1"] = len(idx); log["true1"] = int(np.isin(idx, np.flatnonzero(prob.c_true)).sum()); steps = []
    while len(idx) > 1:
        thr = a * np.log(N / len(idx)); j = int(np.argmin(np.abs(x))); keep = np.arange(len(idx)) != j
        idx2, x2 = idx[keep], x[keep]; sig2 = rss / max(prob.m - len(idx), 1); x2, rss2 = fit(idx2, x2); F = (rss2 - rss) / sig2 if sig2 > 0 else np.inf
        steps.append((len(idx), bool(prob.c_true[idx[j]] != 0), sig2 / prob.sigma ** 2, F, min(thr, fmax)))
        if F > min(thr, fmax): break
        idx, x, rss = idx2, x2, rss2
    out = np.zeros(N, dtype=c.dtype); out[idx] = x; log["steps"] = steps; log["s_final"] = len(idx); log["true_final"] = int(np.isin(idx, np.flatnonzero(prob.c_true)).sum())
    return out, log

rows = []
for sd in range(40):
    pr = R.make("pdft", 51, 0, 10, 60_000 + sd, p=0.2); orc = cx.oracle_snr(pr)
    c, info = cx.rescue_core(pr, rho=0.05); c0 = c.copy()
    out, lg = prune_log(pr, c0); ref = cx.prune(pr, c0.copy()); assert np.allclose(out, ref, atol=1e-9), "instrumented copy differs"
    lg["ok"] = bool(pr.snr(out) >= orc - 3); rows.append(lg)
print("cases", len(rows), "| pruning result ok:", sum(r["ok"] for r in rows))
for name, sel in [("ok", [r for r in rows if r["ok"]]), ("failed", [r for r in rows if not r["ok"]])]:
    if not sel: continue
    print(f"\n[{name}] n={len(sel)}  median: core support {np.median([r['s0'] for r in sel]):.0f} (true in it {np.median([r['true0'] for r in sel]):.0f}/51),"
          f" sigma_hat^2/sigma^2 before pruning {np.median([r['sig2_ratio0'] for r in sel]):.2f}")
    print(f"   batch step: dropped {np.median([r['batch_dropped'] for r in sel]):.0f} (true among them {np.median([r['batch_dropped_true'] for r in sel]):.0f}); after batch: support {np.median([r['s1'] for r in sel]):.0f}, true {np.median([r['true1'] for r in sel]):.0f}")
    print(f"   loop removals {np.median([len(r['steps'])-1 for r in sel]):.0f} (median); final support {np.median([r['s_final'] for r in sel]):.0f}, true {np.median([r['true_final'] for r in sel]):.0f}")
f = [r for r in rows if not r["ok"]][:1]
for r in f:
    print("\nexample failed seed: s0=%d true0=%d sig2/sigma2=%.2f batch dropped %d (true %d) -> s1=%d true1=%d"%(r["s0"],r["true0"],r["sig2_ratio0"],r["batch_dropped"],r["batch_dropped_true"],r["s1"],r["true1"]))
    print("   first/last loop steps (s, removed_is_true, sig2/true_sigma2, F, thr):");
    for st in r["steps"][:4] + r["steps"][-3:]: print("   ", tuple(round(v,2) if isinstance(v,float) else v for v in st))

print("\n--- first removal of a TRUE coefficient (failed cases) ---")
rec = []
for r in rows:
    if r["ok"]: continue
    for i, (s, istrue, ratio, F, thr) in enumerate(r["steps"]):
        if istrue:
            nxt = r["steps"][i + 1] if i + 1 < len(r["steps"]) else None
            rec.append((s, ratio, F, thr, nxt[2] if nxt else np.nan, nxt[3] if nxt else np.nan, i)); break
rec = np.array(rec, float)
print("n=%d  support size at that moment: median %.0f (K=51) | sigma_hat^2/sigma^2: median %.2f | F %.1f vs threshold %.1f"%(len(rec), np.median(rec[:,0]), np.median(rec[:,1]), np.median(rec[:,2]), np.median(rec[:,3])))
print("one step later: sigma_hat^2/sigma^2 median %.2f, F median %.1f (threshold barely changes) | all false entries removed before it in %d/%d cases"%(np.nanmedian(rec[:,4]), np.nanmedian(rec[:,5]), int(sum(1 for r in rows if (not r['ok']) and r['steps'] and all(not t for (_,t,_,_,_) in r['steps'][:next((i for i,(_,t,_,_,_) in enumerate(r['steps']) if t), len(r['steps']))]) )), len(rec)))
ss = [ (s,ratio) for r in rows if not r["ok"] for (s,t,ratio,F,thr) in r["steps"] if 50<=s<=56 ]
print("sigma_hat^2/sigma^2 while support is 50..56 (about K): median %.2f"%np.median([x[1] for x in ss]))
