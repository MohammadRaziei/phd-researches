import sys, time, json, numpy as np
import cx

N = 1024
U = np.fft.fft(np.eye(N)) / np.sqrt(N)      # unitary DFT (angular dictionary)


def make(kind, K, spread_db, snr, seed, p=0.3):
    rng = np.random.default_rng(seed)
    if kind == "pdft":                       # random sampling of a unitary DFT (complex analogue of the paper's mask x DCT)
        mask = rng.random(N) < p; A = U[mask, :]
    else:                                    # RIS-like: random unit-modulus phase pilots x angular DFT dictionary (not a tight frame)
        m = int(round(p * N)); Phi = np.exp(2j * np.pi * rng.random((m, N))) / np.sqrt(N); A = Phi @ U
    c = np.zeros(N, complex); idx = rng.choice(N, K, replace=False)
    amp = rng.uniform(1, 2, K) if spread_db == 0 else 10 ** (-rng.uniform(0, spread_db, K) / 20)
    c[idx] = amp * np.exp(2j * np.pi * rng.random(K))
    return cx.P(A, c, snr, rng)


def run_cell(kind, K, spread_db, snr, seeds, extra_lam=True):
    out = {k: [] for k in ["RESCUE", "RESCUE-noprune", "RESCUE-lam1/L", "OMP-K", "OMP-sigma", "SBL-learned", "SBL-sigma"]}
    for sd in seeds:
        pr = make(kind, K, spread_db, snr, 10_000 + sd); orc = cx.oracle_snr(pr)
        L = np.linalg.norm(pr.Am, 2) ** 2
        def rec(name, f):
            t = time.perf_counter(); r = f(); dt = (time.perf_counter() - t) * 1e3
            c, info = (r if isinstance(r, tuple) else (r, {}))
            s = pr.snr(c); out[name].append(dict(snr=s, gap=orc - s, ok=bool(np.isfinite(s) and s >= orc - 3 and info.get("stopped", True)),
                                                  stopped=info.get("stopped", True), div=info.get("diverged", False), pairs=info.get("pairs"),
                                                  ms=dt, ns=int(np.count_nonzero(c)), L=L))
        rec("RESCUE", lambda: cx.rescue(pr, do_prune=True))
        rec("RESCUE-noprune", lambda: cx.rescue(pr, do_prune=False))
        if extra_lam: rec("RESCUE-lam1/L", lambda: cx.rescue(pr, lam=1.0 / L, do_prune=True))
        rec("OMP-K", lambda: cx.omp(pr, K=K))
        rec("OMP-sigma", lambda: cx.omp(pr, sigma=pr.sigma))
        rec("SBL-learned", lambda: cx.sbl(pr, iters=100, gmin=1e-4))
        rec("SBL-sigma", lambda: cx.sbl(pr, iters=150, gmin=1e-6, sigma2=pr.sigma ** 2))
    return out


def summarize(out, K):
    rows = {}
    for k, v in out.items():
        if not v: continue
        g = np.array([x["gap"] for x in v]); ok = np.array([x["ok"] for x in v])
        pr = [x["pairs"] for x, o in zip(v, ok) if o and x["pairs"] is not None]
        rows[k] = dict(succ=100 * ok.mean(), gap_med=float(np.median(g[np.isfinite(g)])) if np.isfinite(g).any() else np.nan,
                       snr_med=float(np.median([x["snr"] for x in v if np.isfinite(x["snr"])] or [np.nan])),
                       pairs_med=float(np.median(pr)) if pr else None, ms_med=float(np.median([x["ms"] for x in v])),
                       ns_med=float(np.median([x["ns"] for x in v])), div=int(sum(x["div"] for x in v)),
                       stopped=100 * np.mean([x["stopped"] for x in v]))
    return rows


if __name__ == "__main__":
    nseed = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    cells = [("pdft", 30, 0, 20), ("pdft", 30, 0, 10), ("phase", 30, 0, 20), ("phase", 30, 0, 10), ("phase", 16, 20, 20), ("phase", 16, 20, 10)]
    allres = {}
    sel = [int(sys.argv[2])] if len(sys.argv) > 2 else range(len(cells))
    for kind, K, sp, snr in [cells[i] for i in sel]:
        t = time.time(); out = run_cell(kind, K, sp, snr, range(nseed)); rows = summarize(out, K); json.dump({"cell": f"{kind}|K{K}|spread{sp}|snr{snr}", "rows": rows}, open(f"cell_{kind}_{K}_{sp}_{snr}.json", "w"), default=float)
        key = f"{kind}|K{K}|spread{sp}|snr{snr}"; allres[key] = rows
        print(f"\n== {key}  ({time.time()-t:.0f}s, L=||A||^2 median {np.median([x['L'] for x in out['OMP-K']]):.2f})")
        print(f"{'method':16s} succ%  gap_dB  snr_dB  pairs  ms   |S|  div")
        for k, r in rows.items():
            print(f"{k:16s} {r['succ']:5.1f} {r['gap_med']:7.2f} {r['snr_med']:7.2f} {str(None if r['pairs_med'] is None else round(r['pairs_med'])):>6s} {r['ms_med']:6.1f} {r['ns_med']:5.0f} {r['div']:3d}", flush=True)
    json.dump(allres, open("results.json", "w"), indent=1, default=float)
