"""P0 = published IMAT.m rules (T0, alpha from data, relative-change stop, lam=1.8) on the Sec.-10 scenarios, TEST seeds 0-19.
Compared with the tuned results already in results/bench.json.  Writes results/bench_p0.json.   python bench_p0.py"""
import json, numpy as np
from imat_accel import *
from config import SCEN, TEST

def main():
    old = json.load(open("results/bench.json"))["res"]; out = {}
    for sn, (scen, target) in SCEN.items():
        pairs, fin, its, T0s, als, reach = [], [], [], [], [], []
        for s in TEST:
            pr = make_problem(seed=s, **scen)
            with np.errstate(all="ignore"): r = run_p0(pr)
            pairs.append(r.pairs_to(target)); fin.append(r.hist[-1][1] if r.hist else -np.inf)
            its.append(r.info["iters"]); T0s.append(r.info["T0"]); als.append(r.info["alpha"])
        v = np.array(pairs); ok = np.isfinite(v)
        out[sn] = dict(pairs=[None if not np.isfinite(x) else float(x) for x in v], final_snr=[float(x) for x in fin],
                       iters=its, alpha=als, T0=T0s)
        def med(name):
            p = np.array([np.inf if x is None else x for x in old[sn][name]["pairs"]]); o = np.isfinite(p)
            return (np.median(p[o]) if o.any() else np.nan), o.mean()
        m_site, s_site = med("M0s (lam=1.8)"); m_r, s_r = med("M0"); m_t, s_t = med("T2 residual+M2")
        print(f"{sn:26s} P0: median {np.median(v[ok]) if ok.any() else float('nan'):5.1f} pairs, success {ok.mean():4.0%}, "
              f"final SNR med {np.median(fin):5.1f} dB, iters med {np.median(its):4.0f}, alpha med {np.median(als):.4f} | "
              f"M0s (lam=1.8, alpha tuned) {m_site:5.1f} ({s_site:.0%}) | M0 {m_r:5.1f} ({s_r:.0%}) | T2+CG {m_t:5.1f} ({s_t:.0%})", flush=True)
    json.dump(out, open("results/bench_p0.json", "w"), indent=1)

if __name__ == "__main__":
    main()
