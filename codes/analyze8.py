import json, sys, numpy as np
M=["gmm","gmm10","kg_lts4","glmm_lts4","ours_batch","spark"]; NAME=dict(gmm="GMM full-cov, 1 init",gmm10="GMM full-cov, 10 inits",kg_lts4="K-graphs (LTS4)",glmm_lts4="GLMM (LTS4)",ours_batch="K-graphs batch (ours)",spark="SPARK-graphs (p=5%,r=3)")
for tag in sys.argv[1:]:
    R=[json.loads(l) for l in open(f"exp8_{tag}.log")]; n=len(R); orc=np.mean([r["oracle"] for r in R]); thr=.95*orc
    print(f"\n== {tag}: m={R[0]['m']} N={R[0]['N']} SNR={R[0]['snr']} dB, {n} seeds, oracle {orc:.3f} (fail: CAR<{thr:.3f})")
    for k in M:
        if k not in R[0]: continue
        ok=[r[k] for r in R if r[k]["status"]=="ok"]; bad=n-len(ok)
        if not ok: print(f"  {NAME[k]:26s} no successful runs ({R[0][k]['status']})"); continue
        c=np.array([r["car"] for r in ok]); t=np.array([r["time"] for r in ok])
        print(f"  {NAME[k]:26s} CAR {c.mean():.3f} (median {np.median(c):.3f}) fail {(c<thr).sum()}/{len(ok)} t_med {np.median(t):6.1f}s" + (f"  [{bad} timeouts/errors]" if bad else ""))
