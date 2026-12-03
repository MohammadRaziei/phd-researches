import json, sys, numpy as np
rng=np.random.default_rng(0)
def ci(d):
    d=np.asarray(d); b=d[rng.integers(0,len(d),(10000,len(d)))].mean(1); return np.percentile(b,[5,95])
M=["batch_t4","prune","sub5","sub10","warm5","warm10","warm2_r3","warm5_r3"]
for tag in sys.argv[1:]:
    R=[json.loads(l) for l in open(f"exp7_{tag}.log")]; n=len(R); orc=np.mean([r["oracle"] for r in R]); thr=.95*orc
    bt=np.array([r["batch_t4"]["time"] for r in R]); bc=np.array([r["batch_t4"]["car"] for r in R])
    print(f"\n== {tag}: m={R[0]['m']}, SNR={R[0]['snr']} dB, N={R[0]['N']}, {n} seeds, mean oracle {orc:.3f}, fail: CAR<{thr:.3f}; batch epochs median {np.median([r['batch_t4']['epochs'] for r in R]):.0f}")
    for k in M:
        c=np.array([r[k]["car"] for r in R]); t=np.array([r[k]["time"] for r in R]); lo,hi=ci(c-bc)
        print(f"{k:9s} CAR {c.mean():.3f} fail {(c<thr).sum():2d}/{n} t_med {np.median(t):5.2f}s speedup {np.median(bt/t):4.1f}x  dCAR {np.mean(c-bc):+.4f} [{lo:+.4f},{hi:+.4f}]")
    ex=max(abs(r["prune"]["car"]-r["batch_t4"]["car"]) for r in R); same=sum(r["prune"]["epochs"]==r["batch_t4"]["epochs"] for r in R)
    print(f"prune vs batch: max |dCAR|={ex:.4f}, same #epochs in {same}/{n}")
