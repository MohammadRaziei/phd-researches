"""Stress test of the transition region: configurations/noise levels chosen so that rho_A = RSS(A)/||y||^2 often lands in [0.3,0.6].
Compares A, hard05 (the 'if') and sm05 (smoothed step) on output SNR and success.  Usage: python3 exp_mid.py <first seed> <n seeds> <tag>"""
import sys, json, os, numpy as np
import exp_smooth as X
CFG = [dict(K=30, p=0.3, amp="flat"), dict(K=45, p=0.3, amp="flat"), dict(K=60, p=0.3, amp="flat"), dict(K=40, p=0.2, amp="flat"), dict(K=55, p=0.25, amp="flat"), dict(K=35, p=0.15, amp="flat")]
if __name__ == "__main__":
    s0, ns, tag = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; out = []
    for ci, kw in enumerate(CFG):
        for L in [20, 8, 5, 3]:
            for s in range(s0, s0 + ns): d = X.one(kw, L, s); d.update(cfg=ci, L=L); out.append(d)
        print("cfg", ci, "done", flush=True)
    os.makedirs("results", exist_ok=True); json.dump(out, open(f"results/mid_{tag}.json", "w"))
