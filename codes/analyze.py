import json, numpy as np, collections
R = json.load(open("phase_raw.json"))
SC = ["uniform", "degree", "coh0.5", "coh1.0"]
def wilson(k, n, z=1.96):
    if n == 0: return 0, 0
    ph = k / n; d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d; h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return ph, h
def cell(rows, key, thr):
    k = sum(1 for r in rows if key(r) > thr); ph, h = wilson(k, len(rows)); return f"{ph:.2f}±{h:.2f}"
def sel(**kw): return [r for r in R if all(r[a] == b for a, b in kw.items())]
graphs = ["RGG", "BA", "ER", "WS"]
print("Success = SNR>30 dB (IMATGI). Wilson 95% half-width. n per cell =", len(sel(g="RGG", supp="all", K=30, p=0.4, sc="uniform")))
print("\n== A. success vs p (K=30, support over all frequencies) ==")
for g in graphs:
    print(f"\n{g}\n  {'p':>5s} " + " ".join(f"{s:>12s}" for s in SC) + "   | identifiable (sigma_min>0.05): " + " ".join(f"{s:>6s}" for s in SC))
    for p in (0.15, 0.2, 0.3, 0.4, 0.5, 0.6):
        a = " ".join(f"{cell(sel(g=g,supp='all',K=30,p=p,sc=s),lambda r:r['imat'],30):>12s}" for s in SC)
        b = " ".join(f"{np.mean([r['smin']>0.05 for r in sel(g=g,supp='all',K=30,p=p,sc=s)]):6.2f}" for s in SC)
        print(f"  {p:5.2f} {a}   | {b}")
print("\n== D. success vs K (p=0.4) ==")
for g in graphs:
    print(f"\n{g}\n  {'K':>5s} " + " ".join(f"{s:>12s}" for s in SC))
    for K in (10, 20, 30, 40, 50):
        print(f"  {K:5d} " + " ".join(f"{cell(sel(g=g,supp='all',K=K,p=0.4,sc=s),lambda r:r['imat'],30):>12s}" for s in SC))
print("\n== B. support drawn only from lowest 20% frequencies (K=30, p=0.4) ==")
for g in graphs:
    print(f"  {g:4s} " + " ".join(f"{s}:{cell(sel(g=g,supp='low',K=30,p=0.4,sc=s),lambda r:r['imat'],30)}" for s in SC))
print("\n== C. algorithm independence (K=30, p=0.4, all freqs): success SNR>30 ==")
for g in graphs:
    print(f"\n{g}")
    for alg in ("imat", "omp", "iht"):
        print(f"  {alg:5s} " + " ".join(f"{s}:{cell(sel(g=g,supp='all',K=30,p=0.4,sc=s),lambda r,a=alg:r[a],30)}" for s in SC))
print("\n== sanity: mean realized #samples per scheme (RGG, p=0.4) ==", {s: round(np.mean([r['ns'] for r in sel(g='RGG',supp='all',K=30,p=0.4,sc=s)]), 1) for s in SC})
