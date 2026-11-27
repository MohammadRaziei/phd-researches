"""2-D Lena (512x512, DCT2, Bernoulli mask) : P0 = IMAT.m as published vs M0 vs T2+CG.  python lena_p0.py
Metric: PSNR (255 peak) vs transform pairs.  Writes results/lena_p0.json"""
import json, sys, numpy as np
from scipy.fft import dctn, idctn
from PIL import Image
import imat_accel as ia
from imat_accel import *

IMG = np.array(Image.open("Lena.bmp")).astype(float); R, C = IMG.shape; N2 = R * C
CT = dctn(IMG, norm="ortho").ravel()

class Problem2D(Problem):
    def __init__(self, mask):
        self.N, self.c_true = N2, CT; self.mask = mask.ravel().astype(bool)
        self.m = int(self.mask.sum()); self.p = self.m / N2
        self.d = np.ones(N2); self.w = np.ones(N2); self.pairs = 0.0; self.sigma = 0.0
        self.y = self.mask * IMG.ravel(); self.scale = 1.0 / self.p
    def A(self, c):  self.pairs += 0.5; return self.mask * idctn(c.reshape(R, C), norm="ortho").ravel()
    def At(self, r): self.pairs += 0.5; return dctn((self.mask * r).reshape(R, C), norm="ortho").ravel()
    def snr(self, c):   # PSNR (orthonormal transform: ||c-ct|| = ||x-img||)
        e = np.sum((c - CT) ** 2); return np.inf if e == 0 else 10 * np.log10(255.0 ** 2 * N2 / e)

# 2-D versions of the two helpers P0 needs
def mov_avrg_2d(x, M):
    s = x * M; w = np.zeros_like(s)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1): w += np.roll(np.roll(s, -di, 0), -dj, 1)
    out = x.copy(); sel = (M == 0); sel[:2] = False; sel[-2:] = False; sel[:, :2] = False; sel[:, -2:] = False
    out[sel] = (w / 9)[sel]; return out

def run_p0_2d(prob, M, lam=1.8, itermax=100, eps=1e-4):
    prob.pairs = 0.0
    Y = mov_avrg_2d(IMG, M); tdY = dctn(Y, norm="ortho"); prob.pairs += 0.5
    T0 = 0.5 * abs(tdY.max() + 0.1); alpha = abs(np.diff(-np.sort(-tdY, axis=0), axis=0).mean())   # MATLAB sort/diff: dim 1
    nY = np.linalg.norm(Y, 2)                                                                       # MATLAB norm(matrix) = spectral
    c = np.zeros(N2); c_old = np.zeros(N2); hist = []
    for k in range(1, itermax + 1):
        g, _ = prob.grad(c); u = c + lam * g
        c = np.where(np.abs(u) > T0 * np.exp(-alpha * (k - 1)), u, 0.0)
        if np.linalg.norm((c_old - c).reshape(R, C), 2) / nY < eps: break
        c_old = c; hist.append((prob.pairs, prob.snr(c)))
    return hist, dict(T0=T0, alpha=alpha, iters=k)

def best_at(hist, budget):
    h = [s for p, s in hist if p <= budget]; return max(h) if h else np.nan
def pairs_to(hist, tgt):
    for p, s in hist:
        if s >= tgt: return p
    return np.inf

def main(srate=0.2, test=(0, 1, 2, 3, 4), tune=(100, 101)):
    out = {}
    def mk(seed): return np.random.default_rng(seed).random((R, C)) < srate
    # tune alpha (M0s, M0) / T2 nu on tune seeds: maximise PSNR at a 30-pair budget
    def budget_psnr(kw, seeds):
        v = []
        for s in seeds:
            pr = Problem2D(mk(s)); r = run(pr, maxit=40, **kw); v.append(best_at(r.hist, 30))
        return np.mean(v)
    AL = (0.1, 0.2, 0.3, 0.4, 0.6, 0.8)
    grid_pt = [dict(method="plain", lam=1.8, alpha=a) for a in AL]            # P0 step (lam=1.8), alpha tuned
    grid_m0 = [dict(method="plain", lam="richardson", alpha=a) for a in AL]   # M0: Richardson step, alpha tuned
    grid_t2 = [dict(method="cg", schedule="residual", lam=1.8, nu=v) for v in (0.1, 0.2, 0.35, 0.5, 1.0)]
    best = {}
    for name, grid in (("M0s", grid_pt), ("M0", grid_m0), ("T2+CG", grid_t2)):
        sc = [(budget_psnr(g, tune), g) for g in grid]; best[name] = max(sc, key=lambda t: t[0])[1]
        print(name, "tuned ->", best[name], [round(s, 2) for s, _ in sc], flush=True)
    rows = {k: [] for k in ("P0", "M0s", "M0", "T2+CG")}
    for s in test:
        M = mk(s).astype(float)
        pr = Problem2D(M); h, info = run_p0_2d(pr, M); rows["P0"].append(dict(hist=h, **info))
        for name in ("M0s", "M0", "T2+CG"):
            pr = Problem2D(M); r = run(pr, maxit=40, **best[name]); rows[name].append(dict(hist=[(float(a), float(b)) for a, b in r.hist]))
        p0 = rows["P0"][-1]; print(f"seed {s}: P0 T0={info['T0']:.0f} alpha={info['alpha']:.3f} iters={info['iters']} pairs={h[-1][0]:.1f} final {h[-1][1]:.2f} dB | "
              f"M0s @{h[-1][0]:.1f}p {best_at(rows['M0s'][-1]['hist'], h[-1][0]):.2f} | M0 {best_at(rows['M0'][-1]['hist'], h[-1][0]):.2f} | T2+CG @{h[-1][0]:.1f}p {best_at(rows['T2+CG'][-1]['hist'], h[-1][0]):.2f}", flush=True)
    out = dict(srate=srate, best={k: v for k, v in best.items()}, rows=rows)
    json.dump(out, open("results/lena_p0.json", "w"), default=float)
    # summary
    print("\nSUMMARY (mean over seeds)")
    fin = np.array([r["hist"][-1][1] for r in rows["P0"]]); pp = np.array([r["hist"][-1][0] for r in rows["P0"]])
    print(f"P0 final PSNR {fin.mean():.2f} dB at {pp.mean():.1f} pairs (stopped by eps rule)")
    for name in ("M0s", "M0", "T2+CG"):
        print(name, "PSNR at P0's pair count:", np.round(np.mean([best_at(r["hist"], p) for r, p in zip(rows[name], pp)]), 2),
              "| best within 30 pairs:", np.round(np.mean([best_at(r["hist"], 30) for r in rows[name]]), 2),
              "| pairs to reach P0's final PSNR:", [pairs_to(r["hist"], f - 0.01) for r, f in zip(rows[name], fin)])

if __name__ == "__main__":
    main()
