"""Figure: spectral model (Wachter edges) against the true extreme eigenvalues of F_S = A_S^H A_S.

(a) random mask with exactly round(pN) samples and random support of size sN, 8 draws per point (bars: min..max over draws);
(b) the supports that SA-IMAT actually produces on scenario S1b (seed 210000): true edges of F_{S_i} against the model edges at s_i.
Writes ../article/fig_spectrum.pdf and prints the largest deviations.   N = 1024, orthonormal DCT.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.fft import dct
from scenarios import N, make
from sa_imat import step_params

HERE = os.path.dirname(os.path.abspath(__file__))
SYN = dct(np.eye(N), norm="ortho", axis=0).T            # synthesis matrix (columns = DCT atoms)


def model_edges(p, s):
    lo = (np.sqrt(p * (1 - s)) - np.sqrt(s * (1 - p))) ** 2
    hi = 1.0 if p + s > 1 else (np.sqrt(p * (1 - s)) + np.sqrt(s * (1 - p))) ** 2
    return lo, hi


def true_edges(mask, S):
    ev = np.linalg.eigvalsh((mask[:, None] * SYN[:, S]).T @ (mask[:, None] * SYN[:, S]))
    return ev[0], ev[-1]


def panel_a(ax, rng):
    colors = {0.3: "tab:blue", 0.6: "tab:green", 0.9: "tab:red"}
    dev = []
    for p in colors:
        sg = np.linspace(0.02, min(0.6, p - 0.02), 9)
        ss = np.linspace(0.02, p - 0.02, 60)
        ax.plot(ss, [model_edges(p, s)[0] for s in ss], color=colors[p], lw=1)
        ax.plot(ss, [model_edges(p, s)[1] for s in ss], color=colors[p], lw=1, ls="--")
        for s in sg:
            lo, hi = [], []
            for _ in range(8):
                mask = np.zeros(N, bool); mask[rng.choice(N, round(p * N), replace=False)] = True
                a, b = true_edges(mask, rng.choice(N, round(s * N), replace=False)); lo.append(a); hi.append(b)
            ml, mh = model_edges(p, s)
            dev.append((p, s, abs(np.mean(lo) - ml), abs(np.mean(hi) - mh)))
            for v, c in ((lo, "o"), (hi, "s")):
                ax.errorbar(s, np.mean(v), yerr=[[np.mean(v) - min(v)], [max(v) - np.mean(v)]], fmt=c, ms=3, color=colors[p], capsize=1.5, lw=0.8)
    ax.set_xlabel("support density $s=|S|/N$"); ax.set_ylabel("eigenvalues of $F_S$")
    ax.set_title("(a) random support", fontsize=9)
    for p, c in colors.items(): ax.plot([], [], color=c, label=f"$p={p}$")
    ax.plot([], [], "k-", label="model $\\hat\\mu_{\\min}$"); ax.plot([], [], "k--", label="model $\\hat\\mu_{\\max}$")
    ax.plot([], [], "ko", ms=3, label="true $\\mu_{\\min}$"); ax.plot([], [], "ks", ms=3, label="true $\\mu_{\\max}$")
    ax.legend(fontsize=6, ncol=2, loc="center right")
    return dev


def panel_b(ax):
    prob, _ = make("S1b", 210000); p, y, A, AH = prob.p, prob.y, prob.A, prob.AH
    c = prev = np.zeros(N); tau = None; its, tl, th, ml, mh, ss = [], [], [], [], [], []
    for i in range(1, 16):
        s = np.count_nonzero(c) / N
        if s > 0:
            lo, hi = true_edges(prob.mask.astype(float), np.flatnonzero(c)); a, b = model_edges(p, s)
            its.append(i); tl.append(lo); th.append(hi); ml.append(a); mh.append(b); ss.append(s)
        g, beta, rho = step_params("sa", p, s)
        u = c + g * AH(y - A(c)) + beta * (c - prev)
        tau = 0.9 * np.abs(u).max() if tau is None else tau * np.exp(-(0.8 if rho <= 0 else min(0.8, 0.14 * np.log(1 / rho))))
        prev, c = c, np.where(np.abs(u) > tau, u, 0.0)
    ax.plot(its, ml, "b-", label="model $\\hat\\mu_{\\min}$"); ax.plot(its, mh, "r--", label="model $\\hat\\mu_{\\max}$")
    ax.plot(its, tl, "bo", ms=3, label="true $\\mu_{\\min}$"); ax.plot(its, th, "rs", ms=3, label="true $\\mu_{\\max}$")
    ax.set_xlabel("iteration $i$"); ax.set_title("(b) supports of SA-IMAT, S1b", fontsize=9); ax.legend(fontsize=6)
    return np.max(np.abs(np.array(tl) - ml)), np.max(np.abs(np.array(th) - mh)), min(ss), max(ss)


if __name__ == "__main__":
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    dev = panel_a(axs[0], np.random.default_rng(0)); (db_lo, db_hi, s0, s1) = panel_b(axs[1])
    plt.tight_layout(); plt.savefig(os.path.join(HERE, "..", "article", "fig_spectrum.pdf"))
    d = np.array(dev)
    print(f"(a) random supports: max |true-model| of the mean: mu_min {d[:,2].max():.3f}, mu_max {d[:,3].max():.3f}; "
          f"relative to the edge: mu_min {np.max(d[:,2]/np.maximum(1e-9,[model_edges(p,s)[0] for p,s,_,_ in dev])):.2f}")
    print(f"(b) SA-IMAT supports on S1b (s from {s0:.3f} to {s1:.3f}): max |true-model|  mu_min {db_lo:.3f}, mu_max {db_hi:.3f}")
