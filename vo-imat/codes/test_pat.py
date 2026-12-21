"""Shared test harness for vo-new (all exploration scripts in this folder import it).

run(y, A, AH, p, alpha, nit, c_true, target, mode, bmap, sg) -> (hit, t_hit, t_total, snr_list, ||c_true||^2/N); T.LAST_REL = ||r||/||y|| per iteration.
cell(scn, (name, mode, bmap, sg), alpha, seeds) -> "pairs / ms / success% / SNR dB" (images: "- / ms / - / PSNR dB").
mode : imat | o1 | o2.   bmap : raw (beta) | f1 (beta/(1+beta)).   EDGE env var: new (b = 1 for p+s>1, default) | old (Wachter only).
sg is a space-separated token string:
  fixE      constant safety factor eta = E            old       adaptive safeguard (x0.5 if residual rises, else x1.2, cap 1)
  kapK      automatic threshold alpha_i = min(AMAX, K ln(1/rho_i))  (AMAX env var, default 0.8; without it alpha is the argument)
  rs rsr    momentum restart on the residual (hard / soft)       pat patb   patient threshold (decays only if the residual improved)
  kA kB     proportional-shrink eta                              (explored, negative results: see ../NOTES.md section 7)
vo-new = mode o2, bmap f1, EDGE new, sg "fix0.85 kap0.14".
Time counts only the algorithm; error bookkeeping is excluded.  Run from papers/imat-r/codes:
    PYTHONPATH=.:../../../vo-imat/archive:../../../vo-imat/codes python3 ../../../vo-imat/codes/<script>.py
"""
import sys, time
import numpy as np
import beta_mech as B

SCN = ["S1b sparse K=60", "S3a K=75", "S4 K=70", "X1 dense K=90 p=0.4", "X2 dense K=80 p=0.3", "H2 p=0.9 K=500", "N10 K=30 p=0.3", "N30 K=30 p=0.3", "IMG p=0.5", "IMG p=0.3"]
BETA = {"raw": lambda b: b, "f1": lambda b: b / (1 + b)}
# (name, mode, beta map, safeguard)
import os
EDGE = os.environ.get("EDGE", "new")
AMAX = float(os.environ.get("AMAX", "0.8"))
METHODS = [("o2f1", "o2", "f1", ""), ("o2f1+sg", "o2", "f1", "old"), ("o2f1+pat", "o2", "f1", "pat"), ("o2f1+pat+sg", "o2", "f1", "old pat"), ("o2f1+patb", "o2", "f1", "patb"), ("o2f1+patb+sg", "o2", "f1", "old patb")]


def run(y, A, AH, p, alpha, nit, c_true, target, mode, bmap, sg):
    tau = None; mb = np.inf; rels = []; yn = np.linalg.norm(y)
    c = prev = np.zeros_like(AH(y)); eta, r_old, T0, hit, hit_t, tacc = 1.0, np.inf, None, None, None, 0.0; nc = np.linalg.norm(c_true); snr = []
    for i in range(1, nit + 1):
        t = time.perf_counter()
        r = y - A(c); rn = np.linalg.norm(r); rels.append(rn / yn); s = np.count_nonzero(c) / c.size
        if EDGE == "new":
            ea = (np.sqrt(p * (1 - s)) - np.sqrt(s * (1 - p))) ** 2; eb = 1.0 if p + s > 1 else (np.sqrt(p * (1 - s)) + np.sqrt(s * (1 - p))) ** 2
            g1 = 2 / (ea + eb); b0 = ((np.sqrt(eb) - np.sqrt(ea)) / (np.sqrt(eb) + np.sqrt(ea))) ** 2
        else:
            ea = (np.sqrt(p * (1 - s)) - np.sqrt(s * (1 - p))) ** 2; eb = (np.sqrt(p * (1 - s)) + np.sqrt(s * (1 - p))) ** 2
            g1 = 1 / (p + s - 2 * p * s); b0 = s * (1 - p) / (p * (1 - s))
        beta = BETA[bmap](b0) if mode == "o2" else 0.0
        tk = sg.split()
        if "old" in tk: eta = 0.5 * eta if rn > r_old else min(1.0, 1.2 * eta)
        for t_ in tk:
            if t_.startswith("fix"): eta = float(t_[3:])
        if "kA" in tk or "kB" in tk:
            uu = r_old / rn if (np.isfinite(r_old) and rn > 0) else 1.0
            rr = (np.sqrt(eb) - np.sqrt(ea)) / (np.sqrt(eb) + np.sqrt(ea))
            ff = uu if uu < 1 else (1.2 if "kA" in tk else (1 / rr if rr > 0 else 1e9))
            eta = min(1.0, eta * ff)
        if "rs" in tk: beta *= 1.0 if rn <= r_old else 0.0
        if "rsr" in tk and np.isfinite(r_old) and rn > 0: beta *= min(1.0, r_old / rn)
        improved = rn <= r_old; improved_b = rn <= mb; mb = min(mb, rn)
        r_old = rn
        gamma = 1.0 if mode == "imat" else eta * (1 + beta) * g1
        u = c + gamma * AH(r) + beta * (c - prev)
        kp = [float(x[3:]) for x in tk if x.startswith("kap")]
        if tau is None: tau = 0.9 * np.abs(u).max()
        elif kp:
            rho = (np.sqrt(eb) - np.sqrt(ea)) / (np.sqrt(eb) + np.sqrt(ea))
            tau *= np.exp(-(AMAX if rho <= 0 else min(AMAX, kp[0] * np.log(1 / rho))))
        elif ("pat" in tk and improved) or ("patb" in tk and improved_b) or ("pat" not in tk and "patb" not in tk): tau *= np.exp(-alpha)
        prev, c = c, np.where(np.abs(u) > tau, u, 0.0)
        tacc += time.perf_counter() - t
        e = np.linalg.norm(c - c_true); v = 20 * np.log10(nc / e) if e > 0 and np.isfinite(e) else (300.0 if e == 0 else -300.0)
        snr.append(v)
        if target is not None and hit is None and v >= target: hit, hit_t = i, tacc
    global LAST_REL; LAST_REL = rels
    return hit, hit_t, tacc, snr, nc ** 2 / c_true.size


def cell(scn, m, alpha, seeds):
    img, out = scn.startswith("IMG"), []
    for sd in seeds:
        y, A, AH, p, c_true, tgt = B.get(scn, sd)
        with np.errstate(all="ignore"): out.append(run(y, A, AH, p, alpha, B.NIMG if img else B.MAXIT, c_true, tgt, m[1], m[2], m[3]))
    if img: return f"- / {1e3 * np.mean([o[2] for o in out]):.0f}ms / - / {np.mean([-10 * np.log10(o[4]) + o[3][-1] for o in out]):.1f}dB"
    pairs = np.mean([o[0] or B.MAXIT for o in out]); ms = 1e3 * np.mean([o[1] if o[0] else o[2] for o in out])
    return f"{pairs:.0f} / {ms:.0f}ms / {100 * np.mean([o[0] is not None for o in out]):.0f}% / {np.mean([min(o[3][B.NSNR - 1], 100) for o in out]):.0f}dB"


if __name__ == "__main__":
    sel = [int(a) for a in sys.argv[1:]] or range(len(SCN))
    print("| scenario | alpha | " + " | ".join(m[0] for m in METHODS) + " |"); print("|---|---|" + "---|" * len(METHODS))
    for scn in [SCN[k] for k in sel]:
        img = scn.startswith("IMG"); tune = B.TUNE_IMG if img else B.TUNE; test = B.TEST_IMG if img else list(range(99000, 99040))
        L = []
        for a in B.ALPHAS:
            c = []
            for sd in tune:
                y, A, AH, p, c_true, tgt = B.get(scn, sd)
                with np.errstate(all="ignore"): h, _, _, snr, nc2 = run(y, A, AH, p, a, B.NIMG if img else B.MAXIT, c_true, tgt, "imat", "raw", "")
                c.append(-(-10 * np.log10(nc2) + snr[-1]) if img else (h or B.MAXIT))
            L.append(np.mean(c))
        alpha = B.ALPHAS[int(np.argmin(L))]
        print(f"| {scn} | {alpha} | " + " | ".join(cell(scn, m, alpha, test) for m in METHODS) + " |", flush=True)
