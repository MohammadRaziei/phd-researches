"""O1/O2 without safeguard, with the old one (x0.5 / x1.2) and with the KISS one (eta = min(1, |r_{i-1}| / |r_i|)).

    cd papers/imat-r/codes && PYTHONPATH=.:../../../vo-imat/archive python3 ../../../vo-imat/codes/test_safeguard.py
Raw s_i (no 0.8p cap). alpha per scenario = the one plain IMAT picks on the tune seeds. Cells: pairs to target / success / SNR after 60 (PSNR for images).
"""
import numpy as np
import beta_mech as B

SCN = ["S1b sparse K=60", "S3a K=75", "S4 K=70", "X1 dense K=90 p=0.4", "X2 dense K=80 p=0.3", "H2 p=0.9 K=500", "N10 K=30 p=0.3", "N30 K=30 p=0.3", "IMG p=0.5", "IMG p=0.3"]
COLS = [("imat", 0, "-"), ("o1", 0, "none"), ("o1", 0, "old"), ("o1", 0, "kiss"), ("o2", 1, "none"), ("o2", 1, "old"), ("o2", 1, "kiss")]


def run(y, A, AH, p, alpha, nit, c_true, target, mode, sg):
    c = prev = np.zeros_like(AH(y)); eta, r_old, T0, hit, nc = 1.0, np.inf, None, None, np.linalg.norm(c_true); snr = []
    for i in range(1, nit + 1):
        r = y - A(c); rn = np.linalg.norm(r); s = np.count_nonzero(c) / c.size
        beta = s * (1 - p) / (p * (1 - s)) if mode == "o2" else 0.0
        if sg == "old": eta = 0.5 * eta if rn > r_old else min(1.0, 1.2 * eta)
        elif sg == "kiss": eta = min(1.0, r_old / rn) if rn > 0 else 1.0
        r_old = rn
        gamma = 1.0 if mode == "imat" else eta * (1 + beta) / (p + s - 2 * p * s)
        u = c + gamma * AH(r) + beta * (c - prev)
        T0 = T0 or 0.9 * np.abs(u).max()
        prev, c = c, np.where(np.abs(u) > T0 * np.exp(-alpha * (i - 1)), u, 0.0)
        e = np.linalg.norm(c - c_true); v = 20 * np.log10(nc / e) if e > 0 and np.isfinite(e) else (300.0 if e == 0 else -300.0)
        snr.append(v)
        if target is not None and hit is None and v >= target: hit = i
    return hit, snr, nc ** 2 / c_true.size


def cell(scn, col, alpha, seeds):
    img, out = scn.startswith("IMG"), []
    for sd in seeds:
        y, A, AH, p, c_true, tgt = B.get(scn, sd)
        with np.errstate(all="ignore"): out.append(run(y, A, AH, p, alpha, B.NIMG if img else B.MAXIT, c_true, tgt, col[0], col[2]))
    if img: return f"{np.mean([-10 * np.log10(o[2]) + o[1][-1] for o in out]):.1f} dB"
    return f"{np.mean([o[0] or B.MAXIT for o in out]):.1f} / {100 * np.mean([o[0] is not None for o in out]):.0f}% / {np.mean([min(o[1][B.NSNR - 1], 100) for o in out]):.0f}"


if __name__ == "__main__":
    print("| scenario | alpha | " + " | ".join(f"{m}-{g}" for m, _, g in COLS) + " |"); print("|---|---|" + "---|" * len(COLS))
    for scn in SCN:
        img = scn.startswith("IMG"); tune = B.TUNE_IMG if img else B.TUNE; test = B.TEST_IMG if img else list(range(99000, 99040))
        L = []
        for a in B.ALPHAS:
            c = []
            for sd in tune:
                y, A, AH, p, c_true, tgt = B.get(scn, sd)
                with np.errstate(all="ignore"): h, snr, nc2 = run(y, A, AH, p, a, B.NIMG if img else B.MAXIT, c_true, tgt, "imat", "-")
                c.append(-(-10 * np.log10(nc2) + snr[-1]) if img else (h or B.MAXIT))
            L.append(np.mean(c))
        alpha = B.ALPHAS[int(np.argmin(L))]
        print(f"| {scn} | {alpha} | " + " | ".join(cell(scn, col, alpha, test) for col in COLS) + " |", flush=True)
