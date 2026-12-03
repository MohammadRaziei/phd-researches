"""All experiments of the RESCUE paper.  python exp_rescue.py   (about a minute).  Writes results/*.json.
Success = the run stopped by its own rule and its SNR is within 3 dB of least squares on the true support.  Cost = transform pairs at the stop (pruning included)."""
import json, os, numpy as np
from scenarios import SCEN, TUNE, GAP_OK
from core import make_problem, oracle_snr
from rescue import imat, rescue, rescue_core, prune
from baselines import run_baseline

OUT = "results"; os.makedirs(OUT, exist_ok=True)
TEST = list(range(20000, 20040))                       # 40 fresh seeds, never used for any choice
ALPHAS = [0.05, 0.07, 0.1, 0.14, 0.2, 0.28, 0.4, 0.57, 0.8]
TOLS = [1e-4, 1e-3, 1e-2]                            # stop tolerance of IMAT is tuned too (its published value is 1e-4)
LEVELS = [40, 20, 10]
SC6 = [s for s in SCEN if "compressible" not in s]    # the compressible scenario has no finite true support


def gap(pr, c, orc):
    f = pr.snr(c); f = f if np.isfinite(f) else -50.0
    return orc - f


def summarize(rows):
    ok = np.array([r["ok"] for r in rows]); P = np.array([r["pairs"] for r in rows], float)
    return dict(success=float(ok.mean()), med_pairs=float(np.median(P[ok])) if ok.any() else None, n=len(rows))


def run_method(name, pr, orc, K=None, alpha=None, nu=1.0, a=5.0, tol=1e-4):
    with np.errstate(all="ignore"):
        if name == "IMAT":
            R = imat(pr, alpha=alpha, maxit=300, stop_rel=tol, track=False); st, pp = R.info["stopped"], R.info["stop_pairs"]
        elif name in ("thr", "thr+CG", "RESCUE"):
            R = rescue(pr, nu=nu, a=a, do_prune=(name == "RESCUE"), use_cg=(name != "thr")); st, pp = R.info["stopped"], R.info["pairs"]
        else:   # CGIHT-R / HTP with the exact (or mis-specified) K and the true sigma in the discrepancy stop
            R = run_baseline({"CGIHT-R": "cgiht_r", "HTP": "htp"}[name], pr, maxit=150, K=K, stop_sigma=pr.sigma); st, pp = R.info["stopped"], R.info["stop_pairs"]
    return dict(ok=bool(bool(st) and gap(pr, R.c, orc) <= GAP_OK), pairs=float(pp), gap=float(gap(pr, R.c, orc)), stopped=bool(st))


def tune_alpha(kw, L):
    best = None
    for al in ALPHAS:
        for tl in TOLS:
            rows = []
            for s in TUNE:
                pr = make_problem(noise_snr_db=L, seed=s, **kw); orc = oracle_snr(pr); rows.append(run_method("IMAT", pr, orc, alpha=al, tol=tl))
            sm = summarize(rows); key = (-sm["success"], sm["med_pairs"] if sm["med_pairs"] is not None else 1e9)
            if best is None or key < best[0]: best = (key, (al, tl))
    return best[1]


def main_table():
    out = {}
    for sn in SC6:
        kw = SCEN[sn][0]; K = kw.get("K")
        for L in LEVELS:
            al, tl = tune_alpha(kw, L); cell = {}
            probs = [(make_problem(noise_snr_db=L, seed=s, **kw)) for s in TEST]; orcs = [oracle_snr(p) for p in probs]
            for m in ("IMAT", "thr", "thr+CG", "RESCUE", "CGIHT-R", "HTP"):
                rows = [run_method(m, p, o, K=K, alpha=al, tol=tl) for p, o in zip(probs, orcs)]; cell[m] = dict(summarize(rows), rows=rows)
            for f in (0.75, 1.25, 1.5):
                Kh = max(int(round(f * K)), 1)
                rows = [run_method("CGIHT-R", p, o, K=Kh) for p, o in zip(probs, orcs)]; cell[f"CGIHT-R x{f}"] = dict(summarize(rows), rows=rows)
            cell["alpha"] = al; cell["tol"] = tl; out[f"{sn}|{L}"] = cell
            print(sn[:22], L, {m: (round(cell[m]['success'], 2), cell[m]['med_pairs']) for m in ("IMAT", "thr+CG", "RESCUE", "CGIHT-R")}, flush=True)
    return out


def nu_scan():
    out = {}
    for nu in (0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0):
        rows = []
        for sn in SC6:
            kw = SCEN[sn][0]
            for L in LEVELS:
                for s in TEST[:20]:
                    pr = make_problem(noise_snr_db=L, seed=s, **kw); orc = oracle_snr(pr); rows.append(dict(run_method("RESCUE", pr, orc, nu=nu), L=L, sc=sn))
        out[str(nu)] = dict(summarize(rows), by_level={str(L): summarize([r for r in rows if r["L"] == L])["success"] for L in LEVELS}); print("nu", nu, out[str(nu)]["success"], flush=True)
    return out


PTS = [(256, 8), (512, 24), (1024, 16), (1024, 24), (1024, 48), (1024, 64), (2048, 32), (2048, 96), (4096, 8), (4096, 48), (4096, 200)]
GRID_SC = {"sparse": dict(p=0.3), "low-pass": dict(p=0.3, support="lowpass"), "filtered": dict(p=0.4, cutoff=0.35), "burst": dict(p=0.4, mask_kind="burst")}
AS = (3.0, 4.0, 5.0, 6.0, 8.0)


def grid_scan(nseed=10):
    out = {}
    for N, K in PTS:
        rec = {"none": [], **{f"a={a:g}": [] for a in AS}}
        for sc, kw in GRID_SC.items():
            for L in LEVELS:
                for i in range(nseed):
                    pr = make_problem(N=N, K=K, amp="flat", noise_snr_db=L, seed=30000 + i, **kw); orc = oracle_snr(pr)
                    with np.errstate(all="ignore"):
                        R = rescue_core(pr, track=False); st = bool(R.info["stopped"]); p0 = pr.pairs; c0 = R.c.copy()
                        rec["none"].append(dict(ok=bool(st and gap(pr, c0, orc) <= GAP_OK), pairs=float(p0), L=L, sc=sc))
                        for a in AS:
                            pr.pairs = p0
                            c2, nb, ne = prune(pr, c0, a=a) if np.count_nonzero(c0) >= 2 else (c0, 0, 0)
                            rec[f"a={a:g}"].append(dict(ok=bool(st and gap(pr, c2, orc) <= GAP_OK), pairs=float(pr.pairs), L=L, sc=sc))
        out[f"{N},{K}"] = rec; print(N, K, {k: round(np.mean([r['ok'] for r in v]), 3) for k, v in rec.items()}, flush=True)
    return out


if __name__ == "__main__":
    json.dump(main_table(), open(f"{OUT}/main.json", "w"))
    json.dump(nu_scan(), open(f"{OUT}/nu.json", "w"))
    json.dump(grid_scan(), open(f"{OUT}/grid.json", "w"))
