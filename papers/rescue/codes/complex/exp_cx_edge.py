"""Does the density rule carry over to the complex models of Sec. VI-H?  (not part of the paper)  cx.py is a separate port of RESCUE and does not use codes/rescue.py.
Complex analogue of the rule: nu_eff = nu_c * sqrt(0.7/(1-p)) with the complex constants nu_c = 1/sqrt(2), a = 2.5 (at p = 0.3 this is 0.704, i.e. unchanged).
Configurations on the same problems: paper = (nu_c, prune tol 1e-9) | tol = (nu_c, prune tol 1e-3) | rule = (nu_eff, prune tol 1e-3).
Models: 'pdft' (random rows of the unitary DFT) and 'phase' (random unit-modulus pilots x DFT); N=1024, K=30; p in {0.15, 0.3, 0.6, 0.8}; input SNR 20 and 10 dB; 30 fresh seeds (108000+).
Success as in run_main.py: SNR >= oracle - 3 dB and stopped.   Usage: python3 exp_cx_edge.py -> results/cx_edge.json  (run from codes/complex)"""
import json, os, numpy as np
import cx
from run_main import make

NU_C, A_C = 2 ** -0.5, 2.5


def run(kind, p, snr, seed, cfg):
    pr = make(kind, 30, 0, snr, seed, p=p); orc = cx.oracle_snr(pr)
    nu = NU_C * np.sqrt(0.7 / (1 - pr.p)) if cfg == "rule" else NU_C
    with np.errstate(all="ignore"):
        c, info = cx.rescue_core(pr, nu=nu); st = bool(info.get("stopped", True)); p0 = pr.pairs
        if np.count_nonzero(c) >= 2: c = cx.prune(pr, c, a=A_C, tol=(1e-9 if cfg == "paper" else 1e-3))
    s = pr.snr(c); return dict(ok=bool(np.isfinite(s) and s >= orc - 3 and st), pairs=float(pr.pairs), core_pairs=float(p0))


if __name__ == "__main__":
    import sys, time
    kind, p, nseed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]); snrs = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [20, 10]
    fn = f"results/cx_edge_{kind}_{p}.json"; os.makedirs("results", exist_ok=True); res = json.load(open(fn)) if (len(sys.argv) > 4 and os.path.exists(fn)) else {}
    for snr in snrs:
        t = time.time(); res[f"{kind} p={p} snr={snr}"] = {cfg: [run(kind, p, snr, 108000 + i, cfg) for i in range(nseed)] for cfg in ("paper", "tol", "rule")}
        print(kind, p, snr, round(time.time() - t, 1), "s", flush=True); json.dump(res, open(fn, "w"))
