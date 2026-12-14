"""Optional check: the clean library reproduces the code of the earlier draft (papers/rescue/codes) bit for bit.

    python tests/compare_with_legacy.py [path/to/papers/rescue/codes]      # run from codes/

Compares the coefficient vector, the stopped flag and the number of pairs of IMAT, thresholding only, RESCUE-C,
RESCUE-1P, RESCUE, HTP, CGIHT-R, NIHT and CGIHT on all nine scenarios, four noise levels and three seeds.
"""
import os, sys, numpy as np
LEGACY = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..", "..", "papers", "rescue", "codes")
sys.path.insert(0, os.path.abspath(LEGACY)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import core as oc, rescue as orr, rescue2 as or2, baselines as ob
import rescue_lib as rl
from rescue_lib.rescue import RescueConfig, run_core

OLD_KW = {"S1": dict(K=30,p=0.3,amp="flat"), "S2": dict(K=60,p=0.3,amp="flat"), "S3": dict(K=40,p=0.3,amp="geom"),
          "S4": dict(K=40,p=0.3,amp="flat",support="lowpass"), "S5": dict(K=30,p=0.4,amp="flat",mask_kind="burst"),
          "S6": dict(K=30,p=0.4,amp="flat",cutoff=0.35), "H1": dict(K=30,p=0.15,amp="flat"), "H2": dict(K=70,p=0.3,amp="flat"), "H3": dict(K=30,p=0.7,amp="flat")}
bad, n = [], 0
def check(name, key, snr, seed, a, b):
    global n; n += 1
    ok = np.array_equal(a[0], b[0]) and bool(a[1]) == bool(b[1]) and abs(a[2] - b[2]) < 1e-9
    if not ok: bad.append((name, key, snr, seed, a[1], b[1], a[2], b[2]))
for key, kw in OLD_KW.items():
    for snr in (40, 20, 10, None):
        for seed in range(3):
            seed += 300
            mk = lambda: oc.make_problem(noise_snr_db=snr, seed=seed, **kw)
            nk = lambda: rl.SCENARIOS[key].make(seed, snr)
            po, pn = mk(), nk()
            assert np.array_equal(po.y, pn.y) and np.array_equal(po.c_true, pn.c_true) and po.sigma == pn.sigma
            K = int(np.count_nonzero(po.c_true)); sg = po.sigma
            with np.errstate(all="ignore"):
                # IMAT
                R = orr.imat(mk(), alpha=0.14, stop_rel=1e-3, maxit=300, track=False); q = nk(); r = rl.imat(q, alpha=0.14, stop_tol=1e-3)
                check("imat", key, snr, seed, (R.c, R.info["stopped"], R.info["stop_pairs"]), (r.c, r.stopped, r.pairs))
                # RESCUE-C
                q0 = mk(); q0.pairs = 0.0; c0, st = or2._core(q0, 1.0, maxit=150); q = nk(); r = rl.rescue_c(q)
                check("rescue_c", key, snr, seed, (c0, st, q0.pairs), (r.c, r.stopped, r.pairs))
                # threshold only (no CG): old first-version core
                R = orr.rescue_core(mk(), track=False, use_cg=False, nu_rule="auto"); q = nk(); r = rl.rescue_c(q, RescueConfig(use_cg=False))
                check("thr", key, snr, seed, (R.c, R.info["stopped"], R.info["stop_pairs"]), (r.c, r.stopped, r.pairs))
                # RESCUE-1P and RESCUE
                q0 = mk(); c1, i1 = or2.rescue2(q0, beta_min=1.0); q = nk(); r = rl.rescue_1p(q)
                check("rescue_1p", key, snr, seed, (c1, i1["stopped"], i1["pairs"]), (r.c, r.stopped, r.pairs))
                q0 = mk(); c2, i2 = or2.rescue2(q0); q = nk(); r = rl.rescue(q)
                check("rescue", key, snr, seed, (c2, i2["stopped"], i2["pairs"]), (r.c, r.stopped, r.pairs))
                assert abs(i2["rho"] - r.info["rho"]) < 1e-12 and i2["second_pass"] == r.info["second_pass"]
                # baselines (only noisy: they need sigma)
                if snr is not None:
                    for old, new in (("htp", rl.htp), ("cgiht_r", rl.cgiht_restarted), ("niht", rl.niht), ("cgiht", lambda p_, k_, s_: rl.cgiht(p_, k_, s_, restarted=False))):
                        R = ob.run_baseline(old, mk(), maxit=150, K=K, stop_sigma=sg); q = nk(); r = new(q, K, sg)
                        check(old, key, snr, seed, (R.c, R.info["stopped"], R.info["stop_pairs"]), (r.c, r.stopped, r.pairs))
print("compared", n, "runs; mismatches:", len(bad))
for b in bad[:10]: print(b)
