"""IMAT / O1 / O2 / two beta schedules, tuned with Optuna and tested per scenario.

    cd papers/imat-r/codes && PYTHONPATH=.:../../../vo-imat/codes python3 ../../../vo-imat/codes/beta_mech.py alpha | par m1 | par m2 | test

Methods (all: u = c + gamma g + beta (c - c_prev), hard threshold T0 exp(-alpha (i-1)), T0 = 0.9 max|u_1|)
  imat  gamma = 1, beta = 0, eta = 1                      (the article's IMAT)
  o1    gamma = eta / (p + s - 2ps), beta = 0
  o2    gamma = eta (1+beta) g1, beta = beta2(s~)         (heavy ball, safeguard only)
  m1    beta = rho^k beta2(s~),   k = (k+1) exp(-d)       (soft counter of iterations without support change)
  m3    beta = beta2(s~)^(1 + k/2), same k as m1 (rho_i = sqrt(beta2): no free parameter)
  m4    beta = beta2 (s~/p)^k              (rho_i = s/p)
  m5    beta = beta2 rho5^k                (rho_i = sqrt(|r_i| / |r_{i-2}|), observed rate; no model of the spectrum)
  m2    beta = theta beta2(s~),   theta += r (q - theta), q = d / (1+d), theta_0 = 1
beta2(s) = s (1-p) / (p (1-s)),  s~ = min(s, 0.8 p),  g1 = 1 / (p + s - 2ps),  d = |S_i xor S_{i-1}|,  eta: x0.5 if the residual grew, else x1.2 (cap 1).
ponytail: one gamma1 at s~ for beta > 0 (identity (1+beta) g1 = gamma2); o1 uses min(s, .95).
Metrics per cell: wall time to the target (s), pairs to the target, success rate, SNR after NSNR iterations (dB, capped); images: PSNR after 60.
"""
import json, os, sys, time
import numpy as np
import optuna
from harness import ALL, ALPHAS, MAXIT, problem
from scenarios import TUNE

NSNR, NIMG, CLIP = 60, 60, 0.8   # CLIP: s~ = min(s, CLIP p); CLIP=1/p (i.e. s itself, up to s<1) removes the cap
TUNE_IMG, TEST_IMG, TEST = (100, 101, 102), tuple(range(70000, 70005)), list(range(20))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "beta_mech_results")


def img_problem(p, seed):
    import exp_fade as F
    pr = F.Img(p, seed)
    return pr.y, (lambda c: pr.mask * pr._syn(c)), (lambda r: pr._ana(pr.mask * r)), pr.p, pr.c_true, None


def get(scn, seed):
    return img_problem(float(scn.split("=")[1]), seed) if scn.startswith("IMG") else problem(scn, seed)


def solve(y, A, AH, p, mode, par, alpha, nit, c_true, target):
    c = prev = np.zeros_like(AH(y)); S = c != 0
    eta, r_old, r2, T0, k, th = 1.0, np.inf, np.inf, None, 0.0, 1.0
    nc, t_acc, t_hit, hit, snr = np.linalg.norm(c_true), 0.0, None, None, []
    for i in range(1, nit + 1):
        t = time.perf_counter()
        r = y - A(c); g = AH(r)
        S2 = c != 0; d = np.count_nonzero(S2 != S); S = S2; s = S.mean()
        rn = np.linalg.norm(r)
        if mode != "imat": eta = 0.5 * eta if rn > r_old else min(1.0, 1.2 * eta)
        rho5 = min(1.0, (rn / r2) ** 0.5) if 0 < r2 < np.inf else 1.0     # observed convergence rate over 2 steps
        r2, r_old = r_old, rn
        st = min(s, CLIP * p); b2 = st * (1 - p) / (p * (1 - st))
        if mode == "m1":
            k = (k + 1) * np.exp(-d); beta = par ** k * b2
        elif mode == "m3":
            k = (k + 1) * np.exp(-d); beta = b2 ** (1 + k / 2)
        elif mode in ("m4", "m5"):
            k = (k + 1) * np.exp(-d); beta = b2 * ((st / p) if mode == "m4" else rho5) ** k
        elif mode == "m2":
            th += par * (d / (1 + d) - th); beta = th * b2
        else:
            beta = b2 if mode == "o2" else 0.0
        sg = min(s, 0.95) if mode in ("o1",) else (st if beta > 0 else min(s, 0.95))
        gamma = 1.0 if mode == "imat" else eta * (1 + beta) / (p + sg - 2 * p * sg)
        u = c + gamma * g + beta * (c - prev)
        T0 = T0 if T0 is not None else 0.9 * np.abs(u).max()
        prev, c = c, np.where(np.abs(u) > T0 * np.exp(-alpha * (i - 1)), u, 0.0)
        t_acc += time.perf_counter() - t
        e = np.linalg.norm(c - c_true); v = 20 * np.log10(nc / e) if e > 0 and np.isfinite(e) else (300.0 if e == 0 else -300.0)
        snr.append(v)
        if target is not None and hit is None and v >= target: hit, t_hit = i, t_acc
    return dict(hit=hit, t=t_hit if hit else t_acc, snr=snr, nc2=nc ** 2 / c_true.size)


def cell(scn, mode, par, alpha, seeds):
    img = scn.startswith("IMG"); R = []
    for sd in seeds:
        y, A, AH, p, c_true, tgt = get(scn, sd)
        with np.errstate(all="ignore"): R.append(solve(y, A, AH, p, mode, par, alpha, NIMG if img else MAXIT, c_true, tgt))
    if img:
        ps = [-10 * np.log10(r["nc2"]) + r["snr"][-1] for r in R]
        return dict(time=float(np.mean([r["t"] for r in R])), pairs=NIMG, success=None, metric=float(np.mean(ps)))
    ok = [r["hit"] is not None for r in R]
    return dict(time=float(np.mean([r["t"] for r in R])), pairs=float(np.mean([r["hit"] or MAXIT for r in R])),
                success=float(np.mean(ok)), metric=float(np.mean([min(r["snr"][NSNR - 1], 100.0) for r in R])))


def loss(c, img):          # > 0, lower is better: sparse = mean pairs (failure = MAXIT), image = RMSE up to a constant
    return 10 ** (-c["metric"] / 20) if img else c["pairs"]


HARD = {f"X2 K={K}": ({**ALL["X2 dense K=80 p=0.3"][0], "K": K}, 40) for K in (70, 80, 85)}
ALL.update(HARD)
# the non-X scenarios: originals with 100 seeds, plus harder variants (more nonzeros K, same mask)
ORIG = [n for n in ALL if n[0] == "S"]
MORE = {f"{k} @100": ALL[k] for k in ORIG}
for k, K in (("S1a", 45), ("S1b", 75), ("S1c", 60), ("S3a", 60), ("S3a", 75), ("S3b", 45), ("S3b", 60), ("S4", 50), ("S4", 70)):
    base = ALL[next(n for n in ORIG if n.startswith(k + " "))]
    MORE[f"{k} K={K}"] = ({**base[0], "K": K}, base[1])
for name, kw, t in (("H1 p=0.9 K=300", dict(K=300, p=0.9, amp="flat"), 40), ("H2 p=0.9 K=500", dict(K=500, p=0.9, amp="flat"), 40),
                    ("H3 p=0.7 K=350", dict(K=350, p=0.7, amp="flat"), 40),
                    ("N30 K=30 p=0.3", dict(K=30, p=0.3, amp="flat", noise_snr_db=30), 25), ("N20 K=30 p=0.3", dict(K=30, p=0.3, amp="flat", noise_snr_db=20), 15),
                    ("N10 K=30 p=0.3", dict(K=30, p=0.3, amp="flat", noise_snr_db=10), 5)):
    MORE[name] = (kw, t)      # high p (p+s > 1 in H1, H2) and measurement noise; target = noise SNR - 5 dB
ALL.update(MORE)


def seeds_of(scn, test=False):
    if scn in HARD or scn in MORE: return list(range(97000 if scn in HARD else 98000, (97100 if scn in HARD else 98100))) if test else TUNE
    img = scn.startswith("IMG")
    return (TEST_IMG if test else TUNE_IMG) if img else (TEST if test else TUNE)


def load():
    return json.load(open(f"{OUT}/state.json")) if os.path.exists(f"{OUT}/state.json") else {}


def save(st):
    os.makedirs(OUT, exist_ok=True); json.dump(st, open(f"{OUT}/state.json", "w"), indent=1)


def stage_alpha(st, scns):         # alpha(scenario) = the one plain IMAT tunes for itself
    st.setdefault("alpha", {})
    for scn in scns:
        L = [loss(cell(scn, "imat", 0, a, seeds_of(scn)), scn.startswith("IMG")) for a in ALPHAS]
        st["alpha"][scn] = ALPHAS[int(np.argmin(L))]; print(scn, "alpha", st["alpha"][scn], flush=True)


def stage_par(st, scns, mode, n_trials=60):   # ONE parameter for all scenarios, objective = mean loss relative to O2
    base = {s: loss(cell(s, "o2", 0, st["alpha"][s], seeds_of(s)), s.startswith("IMG")) for s in scns}
    lo, hi = (0.05, 0.99) if mode == "m1" else (0.02, 1.0)
    obj = lambda tr: (lambda v: float(np.mean([loss(cell(s, mode, v, st["alpha"][s], seeds_of(s)), s.startswith("IMG")) / base[s] for s in scns])))(tr.suggest_float("par", lo, hi))
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(obj, n_trials=n_trials)
    st.setdefault("par", {})[mode] = study.best_params["par"]; st.setdefault("par_loss", {})[mode] = study.best_value
    print(mode, "par", study.best_params["par"], "mean loss/O2", study.best_value, flush=True)


def stage_test(st, scns, out="results_tuned"):
    res = {}
    for scn in scns:
        res[scn] = {m: dict(cell(scn, m, st["par"].get(m, 0.0), st["alpha"][scn], seeds_of(scn, True)), alpha=st["alpha"][scn]) for m in ("imat", "o1", "o2", "m1", "m2", "m3", "m4", "m5")}
        print(scn, json.dumps(res[scn]), flush=True)
    json.dump(res, open(f"{OUT}/{out}.json", "w"), indent=1)


if __name__ == "__main__":
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    scns = [s for s in ALL if s not in HARD and s not in MORE] + ["IMG p=0.5", "IMG p=0.3"]
    st, stage = load(), sys.argv[1]
    if stage == "alpha": stage_alpha(st, scns)
    elif stage == "par": stage_par(st, scns, sys.argv[2])
    elif stage == "test": stage_test(st, scns)
    elif stage == "more":
        sel = [n for n in MORE if len(sys.argv) < 3 or sys.argv[2] in n]; stage_alpha(st, sel); stage_test(st, sel, "results_more_" + (sys.argv[2] if len(sys.argv) > 2 else "all").replace(" ", "_"))
    elif stage == "hard": stage_alpha(st, list(HARD)); stage_test(st, list(HARD), "results_hard")
    save(st)
