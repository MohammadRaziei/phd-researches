"""Run the whole experiment chain, re-running only what is stale, then copy the report assets (sync_report.py).

    python run_all.py                 run the stale / missing core steps in order, then sync the report assets
    python run_all.py --list          show every step and why it is stale (nothing is run)
    python run_all.py --all           also include the optional steps (leakage_check, lena_p0, lena_q2, noise naive variant)
    python run_all.py --only bench stop_more      run exactly these steps (their name, see --list), if stale
    python run_all.py --force [names]  delete the outputs of the selected steps first (incremental scripts then recompute from scratch) and run them
    python run_all.py --from noise    start at this step (everything after it, in order)
    python run_all.py --no-sync --no-tests --pdf  skip the sync / the unit tests; build ../report/proposal.pdf at the end

A step is stale when an output is missing or older than its script, imat_accel.py, config.py or one of its input files.
Steps are listed in dependency order; every script runs from imat_accel/ and logs to logs/<step>.log.
Steps marked [timing] measure wall-clock time: their json/tex change a little on every run by design."""
import os, subprocess, sys, time
from config import HERE, RES, FIG

CORE_CODE = ["imat_accel.py", "config.py"]


def R(*n): return [f"{RES}/{x}" for x in n]
def F(*n): return [f"{FIG}/{x}.png" for x in n]


# name, command (args of `python`), extra code files, input files, output files, group, note
STEPS = [
    ("tests",         ["tests.py"], [], [], [], "core", "unit tests (adjointness, bounds, CG vs least squares); no outputs"),
    ("bench",         ["bench.py"], ["bench.py"], [], R("bench.json"), "core", "tuned benchmark, 7 scenarios x methods (incremental: keeps methods already present)"),
    ("bench_p0",      ["bench_p0.py"], [], R("bench.json"), R("bench_p0.json"), "core", "P0 = IMAT with the published rules, nothing tuned"),
    ("baselines",     ["bench_baselines.py"], ["baselines.py"], [], R("bench_baselines.json"), "core", "NIHT, HTP, CGIHT (+restarted), AMP; true K for the hard-thresholding ones, tuned theta for AMP"),
    ("baselines_k",   ["bench_baselines_k.py"], ["baselines.py"], [], R("bench_baselines_k.json"), "core", "the same with a wrong K (0.5x ... 2x)"),
    ("baselines_table", ["make_baselines_table.py"], [], R("bench.json", "bench_baselines.json", "bench_baselines_k.json"), R("baselines_table.tex", "baselines_k_table.tex"), "core", ""),
    ("noise_baselines", ["noise_baselines.py"], ["baselines.py", "noise_study.py"], R("noise.json"), R("noise_baselines.json"), "core", "baselines under noise (discrepancy stop), incl. AMP + LS and the K cap"),
    ("noise_baselines_table", ["make_noise_baselines_table.py"], [], R("noise_baselines.json"), R("noise_baselines_table.tex"), "core", ""),
    ("kcap",          ["bench_kcap.py"], ["bench.py"], [], R("bench_kcap.json"), "core", "known K used as a cap in T2 (kcap option), exact and wrong K"),
    ("kcap_table",    ["make_kcap_table.py"], [], R("bench.json", "bench_baselines.json", "bench_kcap.json"), R("kcap_table.tex", "kcap_k_table.tex"), "core", ""),
    ("speed_baselines", ["speed_baselines.py"], ["baselines.py", "bench.py"], R("bench.json", "bench_baselines.json"), R("speed_baselines.json", "speed_baselines_table.tex", "complexity_table.tex", "scaling_table.tex"), "core", "[timing] baselines vs IMAT family: wall clock, cost per iteration, scaling in N"),
    ("experiments",   ["experiments.py"], [], R("bench.json", "bench_p0.json"), R("e1.json", "e2.json", "e5.json", "e6.json", "e7.json", "e9.json", "bench_table.tex", "speedup_table.tex")
                      + F("fig_alpha", "fig_bars", "fig_convergence", "fig_fixed_support", "fig_m4", "fig_noise", "fig_phases", "fig_schedules", "fig_spectrum_sim"), "core", "figures of Sec. 6-11 and the bench / speedup tables"),
    ("ablation_t2",   ["ablation_t2.py"], ["bench.py"], [], R("ablation_t2.json"), "core", "threshold vs CG ablation"),
    ("ablation_table", ["make_ablation_table.py"], [], R("ablation_t2.json", "bench_p0.json"), R("ablation_table.tex"), "core", ""),
    ("noise_study",   ["noise_study.py"], [], [], R("noise.json", "noise_table_30.tex", "noise_table_10.tex") + F("fig_noise_robust", "fig_noise_extra"), "core", "noisy data, corrected stop rule"),
    ("p0_report",     ["make_p0_report.py"], [], R("bench.json", "bench_p0.json", "lena_p0.json"), R("p0_table.tex", "lena_table.tex") + F("fig_lena_p0"), "core", "needs results/lena_p0.json (optional step lena_p0)"),
    ("speed_compare", ["speed_compare.py"], [], R("bench.json", "noise.json"), R("speed.json"), "core", "[timing] M0s vs T2+M2 wall clock, interleaved"),
    ("speed_table",   ["make_speed_table.py"], [], R("speed.json"), R("speed_table.tex"), "core", ""),
    ("bench_stop",    ["bench_stop.py"], [], R("bench.json"), R("bench_stop.json"), "core", "stop rule of IMAT.m with the oracle-tuned parameters"),
    ("stop_more",     ["stop_more.py"], ["bench.py", "noise_study.py"], R("bench.json", "noise.json"), R("bench_stop_tuned.json", "noise_stop.json"), "core", "parameters re-tuned for the stop rule; P0 under its own stop (incremental)"),
    ("stop_table",    ["make_stop_table.py"], [], R("bench_stop_tuned.json", "noise_stop.json"), R("stop_table.tex", "noise_stop_table.tex"), "core", ""),
    ("nu_sensitivity", ["nu_sensitivity.py"], [], [], R("nu_sens.json", "nu_sens_table.tex"), "core", "nu sweep over N, p, K and burst masks"),
    ("stall_guard",   ["stall_guard.py"], [], [], R("stall_guard.json", "stall_guard_table.tex"), "core", ""),
    ("nu_auto",       ["nu_auto.py"], [], [], R("nu_auto.json", "nu_auto_table.tex", "nu_auto_summary_table.tex", "nu_auto_sens_table.tex", "nu_auto_noise_table.tex"), "core", "automatic nu: stall escape + churn feedback vs fixed / tuned nu and the nu0 rule; tune/test protocol, hold-out, noise"),
    ("speed_methods", ["speed_methods.py"], ["bench.py"], R("bench.json"), R("speed_methods.json", "speed_methods_table.tex"), "core", "[timing] all methods incl. P0, interleaved"),
    ("theory_checks", ["theory_checks.py"], [], [], R("theory_checks.json", "theory_propb_table.tex", "theory_thma_table.tex"), "core", "numerical checks of Theorem A / Proposition B"),
    # ---- optional: not part of the default chain (see handoff: not rerun after the grid refinement)
    ("leakage_check", ["leakage_check.py"], [], R("bench.json", "ablation_t2.json"), R("leakage.json") + F("fig_leakage"), "extra", "reads tuned parameters from bench.json by key name"),
    ("lena_p0",       ["lena_p0.py"], [], [], R("lena_p0.json"), "extra", "Lena image, own grids"),
    ("lena_q2",       ["lena_q2.py"], ["lena_p0.py"], R("lena_p0.json"), R("lena_q2.json"), "extra", "Lena image, own grids"),
    ("noise_mad",     ["noise_mad.py"], ["noise_study.py"], [], R("noise_mad.json", "noise_mad_table_30.tex", "noise_mad_table_10.tex"), "extra", "RESCUE-MAD (schedule mad, T5) and the sigma-free MAD stop under noise; same protocol as noise_study"),
    ("noise_naive",   ["noise_study.py", "naive"], ["noise_study.py"], [], R("noise_naive.json") + F("fig_noise_robust_naive", "fig_noise_extra_naive"), "extra", "first-version stop rule (no dof correction, eta = 1.2)"),
]
NAMES = [s[0] for s in STEPS]


def mt(p): return os.path.getmtime(os.path.join(HERE, p))
def ex(p): return os.path.exists(os.path.join(HERE, p))


def status(step):
    name, cmd, code, inp, out, grp, note = step
    if not out: return "always"
    miss = [o for o in out if not ex(o)]
    if miss: return "missing " + os.path.basename(miss[0]) + (f" (+{len(miss) - 1})" if len(miss) > 1 else "")
    t_out = min(mt(o) for o in out)
    deps = [cmd[0]] + code + CORE_CODE + inp
    newer = list(dict.fromkeys(d for d in deps if ex(d) and mt(d) > t_out))
    return "stale (newer: " + ", ".join(newer[:3]) + ("..." if len(newer) > 3 else "") + ")" if newer else "ok"


def producer(path):
    return next((s[0] for s in STEPS if path in s[4]), None)


def main(argv):
    flags = {a for a in argv if a.startswith("--")}; names = [a for a in argv if not a.startswith("--")]
    for a in flags - {"--list", "--all", "--force", "--no-sync", "--no-tests", "--pdf", "--only", "--from"}: sys.exit(f"unknown flag {a}")
    for n in names:
        if n not in NAMES: sys.exit(f"unknown step {n!r}; steps: {', '.join(NAMES)}")
    if "--list" in flags:
        for s in STEPS:
            print(f"{s[0]:15s} {s[5]:5s} {status(s):45s} {s[6]}")
        return
    if "--from" in flags:
        sel = [x for x in NAMES[NAMES.index(names[0]):] if STEPS[NAMES.index(x)][5] == "core" or "--all" in flags]
    elif names:
        sel = names
    else:
        sel = [s[0] for s in STEPS if s[5] == "core" or "--all" in flags]
    if "--no-tests" in flags and "tests" in sel and not ("--only" in flags and names == ["tests"]): sel.remove("tests")
    todo = [s for s in STEPS if s[0] in sel and (("--force" in flags) or status(s) != "ok")]
    if not todo: print("everything is up to date")
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    for s in todo:
        for i in s[3]:                                           # inputs must exist, or be produced by a step run earlier in this call
            if not ex(i) and not (producer(i) in [t[0] for t in todo[:todo.index(s)]]):
                sys.exit(f"{s[0]}: input {i} is missing; run `python run_all.py --only {producer(i)}` first")
        if "--force" in flags:
            for o in s[4]:
                if ex(o): os.remove(os.path.join(HERE, o))
        t = time.time(); print(f"[{s[0]}] {' '.join(s[1])} ...", flush=True)
        with open(os.path.join(HERE, "logs", s[0] + ".log"), "w") as lg:
            r = subprocess.run([sys.executable, *s[1]], cwd=HERE, stdout=lg, stderr=subprocess.STDOUT)
        print(f"[{s[0]}] {'done' if r.returncode == 0 else 'FAILED (see logs/' + s[0] + '.log)'}  {time.time() - t:.0f} s", flush=True)
        if r.returncode: sys.exit(1)
    if "--no-sync" not in flags and any(s[4] for s in todo):
        import sync_report; sync_report.sync()
    if "--pdf" in flags:
        subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "proposal.tex"], cwd=os.path.join(HERE, "..", "report"), stdout=subprocess.DEVNULL)
        print("report/proposal.pdf rebuilt")


if __name__ == "__main__":
    main(sys.argv[1:])
