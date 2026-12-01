"""Copy the generated assets that report/proposal.tex uses from results/ and figures/ into ../report/{results,figures}.

    python sync_report.py            copy what is missing or different
    python sync_report.py --check    only report (exit 1 if something is missing / different / not in the manifest)

The manifest below is the single list of what the report needs; --check also parses proposal.tex and complains when the
manifest and the \\input / \\includegraphics commands of the report disagree."""
import os, re, shutil, sys
from config import RES, FIG, REPORT

TABLES = ["ablation_table", "baselines_k_table", "baselines_table", "bench_table", "complexity_table", "kcap_k_table", "noise_baselines_table", "kcap_table", "scaling_table", "speed_baselines_table", "lena_table", "noise_stop_table", "noise_table_10", "noise_table_30", "nu_sens_table", "p0_table",
          "nu_auto_table", "nu_auto_summary_table", "nu_auto_sens_table", "nu_auto_noise_table", "speed_methods_table", "speed_table", "speedup_table", "stall_guard_table", "stop_table", "theory_propb_table", "theory_thma_table"]
FIGURES = ["fig_alpha", "fig_bars", "fig_convergence", "fig_fixed_support", "fig_leakage", "fig_lena_p0", "fig_m4", "fig_noise", "fig_noise_extra",
           "fig_noise_robust", "fig_phases", "fig_schedules", "fig_spectrum_sim"]
PAIRS = [(f"{RES}/{t}.tex", f"{REPORT}/results/{t}.tex") for t in TABLES] + [(f"{FIG}/{f}.png", f"{REPORT}/figures/{f}.png") for f in FIGURES]


def same(a, b): return os.path.exists(b) and open(a, "rb").read() == open(b, "rb").read()


def manifest_vs_tex():
    tex = open(os.path.join(REPORT, "proposal.tex")).read()
    used = set(re.findall(r"input\{results/([^}]*)\.tex\}", tex)) | {f[:-4] if f.endswith(".png") else f for f in re.findall(r"includegraphics[^{]*\{([^}]*)\}", tex)}
    have = set(TABLES) | set(FIGURES)
    return sorted(used - have), sorted(have - used)


def sync(check=False, quiet=False):
    copied, missing, diff = [], [], []
    for src, dst in PAIRS:
        if not os.path.exists(src):
            # a source can be absent only if the report already has the file (e.g. a figure produced by an optional step)
            (missing if not os.path.exists(dst) else diff).append(src); continue
        if not same(src, dst):
            if check: diff.append(src)
            else: os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy2(src, dst); copied.append(os.path.basename(dst))
    not_listed, unused = manifest_vs_tex()
    if not quiet:
        print(f"sync_report: {len(copied)} copied" + (f" ({', '.join(copied)})" if copied else "") + f", {len(PAIRS) - len(copied) - len(missing) - len(diff)} unchanged")
        if missing: print("  MISSING in both places:", ", ".join(missing))
        if diff: print("  source absent or different (report keeps its file):", ", ".join(diff))
        if not_listed: print("  used by proposal.tex but not in the manifest:", ", ".join(not_listed))
        if unused: print("  in the manifest but not used by proposal.tex:", ", ".join(unused))
    return not (missing or diff or not_listed or unused)


if __name__ == "__main__":
    ok = sync(check="--check" in sys.argv[1:])
    sys.exit(0 if ok else 1)
