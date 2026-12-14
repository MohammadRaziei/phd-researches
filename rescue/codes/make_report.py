"""Turn ``results/*.json`` into the figures, tables and number macros of the article.

    python make_report.py          # writes ../article/figures/*.pdf, ../article/tables/*.tex (incl. numbers.tex)

Every number quoted in the text of the article is a macro defined in ``tables/numbers.tex`` and computed here, so the
text cannot drift from the results.  Nothing is simulated in this script.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import rescue_lib as rl
from rescue_lib.rescue import RescueConfig, beta_star

HERE = Path(__file__).parent
RESULTS = HERE / "results"
FIG = HERE.parent / "article" / "figures"
TAB = HERE.parent / "article" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

LEVELS = [40, 35, 30, 25, 20, 15, 10, 5]
MAIN, HARD = list(rl.MAIN), list(rl.HARD)
# methods shown in figures and tables, in column order; "free" = needs neither K nor sigma
SHOWN = ["IMAT", "NIHT", "HTP", "CGIHT-R", "RESCUE-1P", "RESCUE"]
STYLE = {  # colour, marker, line style (dashed = given K and sigma)
    "IMAT": ("#0072B2", "s", "-"), "NIHT": ("#7f7f7f", "v", "--"), "HTP": ("#CC79A7", "o", "--"),
    "CGIHT-R": ("#E69F00", "^", "--"), "RESCUE-C": ("#8c6d31", "x", "-"), "RESCUE-1P": ("#009E73", "D", "-"),
    "RESCUE": ("#D55E00", "o", "-"),
}
LABEL = {"IMAT": "IMAT (tuned)", "RESCUE-1P": "RESCUE-1P", "RESCUE": "RESCUE", "RESCUE-C": "RESCUE-C"}

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
                     "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": 0.6,
                     "lines.linewidth": 1.2, "lines.markersize": 3.8, "axes.grid": True, "grid.alpha": 0.25,
                     "grid.linewidth": 0.4, "pdf.fonttype": 42, "savefig.bbox": "tight"})


# ---------------------------------------------------------------------------------------------------------
# loading and summaries
# ---------------------------------------------------------------------------------------------------------
def load(name):
    with open(RESULTS / name) as f:
        return json.load(f)


Q = {key: load(f"quality_{key}.json")["levels"] for key in MAIN + HARD}


def records(keys, method, levels=None):
    """All run records of ``method`` over the scenarios ``keys`` (and input SNR levels, default all)."""
    levels = [str(lv) for lv in (LEVELS if levels is None else levels)]
    return [r for k in keys for lv in levels for r in Q[k][lv]["methods"][method]]


def success(rows):
    return 100.0 * np.mean([r["ok"] for r in rows])


def med_pairs(rows):
    v = [r["pairs"] for r in rows if r["ok"]]
    return float(np.median(v)) if v else float("nan")


def med_ms(rows):
    v = [r["ms"] for r in rows if r["ok"]]
    return float(np.median(v)) if v else float("nan")


def paired(rows_a, rows_b):
    """(runs where a succeeds and b does not, runs where b succeeds and a does not)."""
    return (sum(a["ok"] and not b["ok"] for a, b in zip(rows_a, rows_b)),
            sum(b["ok"] and not a["ok"] for a, b in zip(rows_a, rows_b)))


def fmt(x, digits=1):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{x:.{digits}f}" if digits else f"{x:.0f}"


def num(x):
    """Pairs and times: no trailing .0."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{x:.0f}" if abs(x - round(x)) < 1e-9 else (f"{x:.1f}" if x >= 10 else f"{x:.2f}".rstrip("0").rstrip("."))


def bold_best(cells, values, best=max):
    ok = [v for v in values if v is not None and not np.isnan(v)]
    top = best(ok) if ok else None
    return [f"\\textbf{{{c}}}" if top is not None and v == top else c for c, v in zip(cells, values)]


def write_tex(name, text):
    (TAB / name).write_text(text)


# ---------------------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------------------
def legend_handles(names):
    from matplotlib.lines import Line2D
    return [Line2D([0], [0], color=STYLE[n][0], marker=STYLE[n][1], linestyle=STYLE[n][2],
                   markerfacecolor="white" if STYLE[n][2] == "--" else STYLE[n][0], label=LABEL.get(n, n))
            for n in names]


def plot_lines(ax, x, series, names):
    for n in names:
        color, marker, ls = STYLE[n]
        ax.plot(x, series[n], color=color, marker=marker, linestyle=ls,
                markerfacecolor="white" if ls == "--" else color, linewidth=1.8 if n == "RESCUE" else 1.1,
                zorder=5 if n == "RESCUE" else 3)


def fig_quality():
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 6.3), sharex=True, sharey=True)
    for ax, key in zip(axes.ravel(), MAIN + HARD):
        s = rl.SCENARIOS[key]
        series = {n: [success(Q[key][str(lv)]["methods"][n]) for lv in LEVELS] for n in SHOWN}
        plot_lines(ax, LEVELS, series, SHOWN)
        ax.set_title(f"{key}: {s.title}", fontsize=7.5)
        ax.set_ylim(-3, 103)
        ax.set_xticks([5, 10, 20, 30, 40])
    for ax in axes[-1]:
        ax.set_xlabel("input SNR (dB)")
    for ax in axes[:, 0]:
        ax.set_ylabel("success rate (%)")
    fig.legend(handles=legend_handles(SHOWN), loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "fig_quality.pdf")
    plt.close(fig)


def fig_cost():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for ax, (fn, ylabel) in zip(axes, ((med_pairs, "transform pairs"), (med_ms, "wall-clock time (ms)"))):
        series = {}
        for n in SHOWN:
            vals = []
            for lv in LEVELS:
                rows = records(MAIN, n, [lv])
                vals.append(fn(rows) if sum(r["ok"] for r in rows) >= 10 else np.nan)
            series[n] = vals
        plot_lines(ax, LEVELS, series, SHOWN)
        ax.set_yscale("log")
        ax.set_xlabel("input SNR (dB)")
        ax.set_ylabel(ylabel)
        ax.set_xticks([5, 10, 20, 30, 40])
    axes[0].set_title("(a) median cost of the successful runs, S1--S6", fontsize=7.5)
    axes[1].set_title("(b) median time of the successful runs, S1--S6", fontsize=7.5)
    fig.legend(handles=legend_handles(SHOWN), loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "fig_cost.pdf")
    plt.close(fig)


def fig_convergence():
    d = load("traces.json")
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    look = {  # colour, line style, width
        "IMAT (alpha=0.05)": ("#9ecae1", "-", 1.1), "IMAT (alpha=0.14)": ("#4292c6", "-", 1.1),
        "IMAT (alpha=0.4)": ("#08519c", "-", 1.1), "RESCUE-C": ("#D55E00", "-", 1.8),
        "NIHT": (STYLE["NIHT"][0], "--", 1.0), "HTP": (STYLE["HTP"][0], "--", 1.0),
        "CGIHT-R": (STYLE["CGIHT-R"][0], "--", 1.0)}
    for name, h in d["traces"].items():
        pairs, snr = zip(*h)
        color, ls, lw = look[name]
        ax.plot(pairs, np.clip(snr, -20, 150), color=color, linestyle=ls, linewidth=lw,
                label=name.replace("alpha", r"$\alpha$"))
    for name, (pairs, snr) in d["finals"].items():
        ax.plot([pairs], [min(snr, 150)], marker="*" if name == "RESCUE" else "D", color=STYLE[name][0],
                markersize=9 if name == "RESCUE" else 6, linestyle="none", label=f"{name} (final output)", zorder=6,
                markeredgecolor="k", markeredgewidth=0.5)
    ax.axhline(40, color="k", linewidth=0.5, linestyle=":")
    ax.set_xlim(0, 60)
    ax.set_ylim(-5, 130)
    ax.set_xlabel("transform pairs")
    ax.set_ylabel("SNR (dB)")
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.savefig(FIG / "fig_convergence.pdf")
    plt.close(fig)


def fig_rho():
    rho = np.array(load("rho.json")["rho"])
    cfg = RescueConfig()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
    ax = axes[0]
    counts, edges = np.histogram(rho, bins=np.linspace(0, 1, 26))
    ax.bar(edges[:-1], counts, width=np.diff(edges), align="edge", color="#56B4E9", edgecolor="white", linewidth=0.4)
    ax.axvspan(cfg.rho_lo, cfg.rho_hi, color="#D55E00", alpha=0.18, linewidth=0)
    ax.set_yscale("log")
    ax.set_xlabel(r"unexplained fraction $\rho$ after pass 1")
    ax.set_ylabel("number of problems")
    ax.set_title(f"(a) {len(rho)} problems; none in the shaded band" if not ((rho >= cfg.rho_lo) & (rho <= cfg.rho_hi)).any()
                 else "(a) distribution of $\\rho$", fontsize=7.5)
    ax = axes[1]
    grid = np.linspace(0, 1, 400)
    ax.plot(grid, [beta_star(r, cfg) for r in grid], color="#D55E00", linewidth=1.6)
    ax.axvspan(cfg.rho_lo, cfg.rho_hi, color="#D55E00", alpha=0.18, linewidth=0)
    ax.axhline(cfg.beta_min, color="k", linewidth=0.5, linestyle=":")
    ax.set_xlabel(r"$\rho$")
    ax.set_ylabel(r"$\beta^\ast(\rho)$")
    ax.set_ylim(0.4, 1.05)
    ax.set_title(r"(b) threshold factor of the second pass", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_rho.pdf")
    plt.close(fig)


def fig_scaling():
    d = load("scaling.json")["rows"]
    names = ["IMAT", "HTP", "RESCUE-C", "RESCUE"]
    sizes = [r["N"] for r in d]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, field, ylabel in ((axes[0], "pairs", "transform pairs (median)"), (axes[1], "ms", "wall-clock time (ms, median)")):
        series = {n: [float(np.median([x[field] for x in r["methods"][n]])) for r in d] for n in names}
        plot_lines(ax, sizes, series, names)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("signal length $N$ ($K/N$ and $p$ fixed)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(sizes)
        ax.set_xticklabels([str(s) for s in sizes])
    n0, t0 = sizes[0], float(np.median([x["ms"] for x in d[0]["methods"]["RESCUE"]]))
    ref = [t0 * (s * np.log2(s)) / (n0 * np.log2(n0)) for s in sizes]
    axes[1].plot(sizes, ref, color="k", linewidth=0.6, linestyle=":")
    axes[1].text(sizes[1], ref[1] * 1.9, r"$\propto N\log N$", fontsize=7)
    fig.legend(handles=legend_handles(names), loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "fig_scaling.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------------------------------------
COLS = SHOWN
HEADER = ("IMAT$^{\\ast}$ & NIHT$^{\\dagger}$ & HTP$^{\\dagger}$ & CGIHT-R$^{\\dagger}$ & RESCUE-1P & RESCUE")


def table_scenarios():
    rows = []
    for key, s in rl.SCENARIOS.items():
        amplitude = {"flat": "flat", "geometric": "geometric"}[s.amplitude]
        support = "first $K$" if s.support == "lowpass" else ("random in pass band" if s.cutoff else "random")
        mask = "burst (8)" if s.mask_kind == "burst" else "Bernoulli"
        flt = f"low-pass, $0.35N$" if s.cutoff else "--"
        sep = "\\midrule\n" if key == "H1" else ""
        rows.append(f"{sep}{key} & {s.title} & {s.K} & {s.p:g} & {amplitude} & {support} & {mask} & {flt} \\\\")
    write_tex("tab_scenarios.tex", "\\begin{tabular}{llccllll}\n\\toprule\n & scenario & $K$ & $p$ & magnitudes & support & mask & filter $\\bm D$ \\\\\n\\midrule\n"
              + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def table_success():
    lines = []
    for group, label in ((MAIN, "S1--S6 pooled"), (HARD, "H1--H3 pooled")):
        for key in group:
            vals = [success(records([key], n)) for n in COLS]
            lines.append(f"{key} & {rl.SCENARIOS[key].title} & " + " & ".join(bold_best([fmt(v) for v in vals], vals)) + " \\\\")
        vals = [success(records(group, n)) for n in COLS]
        lines.append("\\midrule\n" + f" & \\emph{{{label}}} & " + " & ".join(bold_best([f"\\emph{{{fmt(v)}}}" for v in vals], vals)) + " \\\\")
        if group is MAIN:
            lines[-1] += "\n\\midrule"
    write_tex("tab_success.tex", "\\begin{tabular}{llcccccc}\n\\toprule\n & scenario & " + HEADER + " \\\\\n\\midrule\n"
              + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def table_levels():
    block = []
    for level in (40, 30, 20, 15, 10, 5):
        succ = [success(records(MAIN, n, [level])) for n in COLS]
        block.append(f"{level} & " + " & ".join(bold_best([fmt(v) for v in succ], succ)) + " \\\\")
    cost = []
    for level in (40, 30, 20, 15, 10, 5):
        rows = {n: records(MAIN, n, [level]) for n in COLS}
        vals = [med_pairs(rows[n]) if sum(r["ok"] for r in rows[n]) >= 10 else float("nan") for n in COLS]
        cost.append(f"{level} & " + " & ".join(num(v) for v in vals) + " \\\\")
    write_tex("tab_levels.tex", "\\begin{tabular}{lcccccc}\n\\toprule\n SNR (dB) & " + HEADER + " \\\\\n\\midrule\n"
              "\\multicolumn{7}{l}{\\emph{success rate (\\%), S1--S6 pooled}} \\\\\n" + "\n".join(block) + "\n\\midrule\n"
              "\\multicolumn{7}{l}{\\emph{median transform pairs of the successful runs (-- : fewer than 10 successes)}} \\\\\n"
              + "\n".join(cost) + "\n\\bottomrule\n\\end{tabular}\n")


def table_cost():
    lines = []
    for key in MAIN:
        rows = {n: records([key], n, [20]) for n in COLS}
        pairs = [med_pairs(rows[n]) for n in COLS]
        ms = [med_ms(rows[n]) for n in COLS]
        lines.append(f"{key} & " + " & ".join(num(v) for v in pairs) + " & " + " & ".join(num(v) for v in ms) + " \\\\")
    head = " & ".join(["IMAT", "NIHT", "HTP", "CGIHT-R", "1P", "RESCUE"])
    write_tex("tab_cost.tex", "\\begin{tabular}{l" + "c" * 6 + "|" + "c" * 6 + "}\n\\toprule\n & \\multicolumn{6}{c|}{transform pairs} & \\multicolumn{6}{c}{time (ms)} \\\\\n"
              f" & {head} & {head} \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def table_ablation():
    variants = [("thr", "threshold + stop"), ("RESCUE-C", "+ CG on the support (RESCUE-C)"),
                ("RESCUE-1P", "+ stepwise refinement (RESCUE-1P)"), ("RESCUE (no ramp)", "+ second pass, no ramp"),
                ("RESCUE", "+ second pass with ramp (RESCUE)")]
    lines = []
    for name, label in variants:
        m, h = records(MAIN, name), records(HARD, name)
        lines.append(f"{label} & {fmt(success(m))} & {num(med_pairs(m))} & {fmt(success(h))} & {num(med_pairs(h))} \\\\")
    best_main = [success(records(MAIN, n)) for n, _ in variants]
    best_hard = [success(records(HARD, n)) for n, _ in variants]
    for i in range(len(lines)):
        parts = lines[i].split(" & ")
        if best_main[i] == max(best_main): parts[1] = f"\\textbf{{{parts[1]}}}"
        if best_hard[i] == max(best_hard): parts[3] = f"\\textbf{{{parts[3]}}}"
        lines[i] = " & ".join(parts)
    write_tex("tab_ablation.tex", "\\begin{tabular}{lcccc}\n\\toprule\n & \\multicolumn{2}{c}{S1--S6} & \\multicolumn{2}{c}{H1--H3} \\\\\n"
              "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n & success (\\%) & pairs & success (\\%) & pairs \\\\\n\\midrule\n"
              + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def table_noisefree():
    d = load("noisefree.json")
    names = ["IMAT", "RESCUE-C", "RESCUE-1P", "RESCUE"]
    lines = []
    for key in MAIN + HARD:
        cell = d[key]["methods"]
        vals = [100 * np.mean([r["ok"] for r in cell[n]]) for n in names]
        pairs = [float(np.median([r["pairs"] for r in cell[n] if r["ok"]])) if any(r["ok"] for r in cell[n]) else float("nan") for n in names]
        sep = "\\midrule\n" if key == "H1" else ""
        lines.append(f"{sep}{key} & " + " & ".join(bold_best([fmt(v, 0) for v in vals], vals)) + " & " + " & ".join(num(v) for v in pairs) + " \\\\")
    write_tex("tab_noisefree.tex", "\\begin{tabular}{lcccc|cccc}\n\\toprule\n & \\multicolumn{4}{c|}{exact support (\\%)} & \\multicolumn{4}{c}{median pairs of the successes} \\\\\n"
              " & IMAT$^{\\ast}$ & RESCUE-C & 1P & RESCUE & IMAT$^{\\ast}$ & RESCUE-C & 1P & RESCUE \\\\\n\\midrule\n" + "\n".join(lines)
              + "\n\\bottomrule\n\\end{tabular}\n")


def table_speed():
    d = load("speed.json")
    names = ["IMAT", "RESCUE-C", "NIHT", "HTP", "CGIHT-R"]
    lines = []
    for key in MAIN:
        cells, meds = [], []
        for n in names:
            v = d[key]["pairs"][n]
            reached = [x for x in v if x is not None]
            med = float(np.median(reached)) if reached else float("nan")
            meds.append(med if len(reached) >= 0.9 * len(v) else float("nan"))
            cells.append(f"{num(med)} ({100 * len(reached) / len(v):.0f}\\%)")
        lines.append(f"{key} & " + " & ".join(bold_best(cells, meds, best=min)) + " \\\\")
    write_tex("tab_speed.tex", "\\begin{tabular}{lccccc}\n\\toprule\n & IMAT$^{\\ast}$ & RESCUE-C & NIHT$^{\\dagger}$ & HTP$^{\\dagger}$ & CGIHT-R$^{\\dagger}$ \\\\\n\\midrule\n"
              + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def table_scaling():
    d = load("scaling.json")["rows"]
    names = ["IMAT", "HTP", "RESCUE-C", "RESCUE"]
    lines = []
    for r in d:
        cell = r["methods"]
        pairs = [float(np.median([x["pairs"] for x in cell[n]])) for n in names]
        ms = [float(np.median([x["ms"] for x in cell[n]])) for n in names]
        snr = [float(np.median([x["snr"] if x["snr"] is not None else 300 for x in cell[n]])) for n in names]
        lines.append(f"{r['N']} & {r['K']} & " + " & ".join(num(v) for v in pairs) + " & " + " & ".join(num(v) for v in ms)
                     + " & " + " & ".join(f"{v:.0f}" for v in snr) + " \\\\")
    write_tex("tab_scaling.tex", "\\begin{tabular}{rr|cccc|cccc|cccc}\n\\toprule\n & & \\multicolumn{4}{c|}{transform pairs} & \\multicolumn{4}{c|}{time (ms)} & \\multicolumn{4}{c}{output SNR (dB)} \\\\\n"
              " $N$ & $K$ & IMAT$^{\\ast}$ & HTP$^{\\dagger}$ & C & RESCUE & IMAT$^{\\ast}$ & HTP$^{\\dagger}$ & C & RESCUE & IMAT$^{\\ast}$ & HTP$^{\\dagger}$ & C & RESCUE \\\\\n\\midrule\n"
              + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


# ---------------------------------------------------------------------------------------------------------
# numbers quoted in the text
# ---------------------------------------------------------------------------------------------------------
def numbers():
    n = {}
    for tag, keys in (("Main", MAIN), ("Hard", HARD)):
        for name, short in (("RESCUE", "Rescue"), ("RESCUE-1P", "One"), ("RESCUE-C", "Core"), ("IMAT", "Imat"), ("HTP", "Htp"),
                            ("CGIHT-R", "Cgiht"), ("NIHT", "Niht"), ("thr", "Thr"), ("RESCUE (no ramp)", "NoRamp")):
            rows = records(keys, name)
            n[f"nm{tag}{short}"] = fmt(success(rows))
            n[f"nm{tag}{short}Pairs"] = num(med_pairs(rows))
    n["nmMainRuns"] = str(len(records(MAIN, "RESCUE")))
    n["nmHardRuns"] = str(len(records(HARD, "RESCUE")))
    for tag, level in (("Hi", 40), ("Mid", 20), ("Lo", 10)):
        for name, short in (("RESCUE", "Rescue"), ("IMAT", "Imat"), ("HTP", "Htp"), ("CGIHT-R", "Cgiht"), ("NIHT", "Niht")):
            n[f"nmLevel{tag}{short}"] = fmt(success(records(MAIN, name, [level])))
    better, worse = paired(records(MAIN, "RESCUE"), records(MAIN, "IMAT"))
    n["nmPairedImatBetter"], n["nmPairedImatWorse"] = str(better), str(worse)
    better, worse = paired(records(MAIN, "RESCUE"), records(MAIN, "HTP"))
    n["nmPairedHtpBetter"], n["nmPairedHtpWorse"] = str(better), str(worse)
    better, worse = paired(records(HARD, "RESCUE"), records(HARD, "RESCUE-1P"))
    n["nmPairedSecondBetter"], n["nmPairedSecondWorse"] = str(better), str(worse)
    better, worse = paired(records(HARD, "RESCUE"), records(HARD, "RESCUE (no ramp)"))
    n["nmPairedRampBetter"], n["nmPairedRampWorse"] = str(better), str(worse)
    better, worse = paired(records(MAIN, "RESCUE-1P"), records(MAIN, "RESCUE-C"))
    n["nmPairedRefineBetter"], n["nmPairedRefineWorse"] = str(better), str(worse)
    # second pass: how often, and what the ramp does when it runs
    allr = [(r, q) for k in MAIN + HARD for lv in map(str, LEVELS) for r, q in zip(Q[k][lv]["methods"]["RESCUE"], Q[k][lv]["methods"]["RESCUE (no ramp)"])]
    second = [(r, q) for r, q in allr if r["second"]]
    n["nmSecondRuns"], n["nmAllRuns"] = str(len(second)), str(len(allr))
    n["nmSecondShare"] = fmt(100 * len(second) / len(allr))
    n["nmSecondRampOk"] = fmt(100 * np.mean([r["ok"] for r, q in second]))
    n["nmSecondNoRampOk"] = fmt(100 * np.mean([q["ok"] for r, q in second]))
    sec_main = [(r, q) for k in MAIN for lv in map(str, LEVELS) for r, q in zip(Q[k][lv]["methods"]["RESCUE"], Q[k][lv]["methods"]["RESCUE (no ramp)"]) if r["second"]]
    n["nmSecondMainRuns"] = str(len(sec_main))
    n["nmSecondMainShare"] = fmt(100 * len(sec_main) / len(records(MAIN, "RESCUE")))
    n["nmSecondHardShare"] = fmt(100 * (len(second) - len(sec_main)) / len(records(HARD, "RESCUE")))
    # rho
    rho = np.array(load("rho.json")["rho"])
    n["nmRhoN"], n["nmRhoLow"] = str(len(rho)), str(int((rho < 0.3).sum()))
    n["nmRhoMid"], n["nmRhoHigh"] = str(int(((rho >= 0.3) & (rho <= 0.6)).sum())), str(int((rho > 0.6).sum()))
    # wall clock and scaling
    rows = load("scaling.json")["rows"]
    last = rows[-1]
    n["nmScaleN"] = str(last["N"])
    for name, short in (("RESCUE", "Rescue"), ("IMAT", "Imat"), ("HTP", "Htp"), ("RESCUE-C", "Core")):
        n[f"nmScale{short}Ms"] = num(float(np.median([x["ms"] for x in last["methods"][name]])))
        n[f"nmScale{short}Pairs"] = num(float(np.median([x["pairs"] for x in last["methods"][name]])))
    n["nmScaleImatSnr"] = f"{float(np.median([x['snr'] for x in last['methods']['IMAT']])):.0f}"
    n["nmScaleRescueSnr"] = f"{float(np.median([x['snr'] for x in last['methods']['RESCUE']])):.0f}"
    n["nmTimeRescue"] = num(float(np.median([r["ms"] for r in records(MAIN, "RESCUE") if r["ok"]])))
    n["nmTimeImat"] = num(float(np.median([r["ms"] for r in records(MAIN, "IMAT") if r["ok"]])))
    n["nmTimeHtp"] = num(float(np.median([r["ms"] for r in records(MAIN, "HTP") if r["ok"]])))
    # noise-free
    nf = load("noisefree.json")
    for name, short in (("RESCUE", "Rescue"), ("IMAT", "Imat"), ("RESCUE-C", "Core")):
        n[f"nmFree{short}"] = fmt(100 * np.mean([r["ok"] for k in MAIN for r in nf[k]["methods"][name]]))
    n["nmFreeRuns"] = str(sum(len(nf[k]["methods"]["RESCUE"]) for k in MAIN))
    # per scenario, for the discussion of single scenarios
    word = {"S1": "SOne", "S2": "STwo", "S3": "SThree", "S4": "SFour", "S5": "SFive", "S6": "SSix", "H1": "HOne", "H2": "HTwo", "H3": "HThree"}
    for key in MAIN + HARD:
        for name, short in (("RESCUE", "Rescue"), ("RESCUE-1P", "One"), ("IMAT", "Imat"), ("HTP", "Htp")):
            n[f"nmScn{word[key]}{short}"] = fmt(success(records([key], name)))
    # the early stop of NIHT / CGIHT-R on H3 at 20 dB
    rows = Q["H3"]["20"]["methods"]["NIHT"]
    stopped = [r for r in rows if r["stopped"]]
    n["nmHthreeNihtOk"] = str(sum(r["ok"] for r in rows))
    n["nmHthreeNihtPairs"] = num(float(np.median([r["pairs"] for r in stopped])))
    n["nmHthreeNihtGap"] = fmt(float(np.median([r["gap"] for r in stopped])))
    # reached-40-dB fractions of RESCUE-C in the speed experiment
    speed = load("speed.json")
    for key, tag in (("S2", "Two"), ("S3", "Three")):
        v = speed[key]["pairs"]["RESCUE-C"]
        n[f"nmSpeed{tag}Core"] = fmt(100 * np.mean([x is not None for x in v]), 0)
    # seeds
    n["nmSeeds"] = "40"
    lines = ["% written by codes/make_report.py -- do not edit"] + [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(n.items())]
    write_tex("numbers.tex", "\n".join(lines) + "\n")
    return n


def main():
    table_scenarios()
    table_success()
    table_levels()
    table_cost()
    table_ablation()
    table_noisefree()
    table_speed()
    table_scaling()
    n = numbers()
    fig_quality()
    fig_cost()
    fig_convergence()
    fig_rho()
    fig_scaling()
    print(f"wrote {len(n)} number macros, 9 tables, 5 figures")


if __name__ == "__main__":
    main()
