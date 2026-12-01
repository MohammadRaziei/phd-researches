# imat_accel: code layout

```
imat_accel.py     methods: Problem, make_problem, run (M0..M4, T1..T3, T5 = RESCUE-MAD, MAD stop), run_m5, run_p0   (library, no I/O)
config.py         paths and the protocol constants shared by every experiment (seeds, grids, scenarios)
tests.py          unit tests (adjointness, Chebyshev bound, CG vs least squares, baselines recover noise-free)
baselines.py      NIHT, HTP, CGIHT (+restarted), AMP from the cited papers, same Problem / pair counting (library, no I/O)
run_all.py        runs the experiment chain in dependency order, re-running only what is stale
sync_report.py    copies the assets proposal.tex uses from results/, figures/ to ../report/ (single manifest)
check_numbers.py  recomputes the headline numbers written by hand into the tex and looks for them there
check_unchanged.py  compares results/ figures/ with a reference copy (use before/after a refactor)
```
Experiment scripts (one job each; each writes only to `results/` and `figures/`):

| group | scripts |
|---|---|
| benchmark | `bench.py`, `bench_p0.py`, `ablation_t2.py`, `bench_stop.py`, `stop_more.py` |
| literature baselines | `baselines.py` (NIHT, HTP, CGIHT, CGIHT restarted, AMP; library), `bench_baselines.py`, `bench_baselines_k.py` (wrong K), `make_baselines_table.py`, `speed_baselines.py` (wall clock, cost per iteration, scaling in N), `bench_kcap.py` + `make_kcap_table.py` (known K used as a cap in T2: `run(..., kcap=K)`), `noise_baselines.py` + `make_noise_baselines_table.py` (baselines under noise, discrepancy stop) |
| noise / speed | `noise_study.py`, `speed_compare.py`, `speed_methods.py` |
| T2 safety factor | `nu_sensitivity.py`, `stall_guard.py`, `theory_checks.py`, `nu_auto.py` (automatic nu: options `esc`, `nu_up`, `nu0clip` of `run`, all off by default; tune/test protocol, 52 hold-out cases, noise) |
| figures + bench tables | `experiments.py` |
| tables from json | `make_ablation_table.py`, `make_p0_report.py`, `make_speed_table.py`, `make_stop_table.py` |
| optional (not in the default chain) | `leakage_check.py`, `lena_p0.py`, `lena_q2.py`, `noise_study.py naive`, `noise_mad.py` (T5 = RESCUE-MAD and the sigma-free MAD stop) |

## Everyday use (run from `imat_accel/`)
```
python run_all.py --list         what is stale and why
python run_all.py                re-run stale core steps, then sync_report
python run_all.py --all          also the optional steps
python run_all.py --force bench  recompute one step from scratch (deletes its outputs first)
python check_numbers.py          do the numbers in proposal.tex still match results/ ?
python sync_report.py --check    is report/ in sync with results/ and figures/ ?
cd ../report && latexmk -pdf proposal.tex      (or: python run_all.py --pdf)
```
Dependencies are explicit in `run_all.py` (e.g. `experiments` reads `bench.json` and `bench_p0.json`, so it runs after `bench_p0`).
A step is stale when an output is missing or older than its script, `imat_accel.py`, `config.py` or an input. **This uses file times, so after `git clone`, `git pull` or `git apply` they are arbitrary: treat `--list` as unreliable then and use `--force` (or `--force <step>`) when in doubt.**

## Conventions
- **Every table and figure caption in `proposal.tex` must say whether lower or higher is better (or `Nothing to rank`); `check_numbers.py` fails if one does not.**
- Change a seed set, grid or scenario only in `config.py`. Parameters tuned per scenario live in `results/bench.json`; scripts that need them read them by method name (a renamed method makes `leakage_check.py` stale: run `run_all.py --list`).
- Runs are deterministic (seeded); only `speed_compare` and `speed_methods` (wall clock) differ between runs.
- `bench.py` and `stop_more.py` are incremental (methods already present are kept); `--force` recomputes from scratch.
- After changing code or grids: `run_all.py` -> `check_numbers.py` -> fix the hand-written numbers it reports -> rebuild the PDF.
