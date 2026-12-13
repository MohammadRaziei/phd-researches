# Sensitivity analysis of the VO-IMAT controller constants

Everything here is additive: `vo_imat.py` and `check_vs_repo.py` are untouched.
`vo_imat_ext.py` reproduces `vo_imat(method='vo')` with its defaults (`python3 vo_imat_ext.py` runs the self-test).

Run from `papers/imat-r/codes` with `PYTHONPATH=.:../../../vo-imat/codes`:

| step | command (prefix: `python3 ../../../vo-imat/codes/`) | time |
|---|---|---|
| Wachter edges vs measured spectrum of F_S | `spectral_check.py` | 10 s |
| seed-noise floor, fixed alpha | `sensitivity.py noise` | 10 s |
| Morris screening, 8 factors, 270 runs | `sensitivity.py morris 250` (repeat until 270/270), then `sensitivity.py report` | 7 min |
| noise floor, alpha re-tuned | `oat.py noise` | 10 s |
| one-at-a-time sweeps, alpha re-tuned | `oat.py sweep` | 3 min |
| ablations (ramps, restart, spectral eta) | `oat.py ablate` | 1 min |
| gate constants on the 256x256 image | `image_gate.py` | 4 min |

Seeds: sensitivity 130000-130023, noise blocks 131000+/133000+, OAT 132000-132023, images 70000-70004 / tune 100-102.
None of them is used by any other script of the repository.

Limits: noise-free, DCT, 1-D sparse scenarios of the repository + one image; 24 seeds per scenario (X2 alone has sd 0.14 at that size);
OAT misses interactions; the ranges are my choice; nothing here is a convergence result.

## Which results come from which script

Archived scripts (reproduce with the commands above): `spectral_check.py`, `sensitivity.py` (noise, morris, report), `oat.py` (noise, sweep, ablate), `image_gate.py`.

Results written to `results/` by short inline snippets whose driver code is **not** archived (they only call `harness.py`, `image_gate.evaluate`
and `oat.tuned_eval` with the options of `vo_imat_ext.solve_ext`): `image_tgate.json` (p-free gate `gate_t`), `image_ideas1.json`
(`fade`, `sym`, `eta_rule='spectral'` on the image), `image_ideas2.json` and `sparse_stepone.json` (`step_one`), `step_mix.json` (`step_mix`),
`rich_iters.json` (`rich_iters`).

Printed but not saved at all: the IMAT-versus-VO-IMAT comparison on the nine sparse scenarios (40 seeds, 134000-134039), the PSNR-versus-pairs
curve of IMAT and VO-IMAT on the image, the spectral-probe diagnostics (23 firings in 216 runs), and the check that `restart` momentum is
almost never active on the image.
Plain IMAT through `solve_ext` is `step_one=True, momentum='none', eta_rule='none'` (checked to equal `vo_imat(method='imat')` on the image).
