# sparse-doa-ris

Estimate the **number and directions of a few sparse targets without knowing K or the noise level**, for a full array or a compressive RIS, and measure what that is worth for beamforming. Research code with every experiment reproducible.

> [!NOTE]
> This is a research draft, not a published method. The pipeline is close to NOMP (Mamandipoor et al.), the order rule combines known criteria (AICc-type penalty + extended BIC), and the main empirical finding about IMAT is negative. See [Limitations](#limitations).

[Quick start](#quick-start) · [How it works](#how-it-works) · [Experiments](#experiments) · [Key results](#key-results) · [Limitations](#limitations) · [Docs](#docs)

## Example

```python
import numpy as np
from sparse_doa import FullArray, estimate_doa

rng = np.random.default_rng(0)
model = FullArray(M=25, step_deg=2.0)                       # 25-element half-wavelength ULA, 2-degree grid
truth = np.array([-12.5, 43.85, 76.8])                      # K = 3, two targets are off the grid
s = np.exp(2j * np.pi * rng.random(3))
sig2 = 3 / 10 ** (15 / 10)                                  # 15 dB, one snapshot
y = model.eff(np.deg2rad(truth)) @ s + np.sqrt(sig2 / 2) * (rng.standard_normal(25) + 1j * rng.standard_normal(25))

th, k = estimate_doa(model, y, generator="omp")             # K and sigma are NOT given
print(k, np.round(np.rad2deg(th), 2))
```

Output of `python examples/quickstart.py` (this example plus a compressive-RIS one):

```text
array : K_hat = 3  angles [deg] = [-12.57  43.83  76.62]  truth = [-12.5   43.85  76.8 ]
RIS   : K_hat = 7  max |error| [deg] = 0.16
```

## Highlights

- **K and sigma unknown.** The number of targets is chosen on the *refined* residual energy with the V2 rule (`sparse_doa/order.py`), so grid mismatch does not fake extra targets.
- **Off-grid.** Joint Gauss-Newton refinement of all angles; 4 to 6 iterations in our test, sub-millisecond for K = 3 (experiment E02).
- **Two interchangeable candidate generators:** IMAT (iterative method with adaptive thresholding) and OMP. In our tests they are tied in most settings; OMP is cheaper (E11).
- **Two measurement models:** full array, and compressive RIS (`T < N` random unit-modulus phase patterns, single receive antenna).
- **Beamforming-level evaluation:** RIS phase alignment and array LCMV gains, not only angle errors (E13).
- **Reproducible:** `bash scripts/run_all.sh` regenerates every table in `results/` (about 10 minutes); fixed seeds.

## Installation

```bash
pip install -r requirements.txt     # numpy, scipy; tested with Python 3.12, numpy 2.5.4, scipy 1.18.1
python tests/test_basic.py          # 6 sanity checks, about 1 s
```

The package is used from the repository root (no `pip install` of the package itself).

## Quick start

```python
from sparse_doa import CompressiveRIS, estimate_doa, draw_angles

ris = CompressiveRIS(N=64, T=48)                  # 64 RIS elements, 48 random phase patterns
# y = ris.eff(theta_true) @ s + noise            # y has T = 48 complex samples
# th, k = estimate_doa(ris, y, generator="imat", kmax=12)   # angles in radians, K_hat
```

| Function | What it does |
|---|---|
| `FullArray(M, step_deg)` / `CompressiveRIS(N, T, step_deg, seed)` | measurement model, grid, effective steering `eff(theta)` |
| `imat_path`, `omp_path` | candidate models for k = 1..kmax, each refined by Gauss-Newton |
| `gauss_newton`, `energy` | off-grid refinement and residual energy (variable projection) |
| `scores`, `pick_disc` | model-order rules: `bic`, `ebic`, `v1`, `v2`, and the discrepancy rule (needs sigma) |
| `estimate_doa(model, y, generator, gamma=1.5, kmax=10)` | candidates -> refinement -> V2 order selection; returns `(angles_rad, K_hat)` |

## How it works

```text
y (T complex samples)
  |
  v
candidate generator ---- IMAT-seq: one IMAT run, k strongest local maxima of |s|
  |                      OMP-seq : add best grid atom for the current refined residual
  v
for k = 1..kmax: Gauss-Newton on the k angles (amplitudes by least squares)  ->  residual energy e_k
  |
  v
order rule on e_k:  V2(gamma) = n ln e_k + n(n+p)/(n-p-2) + 2*gamma*ln C(G,k)      n = 2T, p = 3k+1
  |
  v
K_hat = argmin_k V2,   angles = refined angles of the K_hat-atom model
```

The last term charges for choosing each atom as the best of G grid points (Chen and Chen's extended BIC); the middle term is the AICc-type small-sample penalty. `gamma = 1.5` was chosen on the array experiments (see [Limitations](#limitations)).

## Experiments

All scripts print the table that is stored in `results/`. Runtimes are for the machine used here.

| ID | Question | Script | Output | Time |
|---|---|---|---|---|
| E01 | IMAT vs OMP vs DL-IMAT, K known (legacy) | `experiments/legacy_exploratory/dl_imat_doa.py` | `results/legacy_dl_imat_doa.txt` | 22 s |
| E02 | Which refinement solver (diag. pseudo-Newton, GN, LM, BFGS)? (legacy) | `.../refine_compare.py` | `results/legacy_refine_compare.txt` | 15 s |
| E03 | IMAT vs OMP supports with the same GN refinement, K known (legacy) | `.../support_compare.py` | `results/legacy_support_compare.txt` | 3 s |
| E04 | K-free baseline with a median-based sigma estimate (negative result, legacy) | `.../kfree_compare.py` | `results/legacy_kfree_compare.txt` | 4 s |
| E05 | Test after refinement; discrepancy rule and BIC (legacy) | `.../kfree_v2.py` | `results/legacy_kfree_v2.txt` | 38 s |
| E06 | Extended BIC (legacy) | `.../kfree_v3.py` | `results/legacy_kfree_v3.txt` | 34 s |
| E07 | Order rules on 5 configs + held-out config F | `experiments/e07_model_order_validation.py [F]` | `results/e07_*.txt` | 72 s + 17 s |
| E08 | Close targets, separation 8 to 3 degrees | `experiments/e08_close_targets.py` | `results/e08_close_targets.txt` | 80 s |
| E09 | Is IMAT's edge under V2 a candidate-list artifact? | `experiments/e09_candidate_list_artifact.py` | `results/e09_candidate_list_artifact.txt` | 67 s |
| E10 | Calibration of `gamma` for IMAT and OMP | `experiments/e10_gamma_sweep.py` | `results/e10_gamma_sweep.txt` | 42 s |
| E11 | Compressive RIS, K = 4, 7, 10, T = 48, 32, 24 | `experiments/e11_ris_compressive.py T` | `results/e11_ris_compressive_T*.txt` | 3 x 23 s |
| E12 | Is IMAT's weakness in E11 just untuned parameters? | `experiments/e12_imat_tuning.py` | `results/e12_imat_tuning.txt` | 8 s |
| E13 | Beamforming-level gain: RIS phase alignment, array LCMV | `experiments/e13_beamforming_eval.py` | `results/e13_beamforming_eval.txt` | 23 s |

The legacy scripts (E01 to E06) are the original exploratory versions, kept unchanged because they produced the numbers discussed in `docs/WORKLOG.md`. They are self-contained and do not use `sparse_doa/`. E07 to E13 were refactored onto the library; key cells of their outputs were spot-checked against the earlier un-refactored runs and matched exactly (the full earlier outputs were no longer available for a complete diff).

## Key results

Setting: single snapshot, unit-modulus sources with random phase, success = correct K_hat and all angles within the stated tolerance. 150 to 300 runs per cell (60 for RIS), so differences below about 5 points are within noise. Full tables: [docs/RESULTS.md](docs/RESULTS.md).

- **Refinement matters and is cheap.** On correct supports (K = 3, M = 25, 20 dB) angle RMSE drops from 0.72 deg (on-grid) to 0.16 deg; Gauss-Newton needs about 4 iterations and 0.3 ms (E02). GN, LM and BFGS reach the same minimum.
- **Without K and sigma, 83 to 98 % success at 10 dB** with the V2 rule on six array configurations (M = 16 to 32, K = 3 to 5); that is 0 to 13 points below the rule that is given sigma (E07). The plain BIC fails (2 to 65 % at 10 dB); the search penalty is what fixes it.
- **Close targets:** with K known the pipeline separates a 3-degree pair (half the Rayleigh limit) in 94 % (IMAT) / 88 % (OMP) of runs at 15 dB (E08).
- **IMAT shows no advantage over OMP.** An apparent edge under V2 disappeared when `gamma` was calibrated for each (E10). In compressive RIS an untuned IMAT is clearly worse; with more iterations it is mixed against OMP (K-known success 80 vs 80, 95 vs 87, 82 vs 93 in the three hard cells, 60 runs each), and even the untuned version needs about 3.4 times the candidate-generation time (E11, E12).
- **Compressive RIS:** at 10 to 15 dB per measurement the pipeline works for T/K of about 6 or more (85 to 100 % in the cells with T/K of 6 or more) and degrades below T/K of about 5 (0 to 87 %). The failures are mostly an identifiability limit, because success with K known is about equally low (E11).
- **Beamforming gain barely depends on angle precision.** RIS phase alignment reaches 98 to 99.6 % of ideal for T = 48 (94.8 to 98.6 % for T = 32, K = 7), versus about 2 % for random phases; 2-bit phase quantisation costs about 0.9 dB, more than any estimation loss; off-grid refinement is worth about 0.2 to 0.3 dB over snapping to a 1-degree grid (E13).

## Limitations

- **Not novel by itself.** Detection with Newton refinement of all atoms and a noise-based stopping rule is NOMP; IMAT with steepest-descent angle learning is Zamani et al.; extended BIC and AICc are classical. No systematic literature review was done.
- **Tuning on test data.** `gamma = 1.5` and the choice of V2 over V1 were made after looking at array configurations A to E; only config F (E07) and the RIS runs are out of sample, and `gamma` was not re-tuned for RIS. The "best gamma" columns in E10 are optimistic for both generators.
- **Narrow scenarios.** Half-wavelength ULA, single snapshot, equal-power unit-modulus sources, white Gaussian noise, targets at least 8 degrees apart in the RIS experiments (3 to 8 degrees only for the full array), continuous RIS phases, one fixed random phase pattern, one seed per experiment.
- **Beamforming evaluation is partial.** Single user, no pilot overhead accounting, and the compressive regime below T/K of about 5 was not evaluated at beamforming level. In E13 part B, the 4-degree-pair case is not a meaningful loss measure (the true angles lie on the grid and the genie LCMV is ill conditioned).
- **Timing numbers** (ms) are machine dependent; only ratios are meaningful.
- **Bibliography:** see the comments in `paper/references.bib`; three entries were not re-verified online.

## Docs

- [docs/BACKGROUND_FA.md](docs/BACKGROUND_FA.md): the problem, how sparsity enters, the problem formulas, and the classification of solutions (Persian; the English version is Sections 1 to 3 of the paper).
- [docs/WORKLOG.md](docs/WORKLOG.md): what was done in order, decisions, and the mistakes that were corrected.
- [docs/RESULTS.md](docs/RESULTS.md): result tables with the source file of each.
- [paper/main.tex](paper/main.tex), [paper/references.bib](paper/references.bib): technical-report draft (`make paper`); Sections 1 to 3 state the problem and classify solutions, Sections 4 onward are this project. Figures are TikZ/pgfplots sources in `paper/figures/` (setup, sparse representation, Rayleigh limit, solution families, pipeline, and two result plots drawn from the paper's tables).

## Testing

```bash
python tests/test_basic.py       # or: python -m pytest tests (if pytest is installed)
```

## License

None chosen yet; add one before sharing the code.
