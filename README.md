# qsparse-draft

Classical emulation of a hybrid quantum NIHT (QNIHT) for sparse recovery, with small Qiskit demonstrators for the quantum primitives it relies on.

> [!WARNING]
> Research draft. The quantum subroutines are emulated classically with controlled errors. There is no circuit-level implementation, no QRAM, and no claim of quantum speedup.

## Try it

Run from the project root:

```python
import sys; sys.path.insert(0, "codes")
import numpy as np
from problems import make_problem
from algorithms import niht, snr_db
from qsim import ErrorModel, QuantumEmulator

Phi, y, x = make_problem(200, 700, 40, seed=1)
emu = QuantumEmulator(ErrorModel(eps_i=1e-2, eps_f=1e-3), y_norm=np.linalg.norm(y))
x_hat, _ = niht(Phi, y, 40, emu=emu)
print(f"{snr_db(x, x_hat):.1f} dB after {emu.n_sweeps} sweeps")
```

```text
158.7 dB after 63 sweeps
```

## What is in here

- `niht`: Normalized Iterative Hard Thresholding. Pass an emulator to get the QNIHT variant.
- `omp`: Orthogonal Matching Pursuit. Pass an emulator to get a QOMP-style variant (error-resetting residual, noisy sweep, exact projection).
- `imat`: Iterative Method with Adaptive Thresholding in sparse-state form (exponentially decaying threshold, support capped at `s`). With an emulator it is the QIMAT variant.
- `htp`: normalized Hard Thresholding Pursuit (NIHT step plus exact least squares on the support each iteration). With an emulator it is the QHTP variant.
- `QuantumEmulator`: noisy inner-product sweep and noisy norm estimation, with operation counters.
- Two precision modes: `absolute` (fixed precision `eps_i` for every sweep) and `relative` (adaptive precision `eps_i * ||r|| / ||y||`, so the oracle gets more expensive as the residual shrinks). Every sweep records its effective precision and queries are charged accordingly.
- `codes/qiskit_primitives.py`: swap-test overlap estimation and Grover threshold marking on 3-6 qubits.
- `reports/draft.tex`: working write-up of the idea, the error model and the results.

## Install

Tested with Python 3.12, qiskit 2.6.2 and qiskit-aer 0.18.4.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python codes/run_experiments.py --quick   # about a second, 3 trials per point
python codes/run_experiments.py           # QNIHT error sweep, 20 trials per point
python codes/compare_qomp.py              # QOMP vs QNIHT comparison, 20 trials per point
python codes/compare_cost_ideas.py        # cost-reduction ideas, 20 trials per point
python codes/compare_noise.py             # noisy measurements, 20 trials per point
python codes/check_perturbation_bound.py  # numerical check of the proof's key inequality
python codes/check_scaling.py             # scaling predictions of the bound vs emulation
python codes/compare_imat.py              # QIMAT vs QOMP vs QHTP-G, noiseless and noisy
python codes/state_input_crossover.py     # state-input regime: quantum vs tomography + classical
python codes/m_scaling.py                 # same, with the number of atoms m varied (about 10 minutes; resumable with --resume --m-values)
pytest                                    # 17 tests
```

Outputs go to `results/`:

| File | Content |
|---|---|
| `eps_sweep.csv` | output SNR per (error model, `eps_i`, trial) |
| `eps_sweep.png` | median SNR versus `eps_i` |
| `cost_model.csv` | illustrative classical-versus-quantum operation counts |
| `compare.csv`, `compare_summary.csv`, `compare.png`, `compare_cost.png` | QOMP vs QNIHT variants vs classical OMP/NIHT/HTP |
| `ideas.csv`, `ideas_summary.csv`, `ideas.png`, `ideas_cost.png` | cost-reduction ideas (fixed `eps_f`, sparsity growth) |
| `noise.csv`, `noise_summary.csv`, `noise.png` | noisy measurements (input SNR 10-40 dB) |
| `scaling.csv` | error floor and tolerated `eps` versus sparsity `s` |
| `imat.csv`, `imat_summary.csv`, `imat.png`, `imat_cost.png` | QIMAT vs QOMP vs QHTP-G |
| `state_input.csv`, `state_input_summary.csv`, `state_input.png` | state-input regime: quantum vs tomography + classical recovery |
| `m_scaling.csv`, `m_scaling_summary.csv`, `m_scaling.png` | the same comparison with `m` from 350 to 44800 |

Build the report with `cd reports && latexmk -pdf draft.tex`.

## Results so far

One problem family: Gaussian 200x700 dictionary, 40 nonzeros, noiseless, 20 trials, `eps_f = eps_i / 10`. These are properties of the emulation, not of quantum hardware.

| Error model | Observation |
|---|---|
| relative | Same SNR as classical NIHT (about 157 dB) up to `eps_i = 0.1`, more iterations as `eps_i` grows, failure at `0.3` |
| absolute | Error floor proportional to `eps_i`: about 69, 49, 31 dB at `1e-4`, `1e-3`, `1e-2` |

Both modes are legitimate operating points of an oracle whose error scales with `||y||`; they differ in how much precision you pay for. The older `eps_sweep` numbers above only measure noise tolerance, not cost.

### QOMP vs QNIHT and improved variants

Same emulator, 20 trials, `m = 700`, `s = 40`, `eps_f = eps_i / 10`. Improvements tried on QNIHT:

1. **Exact least squares on the support each iteration** (Hard Thresholding Pursuit, `QHTP`). Resets the coefficient error like QOMP's error-resetting, at the price of a QSVT-style projection.
2. **Top-s by Grover with unknown number of marked items** (`-G`): cost `sqrt(m*s)` instead of `s*sqrt(m)`. Cost accounting only; recovery is unchanged.
3. **Stop when the support is unchanged for 3 iterations.**

Mean fraction of the true support recovered, and median illustrative queries (constants and polylog dropped), QOMP vs QHTP-G:

| Setting | `eps_i` | QOMP support | QOMP queries | QHTP-G support | QHTP-G queries |
|---|---|---|---|---|---|
| 200 meas., absolute | 1e-3 | 0.989 | 1.1e7 | 1.000 | 1.4e7 |
| 200 meas., absolute | 1e-2 | 0.955 | 1.1e6 | 0.941 | 7.3e7 (hits the 300-iteration cap) |
| 200 meas., relative | 1e-1 | 0.986 | 2.7e6 | 1.000 | 7.2e6 |
| 150 meas., absolute | 1e-3 | 0.930 | 1.2e7 | 0.944 | 2.4e7 |
| 150 meas., relative | 1e-2 | 0.975 | 2.0e7 | 0.943 | 1.0e8 |
| 150 meas., relative | 1e-1 | 0.934 | 1.3e6 | 1.000 | 8.3e6 |

What the full tables (`results/compare_summary.csv`) show:

- **Improvement 1 closes the quality gap.** QHTP-G recovers about as much support as QOMP wherever it converges (6 to 11 iterations instead of 40), and more at a few points.
- **Improvement 3 backfires on plain NIHT.** `QNIHT-G` stops on a wrong support: at 150 measurements it recovers 0.52-0.59 of the support against 0.84-0.92 for the original.
- **QOMP is still cheaper where QHTP-G converges, by 1.3x to 6.3x** (ratios of medians; in `relative` mode the cost is heavy-tailed, interquartile range about 1.1-2.2 times the median, so those ratios are rough). Where QHTP-G does not converge (absolute mode, `eps_i >= 1e-2`) it runs to the cap and is far more expensive and worse.
- **Adaptive precision helps.** At 200 measurements QOMP reaches 0.986 for 2.7e6 queries in `relative` mode with `eps_i = 0.1`, against 0.989 for 1.1e7 in `absolute` mode with `eps_i = 1e-3`, about 4x less.
- **The original QNIHT with adaptive precision is hopeless**: running to `||r|| <= 1e-8 ||y||` needs sweeps with effective precision near `1e-10`, giving 1e12-1e14 queries.
- **Noise sometimes helps HTP.** At 150 measurements classical HTP recovers 0.835 of the support, QHTP-G with `relative` `eps_i = 0.1` recovers 1.000, and it breaks at `0.3`. I read this as noise knocking classical HTP out of wrong fixed points, not as a quantum benefit. A fair classical baseline would be OMP (0.968) or HTP with random perturbations.

So in this emulation QHTP-G matches QOMP's quality but not its cost. The earlier statement that QNIHT is worse than QOMP remains true for plain QNIHT; the fix that works is exact least squares on the support, which costs the same QSVT projection that QOMP uses.

### Cost-reduction ideas tried

Same setup (`codes/compare_cost_ideas.py`, 20 trials). Neither idea closes the cost gap.

| Idea | Effect on cost | Effect on support |
|---|---|---|
| Fixed `eps_f = 0.1` for norm estimates | `absolute` mode: -27% for QOMP, -15% to -33% for QHTP-G. `relative` mode: about 0, because late sweeps dominate | QOMP unchanged; QHTP-G within about 0.03 |
| Growing target sparsity (`s/2 -> s` or `s/4 -> s/2 -> s`) in QHTP | No reliable saving; changes of up to 40% in either direction, inside the trial-to-trial spread | Better at 150 measurements: 0.934 -> 0.978 (`s/2`) or 1.000 (`s/4`) at `relative` `eps_i = 0.03`; 0.955 -> 0.980 at `absolute` `eps_i = 1e-3` |

Remaining gap, medians, ideas applied: 200 measurements, `absolute`, `eps_i = 1e-3`: QOMP 7.8e6 vs QHTP-G 1.1e7-1.2e7. 150 measurements, `relative`, `eps_i = 0.1`: QOMP 1.3e6 (support 0.934) vs QHTP-G 9.3e6-1.1e7 (support 1.000). Growth also helps classical HTP (0.795 -> 0.887 at 150 measurements, 10 trials), so that quality gain is not quantum-specific.

### Noisy measurements

`codes/compare_noise.py`: white Gaussian measurement noise at input SNR 10, 20, 30 and 40 dB, 200 and 150 measurements, `eps_f = 0.1`, three oracle operating points (`absolute` `1e-3` and `1e-2`, `relative` `0.1`), 20 trials. QOMP runs exactly `s` iterations; QHTP-G stops after three unchanged supports. "Oracle LS" is exact least squares on the true support, the noise-limited best case (output SNR about input SNR + 6 dB at 200 measurements).

- **Measurement noise dominates oracle noise.** At 200 measurements and 20 dB the support recovered is 0.866 for classical OMP and 0.868, 0.857, 0.859 for QOMP at the three operating points. At 40 dB output SNR is 44.7 dB for OMP and QOMP (`absolute` `1e-3`), 44.5 dB (`relative` `0.1`), but 40.3 dB for `absolute` `1e-2`.
- **Noise makes adaptive precision much cheaper.** The residual cannot fall below the noise floor, so late sweeps never need tiny `eps_eff`. QOMP in `relative` mode at `eps_i = 0.1`, 200 measurements: 2.7e6 queries noiseless, against 2.3e5 (10 dB), 4.8e5 (20 dB), 8.1e5 (30 dB), 1.4e6 (40 dB). The huge noiseless costs partly came from demanding `||r|| -> 0`.
- **QHTP-G's stopping rule breaks with noise.** The three-unchanged-supports rule often never fires and the run hits the 300-iteration cap, for example 7.4e7 against 4.8e5 queries for QOMP (about 150x) at 200 measurements, 20 dB, `relative` `0.1`. Where it does stop (`absolute` `1e-3`, 11-21 iterations) QOMP is cheaper by 2.6x to 5.3x. A noise-aware stopping rule has not been tried.
- **Quality is on par, with one regime where QHTP-G is ahead.** At 150 measurements and 40 dB QHTP-G reaches support 0.956-0.978 and output SNR 43.9-44.9 dB (oracle 44.9), against 0.930 and 42.3 dB for QOMP (`absolute` `1e-3`) and 0.949 and 41.9 dB for classical OMP. At 150 measurements and 20 dB the order flips: QOMP 0.835, QHTP-G 0.775-0.791. Classical HTP and NIHT are much worse with noise at 150 measurements (support 0.677 and 0.487 at 20 dB). The QHTP-G advantage at 40 dB probably has the same cause as the noiseless "noise helps HTP" observation, and is not a quantum benefit.

The conclusion does not change: no regime was found where the NIHT/HTP family is cheaper than QOMP.

### A perturbation bound (proof in `reports/draft.tex`)

For iterative hard thresholding with a fixed step and an inexact sweep `x_{k+1} = H_s(x_k + Phi^T(y - Phi x_k) + g_k)`, under a restricted isometry condition `delta_3s < 1/2`:

`||x* - x_{k+1}|| <= 2 delta_3s ||x* - x_k|| + 2 sqrt(1 + delta_2s) ||e|| + 2 sqrt(2s) ||g_k||_inf`

- Fixed precision (`||g||_inf <= eps ||y||`): linear convergence to an error floor of order `sqrt(s) eps ||y||`.
- Adaptive precision (`||g||_inf <= eps ||r_k||`): linear convergence if `eps < (1 - 2 delta_3s) / (2 sqrt(2s (1 + delta_2s)))`, so the tolerated `eps` shrinks like `1/sqrt(s)`.
- Checks: the inequality, with instance-specific constants, held on all 4500 random steps (largest left/right ratio 0.57). The scaling predictions agree in direction with the emulation (floor slope 0.35 against at most 0.5; tolerated `eps` falls from 0.4 to 0.2 for `s` from 10 to 80, slope -0.36 against -0.5), coarsely and far from the RIP regime.
- Scope: IHT with fixed step only. NIHT's adaptive step, HTP's projection and QOMP are not covered. It says nothing about cost.
- **Not new.** It specializes known results: the proof structure is Blumensath and Davies (2009, arXiv:0805.0510), and Golbabaee and Davies (arXiv:1706.00092) analyse inexact projected gradient with approximate gradient and projection oracles. Their fixed-precision oracles match our fixed precision and their progressive fixed precision oracles (geometrically decaying error) match our adaptive precision. The RIP condition used here (`delta_3s < 1/2`) is weaker than the best known for unit-step IHT (`delta_3s < 0.618`, Zhao et al. 2022).

### Literature search

Searches on alphaXiv (three queries), Consensus and SciSpace found **no quantum version of IHT, NIHT, HTP, CGIHT or IMAT**. The Elicit search could not run (the account has no API access). Related quantum work found: QOMP (Bellante, Vanerio, Zanero, arXiv:2510.06925), quantum matching pursuit (Phys. Rev. A 105, 022414), QAOA inside matching pursuit (arXiv:2403.17399), quantum pathwise Lasso (Quantum 9, 1674), a photonic "quantum compressed sensing" protocol (arXiv:2605.15784, a different setting) and a tensor-network one (Sherbert et al. 2022, abstract only). This is an absence in a limited search, not proof that none exists.

### QIMAT (emulated)

`codes/compare_imat.py`. IMAT: `x_{k+1} = T_thr_k(x_k + lam * Phi^T (y - Phi x_k))`, `thr_k = thr_0 * exp(-beta k)`, support capped at `s`; `lam = 0.5`, `beta = 0.1` tuned on separate seeds. The controller stores the sparse `x_k`; the quantum part is the sweep plus a threshold-marking Grover search with unknown number of marked entries (cost `sqrt(m * marked)`, where `marked` grows from 1 to `s`). No projection and no norm-based step, so no QSVT and few norm estimates. 20 trials, `eps_f = 0.1`. I found no published quantum IMAT.

Mean support recovered (noiseless) and median illustrative queries:

| Setting | `eps_i` | QOMP | QHTP-G | QIMAT |
|---|---|---|---|---|
| 200 meas., absolute | 1e-3 | 0.989 / 7.8e6 | 1.000 / 1.2e7 | 0.997 / 7.8e6 |
| 200 meas., relative | 1e-1 | 0.986 / 2.7e6 | 1.000 / 1.0e7 | 1.000 / 2.5e7 |
| 150 meas., absolute | 1e-3 | 0.930 / 8.4e6 | 0.955 / 1.9e7 | 0.897 / 5.6e6 |
| 150 meas., relative | 1e-2 | 0.975 / 2.0e7 | 0.944 / 6.3e7 | 0.914 / 1.5e7 |
| 150 meas., relative | 1e-1 | 0.934 / 1.3e6 | 1.000 / 9.4e6 | 0.785 / 3.7e5 |

- Classical IMAT with the sparsity cap is strong: support 1.000 at 200 measurements and 0.944 at 150, against 0.968 for OMP and 0.828 and 0.835 for NIHT and HTP, but it takes 115-150 iterations.
- **QIMAT is the cheapest member of the threshold family** (no QSVT). At 200 measurements and fixed precision `1e-3` it ties QOMP on cost (7.8e6 each) with slightly higher support (0.997 vs 0.989).
- **With adaptive precision it is 3x-10x more expensive than QOMP at 200 measurements** for equal quality, because its slow linear convergence (about 60 iterations after the stop rule, 115-150 without) means many sweeps, the last ones at tiny effective precision.
- **At 150 measurements QIMAT recovers less support than QOMP** in every setting tested (0.785-0.914 vs 0.93-0.975) even where it is cheaper. On the cost-quality frontier QOMP with adaptive precision dominates there.
- Without a stopping rule, QIMAT in `relative` mode needs 1e11-1e13 queries. The stagnation stop used here sometimes stops on a wrong support.
- Noisy measurements (20 and 40 dB, 200 and 150 measurements, `absolute` `1e-3` and `relative` `0.1`): quality on par with QOMP at 200 measurements (0.837-0.978 vs 0.859-0.975), lower at 150 measurements (0.68-0.90 vs 0.80-0.93); cost lower in some points and higher in others (see `results/imat_summary.csv`).

Cell-by-cell check against QOMP (24 settings: noiseless grid plus noisy points, paired bootstrap over trials): QIMAT is cheaper in 13 of 24 and has mean support at least as high in 8 of 24. It is both cheaper and at least as good in **3 of 24 cells, all at 200 measurements with fixed precision `1e-3`**: noiseless (cost ratio 0.99, support +0.008, 95% interval +0.004 to +0.014), noisy 20 dB (cost ratio 0.57, support +0.005, interval -0.002 to +0.014) and noisy 40 dB (cost ratio 0.94, support +0.003, interval -0.004 to +0.010). Only the first has a support interval above 0, and the gain is small; picking 3 cells out of 24 after the fact also inflates the chance of such a result.

So QIMAT is a competitive member of the family, not a winner. Caveats: the cap at `s` uses the known sparsity (IMAT's usual selling point of not needing `s` is lost; the uncapped variant was not tested); `lam` and `beta` were tuned on noiseless data and reused for noisy; the cost of estimating the values of the marked entries (up to `s/eps` per sweep) and of preparing `Phi x_k` is not counted. INPMAT (null-space projection) was not emulated: my reading is that its iterate `x_0 + (I - Phi^+ Phi) s_k` is dense, so it has no sparse classical description for the hybrid scheme (unverified).

### State-input regime (signal available only as copies of `|y>`)

`codes/state_input_crossover.py`. This is the setting where a quantum advantage claim is most meaningful, because a classical algorithm cannot read `y` directly. Compared, for `s` = 10, 20, 40, 80 with `n = 6 s`, `m = 700`:

- **Classical:** pure-state tomography of `y` to relative error `delta` (about `n / delta^2` copies, constant 1, collective measurements: optimistic for the classical side), then classical OMP or IMAT. The tomography error acts as measurement noise at SNR `-20 log10(delta)`. It also needs about `n m s` flops for OMP.
- **Quantum:** QOMP / QHTP-G / QIMAT with coherent access to `|y>`, cost in the illustrative query model, with the support quality actually reached under oracle noise.

Cheapest cost to reach a target support (10 trials per point):

| Target support | `s` | classical copies | classical flops | quantum queries (best) | break-even flops per query |
|---|---|---|---|---|---|
| 0.9 | 10 | 2.4e4 | 4.2e5 | 9.9e4 (QOMP) | 4.3 |
| 0.9 | 40 | 9.6e4 | 6.7e6 | 2.5e5 (QOMP) | 27 |
| 0.9 | 80 | 4.8e4 | 2.7e7 | 6.9e5 (QOMP) | 39 |
| 0.95 | 10 | 2.4e4 | 4.2e5 | 2.6e5 (QHTP-G) | 1.6 |
| 0.95 | 40 | 2.7e5 | 6.7e6 | 7.5e5 (QOMP) | 9.0 |
| 0.95 | 80 | 1.9e5 | 2.7e7 | 2.1e6 (QOMP) | 13 |

- **Sample count: no quantum advantage.** Tomography needs fewer copies than the quantum algorithms need queries at all four sizes (ratio 0.07-0.49), with no trend toward a crossover: quantum cost grows roughly linearly in `s` (log-log slope about 1.0) like the classical copy count.
- **Total operations: the quantum side only wins if a query is cheap.** Classical flops exceed quantum queries by 1.6-39 times, so the quantum algorithm is ahead only if one query costs less than that many flops. This break-even grows about linearly with `s` at fixed `m` (slope 0.97-1.01). In this model the flop cost scales with `m` and the query cost with `sqrt(m)`, so it should also grow with `m` (not simulated).

#### Varying the number of atoms `m`

`codes/m_scaling.py`: `s = 20`, `m` from 350 to 44800, `n = round(2 s ln(m/s))` (classical OMP and IMAT keep support 1.00 on the noiseless problems), target support 0.9, 6 trials.

| `m` | `n` | classical copies | classical flops | quantum queries (best, QOMP) | break-even flops per query |
|---|---|---|---|---|---|
| 350 | 114 | 4.6e4 | 8.0e5 | 6.4e4 | 12 |
| 2800 | 198 | 7.9e4 | 1.1e7 | 5.1e5 | 22 |
| 11200 | 253 | 2.5e4 | 5.7e7 | 3.3e5 | 173 |
| 44800 | 309 | 3.1e4 | 2.8e8 | 6.4e5 | 430 |

- **Samples: the gap widens in favour of tomography.** Copies stay about flat (they follow `n`, which grows like `log m`) while quantum queries grow with `m` (log-log slope 0.36), so copies/queries falls from 0.71 to 0.05. In sample count the quantum algorithms never win here.
- **Total operations: the break-even grows with `m`.** Classical flops grow with slope 1.2 and quantum queries with 0.36, so the break-even flops per query rises from about 12 to 430 (log-log slope 0.84; noisy, the curve is jagged). A query would have to cost less than about 430 flops at `m = 44800`. Rough extrapolation of the fitted slope (not a result, 8 points, grids are coarse): of the order of 10^3-10^4 at `m` around 10^6 and 10^4-10^6 at `m` around 10^9.
- Best quantum algorithm: QOMP at every `m`. Caveats: one `s`, coarse `delta` and `eps` grids (the jaggedness comes from them), 6 trials, optimistic tomography bound, no QRAM or state-loading cost for the `m`-atom dictionary, no fast classical operators (FFT-type, where classical flops are far lower than `n m s`), query and flop not comparable units.

- Caveats: four values of `s`, `m` fixed, a coarse `delta` grid (the classical cost steps between grid points), the classical copy count is an optimistic bound, stronger classical strategies (compressed tomography, dequantized algorithms with sample access) are not modelled, query and flop are not comparable units, and the hyper-parameters are not retuned per `s`.

## Layout

```text
codes/        qsim.py, algorithms.py, problems.py, run_experiments.py,
              qiskit_primitives.py, tests/
reports/      draft.tex (and draft.pdf)
results/      CSV and PNG outputs
handoff.md    context, decisions, caveats, next steps
```

## Limits

- The step-size computation, residual and `Phi g` are exact in the emulation; preparing them as quantum states is not emulated.
- The query model drops constants and polylog factors. QOMP's coefficient-estimation stage is not counted, nor is QNIHT's LCU overhead for preparing `Phi x_k`.
- Measurement noise was tested only for white Gaussian noise at four SNRs; the noiseless tables above remain the main comparison.
- `results/cost_model.csv` charges the adaptive-precision QNIHT run to `||r|| <= 1e-8 ||y||`; its classical/quantum ratio is near 0 (no advantage), and its larger-size rows reuse sweep statistics from the small problem, so do not read them as scaling evidence.
- The Qiskit phase oracle is built directly from a classical array, so it demonstrates amplitude amplification only, not an efficient way to compute the entries.

See [`handoff.md`](handoff.md) for the full list of caveats and what has not been verified.
