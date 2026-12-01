# Handoff

Written 2026-11-29. Read this first if you are continuing the work (human or another Claude session).

## Goal

The user (Persian speaker, replies in Persian are preferred; files are in English) wants a quantum version of a compressed-sensing algorithm. They had seen QOMP (quantum OMP) and asked whether quantum versions of IMAT, NIHT or CGIHT exist or can be designed. A search found no published QIMAT, quantum NIHT or quantum CGIHT. This project drafts the one that maps most directly onto QOMP's toolbox.

## Decision: start with QNIHT

| Candidate | Needs beyond QOMP's primitives | Verdict |
|---|---|---|
| QIMAT | threshold marking (Grover with unknown number of marked items), many iterations, no known convergence theory | later |
| Q-INPMAT | pseudo-inverse = QOMP column-space projection (QSVT), so close to drop-in | possible second step |
| QNIHT | none: sweep, top-s by repeated max finding, norm estimates | chosen |
| QCGIHT | same as QNIHT plus a support-restricted conjugate direction (classical, s-sparse) | natural extension, likely fewer iterations |

Main weakness shared by IMAT, NIHT, CGIHT: no error-resetting as in QOMP, because x_k is carried between iterations.

## State of the project

| Item | Status |
|---|---|
| `codes/` emulator, NIHT/QNIHT, OMP/QOMP-style, HTP/QHTP, problem generator, experiment scripts | done, 17 pytest tests pass |
| `codes/compare_qomp.py` QOMP vs QNIHT, QNIHT-G, QHTP-G comparison with honest per-sweep cost | done, results in `results/compare*.{csv,png}` |
| `codes/compare_cost_ideas.py` fixed eps_f and support-growth ideas | done, results in `results/ideas*.{csv,png}` |
| `codes/compare_noise.py` noisy measurements (10-40 dB) | done, results in `results/noise*.{csv,png}` |
| `codes/check_perturbation_bound.py`, `codes/check_scaling.py` checks for the perturbation bound | done, `results/scaling.csv` |
| `codes/compare_imat.py` QIMAT (emulated) vs QOMP and QHTP-G, noiseless and noisy | done, results in `results/imat*.{csv,png}` |
| `codes/state_input_crossover.py` state-input regime (tomography + classical vs quantum) | done, results in `results/state_input*.{csv,png}` |
| `codes/m_scaling.py` same comparison with m = 350..44800 (s = 20) | done, results in `results/m_scaling*.{csv,png}`; resumable (`--resume --m-values`) |
| Perturbation bound for IHT with inexact sweep (proof in `draft.tex`) | written, self-contained proof, checked numerically, shown to be a specialization of known results; NOT peer reviewed |
| `codes/qiskit_primitives.py` (swap test, Grover threshold) | done, tested on 3-6 qubits |
| `results/` from the full run (20 trials) | generated, matches the tables in `reports/draft.tex` |
| `reports/draft.tex` | updated with the QOMP comparison; recompile with `latexmk -pdf` |
| QCGIHT, Q-INPMAT code | not started (QIMAT done) |
| Input noise, coherent dictionaries, other sizes | not done |
| Convergence or perturbation theory | not done |

## Results (single problem family)

200x700 Gaussian dictionary, s = 40, noiseless, 20 trials, eps_f = eps_i / 10.

- Relative error model: SNR equal to classical NIHT (about 157 dB) up to eps_i = 0.1; median iterations rise from 57 to 72; failure at 0.3 (median -36.5 dB).
- Absolute error model: SNR falls about 20 dB per decade of eps_i (69.5 dB at 1e-4, 31.0 dB at 1e-2, 6.7 dB at 0.1).

## QOMP vs QNIHT and the three improvements (main findings so far)

Setting: m = 700, s = 40, 200 and 150 measurements, 20 trials, eps_f = eps_i / 10, modes `absolute` (fixed precision) and `relative` (adaptive precision eps_eff = eps_i * ||r|| / ||y||). Every sweep records its effective precision, and queries are charged with it.

Variants: `QNIHT (orig)`; `QNIHT-G` = Grover top-s accounting + stop after 3 unchanged supports; `QHTP-G` = normalized HTP (exact least squares on the support every iteration) + Grover top-s + stagnation stop. Improvement 1 = least squares step, 2 = Grover top-s, 3 = stagnation stop.

1. **Plain QNIHT is worse than QOMP** in support recovery (earlier result, still true): 150 measurements, QOMP ahead at every eps_i in both modes.
2. **Improvement 1 (least squares on the support) is the one that works.** QHTP-G recovers about as much support as QOMP wherever it converges, in 6-11 iterations (QOMP: 40). It costs the same QSVT projection (factor (1 + sqrt|S|) / gamma per iteration) that QOMP needs, so the "no QSVT" advantage of QNIHT is gone.
3. **Improvement 2 (Grover top-s)** only changes the cost accounting (sqrt(m*s) vs s*sqrt(m)); recovery unchanged.
4. **Improvement 3 (stop on stagnant support) backfires on plain NIHT**: QNIHT-G stops on a wrong support (150 meas.: 0.52-0.59 vs 0.84-0.92 for the original). It does no harm to QHTP-G, whose residual hits zero once the support is right.
5. **QOMP is still cheaper where QHTP-G converges, by 1.3x to 6.3x** (ratios of medians: e.g. 200 meas. absolute eps 1e-3: 1.4e7 vs 1.1e7; 150 meas. relative eps 0.1: 8.3e6 vs 1.3e6). Where QHTP-G fails to converge (absolute, eps_i >= 1e-2) it hits the 300-iteration cap: e.g. 7.3e7 vs 1.1e6 at 200 meas., eps 1e-2, and worse support.
6. **Adaptive precision saves about 4x for QOMP** at equal support: 200 meas., relative eps 0.1 gives 0.986 for 2.7e6 queries vs absolute eps 1e-3 giving 0.989 for 1.1e7.
7. **Original QNIHT with adaptive precision is hopeless** (1e12-1e14 queries to reach ||r|| <= 1e-8 ||y||), and `results/cost_model.csv` (which charges this run) gives a classical/quantum ratio near 0.
8. **Odd observation:** at 150 meas., classical HTP recovers 0.835 of the support while QHTP-G with relative eps 0.1 recovers 1.000 (0.53 at eps 0.3). Checked: not caused by the stopping rule. Interpretation (unverified): noise kicks classical HTP out of wrong fixed points. This is not a quantum advantage; a fair baseline is OMP (0.968) or HTP with random perturbations.

Net: with the improvements QNIHT-family quality is on par with QOMP, cost is not. So far no regime was found where it beats QOMP.

### Cost-reduction ideas (tested after the above)

- **Fixed eps_f = 0.1 instead of eps_i / 10:** `absolute` mode saves 27% for QOMP and 15-33% for QHTP-G; `relative` mode about 0 (late sweeps with tiny eps_eff dominate). Quality: QOMP identical, QHTP-G within about 0.03.
- **Support growth in QHTP** (target sparsity [s/2, s] or [s/4, s/2, s]): no reliable cost saving. It improves support at 150 measurements (e.g. relative eps 0.03: 0.934 -> 0.978 / 1.000; absolute eps 1e-3: 0.955 -> 0.980). Classical HTP also improves with growth (0.795 -> 0.887, 10 trials), so this is not a quantum effect.
- **Remaining gap:** QOMP cheaper by about 1.4x-2.2x in `absolute` mode at eps_i = 1e-3 and about 3x-7x in `relative` mode at eps_i = 0.1, where QHTP-G has higher support (1.000 vs 0.934 at 150 meas.).
- **Statistical caveat:** in `relative` mode the cost is heavy-tailed because it depends on the effective precision of the last sweep; IQR/median is 1.1-2.2 over 20 trials. Ratios from medians in that mode are rough; absolute-mode costs are tight (QOMP IQR/median 0.02-0.06, QHTP-G about 0.5). Means would be dominated by the tail.
- **Not tried:** multi-atom selection in QOMP (StOMP/gOMP-style, from memory), coarse-then-fine candidate search for large m, cheaper or incremental projection.

### Noisy measurements (tested after the above)

Setup: white Gaussian noise, input SNR 10/20/30/40 dB, 200 and 150 measurements, eps_f = 0.1, operating points absolute 1e-3, absolute 1e-2, relative 0.1, 20 trials. QOMP runs exactly s iterations; QHTP-G uses the three-unchanged-supports stop.

- Measurement noise dominates oracle noise: quantum variants track their classical counterparts within about 0.02 support at most points (200 meas., 20 dB: OMP 0.866, QOMP 0.857-0.868). Exception: absolute eps 1e-2 at 30-40 dB loses 1-4 dB output SNR for QOMP and more for QHTP-G.
- Noise makes adaptive precision cheaper: QOMP relative eps 0.1, 200 meas.: 2.7e6 noiseless vs 2.3e5 / 4.8e5 / 8.1e5 / 1.4e6 at 10 / 20 / 30 / 40 dB, because the residual stays above the noise floor. The noiseless relative-mode costs were inflated by demanding ||r|| -> 0.
- QHTP-G's stagnation stop often fails with noise (300-iteration cap): up to about 150x QOMP's cost (200 meas., 20 dB, relative 0.1: 7.4e7 vs 4.8e5). Where it stops (absolute 1e-3, 11-21 iterations) QOMP is cheaper by 2.6x-5.3x. A noise-aware stop (residual near the noise level, or a small fixed iteration cap) was not tried; it would reduce QHTP-G's cost.
- Quality: parity, except 150 meas. at 40 dB where QHTP-G is ahead (support 0.956-0.978, SNR 43.9-44.9 dB, oracle 44.9) of QOMP (0.921-0.930, 40.7-42.3 dB) and classical OMP (0.949, 41.9 dB); at 150 meas., 20 dB QOMP is ahead (0.835 vs 0.775-0.791). Classical HTP/NIHT are poor with noise at 150 meas. (support 0.677 / 0.487 at 20 dB). Probably the same HTP fixed-point effect as in the noiseless case; not a quantum advantage.
- Not tested: colored or heavy-tailed noise, mismatched sparsity level s, unknown noise level, model mismatch.

### State-input regime (the setting where a quantum claim could make sense)

s = 10/20/40/80, n = 6 s, m = 700, 10 trials. Classical: tomography to relative error delta (n / delta^2 copies, constant 1, optimistic) then OMP or IMAT at SNR -20 log10(delta); plus n m s flops for OMP. Quantum: QOMP/QHTP-G/QIMAT with coherent access to |y>, model queries.

- Cheapest cost to reach support >= 0.9 / 0.95: classical copies 1.2e4-9.6e4 / 2.4e4-2.7e5; quantum queries 9.2e4-6.9e5 / 2.6e5-2.1e6 (best was QOMP almost everywhere, QHTP-G once). Tomography needs fewer copies than the quantum queries at all sizes (ratio 0.07-0.49). Quantum cost scales about linearly in s (slope 0.99-1.03), like the classical copy count.
- Break-even exchange rate (classical flops per quantum query, quantum ahead only if a query costs less): 4.3 -> 39 (tau 0.9) and 1.6 -> 13 (tau 0.95) for s from 10 to 80, slope about 1 in s. In the model flops scale with m and queries with sqrt(m), so the break-even should also grow with m (not simulated).
- Caveats: only four s values, m fixed, coarse delta grid (classical cost steps), optimistic copy bound for the classical side, no compressed tomography or dequantized classical algorithms, query vs flop units not comparable, hyper-parameters not retuned per s, QIMAT lam/beta from s = 40.
- Conclusion: no quantum advantage shown in samples; in total operations it depends on the exchange rate and only grows with problem size. The honest claim is a break-even analysis, not a speedup.
- **m varied (s = 20, m = 350..44800, n = round(2 s ln(m/s)), tau 0.9, 6 trials):** classical copies flat (4.6e4 -> 3.1e4, follows n ~ log m, jagged because of the delta grid); quantum queries grow with m (slope 0.36; best = QOMP at every m); classical flops slope 1.2. Break-even flops per query: 12, 7.5, 39, 22, 109, 173, 276, 430 (slope 0.84, jagged). copies/queries falls 0.71 -> 0.048: tomography beats the quantum algorithms in samples at every m and the gap widens. Break-even in total operations grows with m. Rough extrapolation (not a result): 1e3-1e4 at m ~ 1e6, 1e4-1e6 at m ~ 1e9.
- m_scaling caveats: one s, coarse delta and eps grids, no QRAM or state-loading cost, no fast classical operators, optimistic tomography copy bound, unit mismatch. Runs per m take seconds to minutes; the whole sweep needs ~10 minutes, so run it detached (`setsid nohup ...`) because the tool shell times out at 300 s.

### QIMAT (emulated; results in `results/imat*`)

IMAT in sparse-state form (`algorithms.imat`): `x_{k+1} = T_thr_k(x_k + lam * Phi^T r_k)`, `thr_k = thr_0 exp(-beta k)`, thr_0 = largest entry of the first update, support capped at s. lam = 0.5 and beta = 0.1 tuned on seeds 100-109 (noiseless, both measurement counts), evaluated on seeds 0-19. Quantum cost: sum over sweeps of sqrt(m * marked_k) / eps_eff,k (Grover, unknown number of marked entries) + norm estimates / eps_f (eps_f = 0.1).

- Classical IMAT (capped): support 1.000 at 200 meas., 0.944 at 150 (OMP 0.968, NIHT 0.828, HTP 0.835); 115-150 iterations.
- 200 meas., absolute eps 1e-3: QIMAT 0.997 / 7.8e6 queries vs QOMP 0.989 / 7.8e6 vs QHTP-G 1.000 / 1.2e7: QIMAT ties QOMP on cost, cheapest of the threshold family.
- 200 meas., relative eps 0.1: QIMAT 1.000 / 2.5e7 vs QOMP 0.986 / 2.7e6 vs QHTP-G 1.000 / 1.0e7: 3x-10x more than QOMP across the relative-mode grid (slow convergence, many sweeps).
- 150 meas.: QIMAT support lower than QOMP in every setting (0.785-0.914 vs 0.93-0.975), cheaper in some (rel eps 0.1: 3.7e5 vs 1.3e6) but dominated on the cost-quality frontier.
- No-stop QIMAT in relative mode: 1e11-1e13 queries. The stagnation stop (support of full size s unchanged for 5 iterations) sometimes stops on a wrong support.
- Noisy (20/40 dB): parity at 200 meas., worse at 150 meas.; cost lower at some points and higher at others.
- Caveats: cap at s uses known s (uncapped IMAT not tested); hyperparameters not retuned for noise or for each eps; value-estimation cost of marked entries (up to s/eps per sweep) and LCU cost of Phi x_k not counted (both favour QIMAT); a single problem family. With the cap, IMAT is essentially IHT with fixed step and a decaying-threshold growth schedule, so the IMAT-specific part is the schedule, similar to the "support growth" idea tested on QHTP.
- INPMAT / Q-INPMAT: not emulated. Own reasoning, unverified: x_0 + (I - Phi^+ Phi) s_k is dense in general, so no sparse classical description exists and the hybrid scheme does not apply directly.
- Cell-by-cell vs QOMP (24 settings, paired bootstrap): QIMAT cheaper in 13/24, support >= QOMP in 8/24, both in 3/24 (200 meas., fixed precision 1e-3: noiseless cost ratio 0.99 / support +0.008 [+0.004, +0.014]; noisy 20 dB 0.57 / +0.005 [-0.002, +0.014]; noisy 40 dB 0.94 / +0.003 [-0.004, +0.010]). Only one interval excludes 0, tiny gain; post-hoc selection of cells. Do not claim QIMAT beats QOMP.
- Novelty: no published quantum IMAT found in the limited search (see Literature search). QIMAT results do not beat QOMP overall.

### Perturbation bound (own derivation; a specialization of known results)

Proposition: for IHT with fixed step and inexact sweep, `||x* - x_{k+1}|| <= 2 delta_3s ||x* - x_k|| + 2 sqrt(1 + delta_2s) ||e|| + 2 sqrt(2s) ||g_k||_inf`. Corollaries: fixed precision gives a floor of order sqrt(s) eps ||y||; adaptive precision gives linear convergence if eps < (1 - 2 delta_3s) / (2 sqrt(2s (1 + delta_2s))).

- Proof: see `reports/draft.tex`. Key steps: x_{k+1} is the best s-term approximation of a_T with T = supp(x*) U supp(x_{k+1}); contraction via ||I - Phi_W^T Phi_W|| <= delta_3s with |W| <= 3s.
- Checks: the one-step inequality held on 4500 random steps with instance-specific constants (max lhs/rhs 0.57). Scaling vs emulation: floor slope 0.35 (bound at most 0.5), tolerated eps 0.4/0.3/0.2/0.2 for s = 10/20/40/80, slope -0.36 (bound -0.5). Coarse: four values of s, 8-12 trials, 6s measurements, far from delta_3s < 1/2.
- Limits: IHT with fixed step only (not NIHT's adaptive step, not HTP, not QOMP). The constant 2 delta_3s is weaker than the best known (sqrt(3) delta_3s, from memory, unchecked). The RIP condition does not hold in the experiments (200 x 700, s = 40), so the bound explains scaling, not numbers. **Literature check done:** it specializes Blumensath and Davies 2009 (arXiv:0805.0510, same proof structure; read) and Golbabaee and Davies (arXiv:1706.00092, Theorem 1 and Corollaries 1-2 on inexact gradient/projection oracles, fixed vs progressive fixed precision; read). Zhao et al. (Sci. China Math. 2022) give the better unit-step IHT condition delta_3s < 0.618 (from abstract). No novelty claim. No cost statement follows from it.
- Not done: bound for NIHT/HTP (HTP's least-squares step needs a different argument), a QOMP-style guarantee under the same oracle error, a lower bound on cost.

### Literature search (done with the connectors)

- Tools: alphaXiv (3 discover queries + paper reads), Consensus search, SciSpace search. Elicit failed (account without API access). Wiley not used.
- **No quantum IHT / NIHT / HTP / CGIHT / IMAT found.** Quantum sparse-recovery work found: QOMP (Bellante, Vanerio, Zanero, arXiv:2510.06925; authors verified from the PDF), quantum matching pursuit (Bellante and Zanero, PRA 105, 022414, 2022), QAOA inside matching pursuit (Chevalier, Roga, Takeoka, arXiv:2403.17399), quantum pathwise Lasso (Doriguello et al., Quantum 9, 1674, 2025; from the QOMP reference list), quantum Lasso-type work cited by QOMP, a photonic "quantum compressed sensing" protocol (Hu et al., arXiv:2605.15784: fewer measurements via quantum evolution, a different setting; read), and Sherbert et al. 2022 (tensor-network quantum protocol; abstract only).
- Classical inexact thresholding: Golbabaee and Davies (arXiv:1706.00092); zeroth-order hard thresholding (Yuan et al., ICLR 2024, arXiv:2605.18035, RSC/RSS setting; read the main theorem only); HTP (Foucart 2011) and iteration count (Bouchot et al. 2016).
- This is an absence in a limited search. A real novelty claim needs a deeper search (e.g. Google Scholar, quant-ph listings), and the QOMP authors' PhD thesis (Bellante 2024) and Vanerio's MSc thesis (2022) were not checked for IHT-type quantum variants.
- Citation details not verified: volume and pages for Foucart 2011, Bouchot et al. 2016 and Sherbert et al. 2022; coauthor lists are truncated to "et al." where I only saw the first author. Blumensath-Davies NIHT (2010) title is from memory (year confirmed via a citing abstract); IMAT original is Marvasti et al., EURASIP J. Adv. Signal Process. 2012 (from the INPMAT reference list).
- INPMAT title: the PDF prints "Iterative Null-space Projection Method of Adaptive Thresholding..." (v2), the abstract says "with Adaptive Thresholding"; the bibliography uses the printed title.

### Correction of an earlier statement

The first comparison charged the `relative` mode with a fixed eps_i per sweep, which understated its cost, and I called `relative` "optimistic" for that reason. With per-sweep effective precision the accounting is consistent: `relative` is an adaptive-precision operating point, legitimate for an oracle whose error scales with ||y|| (QOMP's separate overlaps with y and with Phi x), and it is not optimistic once charged honestly. The earlier "about 30x cheaper" figure for QOMP at eps 1e-2 absolute is unchanged (1.1e6 vs 3.4e7); earlier relative-mode cost numbers are superseded.

### Omissions in the comparison

- QOMP's coefficient-estimation stage (its Sec. VIII) is not counted; the emulated QOMP returns exact least-squares coefficients on the selected support. All "debiased SNR" figures use exact least squares for every algorithm.
- QNIHT's LCU overhead for preparing Phi x_k is not counted. The two omissions bias in opposite directions, so the net bias is unknown.
- QHTP-G cost uses the same per-iteration form as QOMP, (top/eps_eff + 3/eps_f) * (1 + sqrt|S|) / gamma with top = sqrt(m*s); the factor 3 for three norm estimates is my choice.
- The emulated QOMP is my reading of the algorithm, not the authors' code. Query formula from the per-iteration counts on page 6 of arXiv:2510.06925: (sqrt(m)/eps_i + 1/eps_f) / gamma queries to the target state and times sqrt(k) for the dictionary, gamma = sigma_min of the selected sub-dictionary.
- Grover top-s with unknown number of marked items is assumed to cost sqrt(m*s); not implemented in Qiskit for this use.

## What is not verified (be careful)

- **Formulas from memory.** The NIHT step size and backtracking rule follow Blumensath and Davies (2010) as remembered; the original paper was not opened. The IMAT iteration `x_{k+1} = Thr_{tau_k}(x_k + lambda * Phi^T (y - Phi x_k))` with exponentially decaying threshold is also from memory. The INPMAT paper (arXiv:1610.00287) confirms only "one update step followed by thresholding with a value shrinking exponentially".
- **CGIHT.** Description and the claim that it needs fewer iterations are from memory. No citation was verified. `draft.tex` marks it "citation to be added".
- **arXiv:1802.04907** (low-precision NIHT, called QNIHT there) was seen only as a search snippet. It is about quantization, not quantum computing. Whether its error analysis transfers is a guess.
- **QOMP paper (arXiv:2510.06925).** Read: abstract, introduction, problem definitions, algorithm description, Theorems 31-33 (pages 1-6, 12, 17-20 of the PDF). Not read: hardness proof, recovery guarantees, tomography section, appendices.
- **Denoising letter (arXiv:2312.15411)** read in full; **INPMAT** read in full.
- "No quantum IMAT/NIHT/CGIHT exists" means none was found with the alphaXiv and web searches run in this session, not that none exists.
- The first `qomp` search hit a different algorithm with the same name (quasi-OMP, arXiv:2007.09534). Beware when searching.

## Modelling caveats

- The emulator makes the residual, Phi g_Gamma and Phi (x_new - x) exact. On a quantum computer these would be prepared as states.
- Backtracking and the stopping rule use noisy norm estimates (relative error eps_f).
- Selection of the top-s uses the noisy sweep directly; the values written into x are the same noisy estimates, not a second estimation round.
- `relative` mode (error proportional to the residual norm) is optimistic; `absolute` is conservative. Which is realistic depends on the oracle normalization. Treat the relative-mode result as a property of the model.
- `results/cost_model.csv` charges the adaptive-precision QNIHT run to ||r|| <= 1e-8 ||y|| (sum of 1/eps_eff over sweeps), so its ratio is near 0 (no advantage). Rows for larger sizes reuse the sweep statistics of the small problem and are not scaling evidence. With FFT-type Phi, classical sweeps cost far less than n_meas * m, so any advantage must come from quantum-state inputs or QRAM access.
- Qiskit demonstrators: the Grover phase oracle is a diagonal gate built from a classical array (not an efficient circuit). The swap test needs about 1/eps^2 shots; amplitude estimation (1/eps) is not implemented.

## Environment notes

- Tested: Python 3.12, numpy 2.5.4, qiskit 2.6.2, qiskit-aer 0.18.4, matplotlib, pytest 9.
- Qiskit 2.x deprecates `qiskit.circuit.library.Diagonal`; the code uses `DiagonalGate`.
- `pytest.ini` sets `pythonpath = codes`; run `pytest` from the project root.
- The sandbox shell is `sh`: no `time`, no brace expansion.
- pdflatex and latexmk were available when the report was built.

## Suggested next steps

1. Check the QOMP paper's oracle (Eqs. 24-25, normalization of ||s|| and ||phi||) to confirm that its error really scales with ||y|| and ||phi||, which the adaptive-precision accounting relies on.
2. Look for a regime where the NIHT/HTP family can beat QOMP: sweep the conditioning of the dictionary (gamma), larger s, correlated or coherent dictionaries. Everything needed is in `compare_qomp.py`.
3. Extend the state-input analysis: vary m, retune per s, add compressed tomography and a dequantized baseline, a finer delta grid. QIMAT follow-ups: uncapped variant, retune lam and beta per eps and per noise level, adaptive stopping, an IMAT for random-sampling (FFT) operators where the QFT makes the sweep cheap; then Q-INPMAT if a hybrid form exists. Cheaper projection for QHTP (QOMP-style incremental projection, or least squares only on the change in support); multi-atom selection for QOMP; coarse-then-fine candidate search for large m (check it against QOMP's max-finding guarantees first).
4. Add a fair classical baseline for observation 8 (HTP with random perturbation).
5. Extend the perturbation bound to NIHT and HTP (the classical inexact-IHT references are now in the bibliography). A deeper novelty search for quantum thresholding methods is needed before any claim. Noise-aware stopping rule for QHTP (residual near the noise level or a small iteration cap), unknown noise level or sparsity, and a measurement-rate sweep.
6. Read the NIHT, HTP, CGIHT and low-precision-IHT papers, verify the formulas and fix the citations in `draft.tex`. HTP (Foucart) is cited nowhere yet.
7. Decide what the paper's claim is. At present: a robustness and cost study in emulation showing that QNIHT needs the QOMP-style projection to match QOMP's quality, and then is not cheaper.
