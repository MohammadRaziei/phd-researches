# Work log

What was done, in order, with the reason for each step, what was found, and what was corrected later. Numbers refer to the stored outputs in `../results/`; the experiment IDs (E01 to E13) are the ones in the README.

## 0. Starting question

Targets in space are sparse (K of about 4 to 10). With a phased array or a RIS, how can that be used for DOA estimation and beamforming? Later questions refined this into: which recovery algorithm (IMAT family, FISTA, OMP, SBL, ANM) is useful when K and the noise level are unknown at about 10 dB SNR.

## 1. Framing (discussion, no code)

- **DOA as sparse recovery.** Fine angle grid of G points, `y = Phi x + n`, x has K non-zeros. Solvers: l1/LASSO, OMP/CoSaMP, SBL, and off-grid methods (ANM, NOMP). Benefits: single snapshot, coherent sources, super-resolution, fewer measurements (about K log(G/K)).
- **RIS.** Measurement matrix is `Phi_RIS * Psi` with `T` designed phase patterns; mutual coherence of that matrix matters, not of the array alone. Grid neighbours are always coherent (physics), so the useful coherence is between well-separated angles.
- **Where the recovery algorithm sits:** `y -> [recovery] -> (K_hat, theta_hat, powers, sigma_hat) -> beamformer`. For beamforming, the estimate enters the LCMV/MVDR constraint matrix, the reconstructed covariance, or the RIS phases `phi_n = -angle(c_hat_n)`.
- **"Genie" algorithm.** An algorithm that returns the exact support instantly still leaves noise-limited amplitude error `sigma^2 tr((A_S^H A_S)^-1)` and the grid error; zero error is not attainable. The sensible reference is the CRB / oracle least squares.
- **Support vs signal.** The target is `x` (or the channel `c = Psi x`), not the support; support is only a tool. For RIS phase configuration only `c_hat` is needed.
- **Grid vs gridless.** The grid linearises the problem. Gridless methods (ANM, Hankel, NOMP) need more structure or compute. IMAT itself is on-grid.

## 2. Literature scan (web search, limited)

Done with a handful of searches, not a systematic review.

- **IMAT** (Marvasti et al., Sharif): iterative thresholding with an exponentially decreasing threshold, used for missing-sample recovery, OFDM channel estimation, and DOA. Found: Zamani, Zayyani, Marvasti (IEEE Commun. Lett. 2016) combine IMAT with a steepest-descent angle update ("dictionary learning") and a one-bit extension. No IMAT-on-RIS paper was found in this search (this does not prove none exists).
- **Sparse recovery on RIS** (OMP, SOMP, SBL, off-grid SBL, ANM, turbo/AMP-type Bayesian, unrolled ISTA networks for near-field) is heavily studied; so "RIS + sparse recovery" is not a gap by itself.
- **Unknown K or sigma:** MCHTP (joint sparsity-order estimation), ADORE/ECME (tuning-free thresholding), SAMP-style stopping, median-based noise estimators; NOMP uses a CFAR stopping rule that needs a noise-variance estimate.
- **Beamforming after DOA:** interference-plus-noise covariance reconstruction (Gu et al.); self-nulling when the desired signal is in the training data.
- Verified references are in `../paper/references.bib`.

## 3. Experiments

### E01 DL-IMAT baseline (legacy `dl_imat_doa.py`)
Reimplemented IMAT, OMP and a DL-IMAT variant (IMAT, then angle update, repeated 20 times) on the Zamani scenario (M = 25, K = 3, 2-degree grid, one snapshot).
Finding: IMAT on the grid cannot beat the grid-snap floor (0.55 deg); the angle update does (median error 0.07 deg at 20 dB). My first version of the update gave no gain because IMAT spreads a target over two adjacent atoms and I moved only one; re-fitting the amplitudes by least squares on the active atoms fixed it. IMAT with fixed thresholds fails at 5 dB or below (RMSE 16 deg).

### E02 Which refinement solver? (`refine_compare.py`)
IMAT once for the support, then: diagonal pseudo-Newton (what E01 used), joint Gauss-Newton (variable projection), Levenberg-Marquardt, BFGS.
Finding: GN, LM and BFGS give the same answer to three decimals; GN is cheapest (about 4 iterations, 0.3 ms). Diagonal pseudo-Newton is similar in accuracy here (targets far apart) but needs 20 iterations. Old DL-IMAT (20 IMAT runs) is about 45 to 65 times slower than GN and equal or less accurate (20 dB: 0.25 vs 0.16 deg).
Correction: an earlier table showed DL-IMAT with a worse RMSE at 10 dB; that came from about 1 % of runs with a wrong support combined with my 20-degree penalty for a missing target. On runs with a correct support the 10 dB RMSE is about 0.47 deg.

### E03 IMAT vs OMP supports with the same GN (`support_compare.py`)
Finding: identical after refinement from 15 dB up; OMP finds the support more often at 5 dB or below.
**Flaw, found later:** IMAT's peaks were selected with the true K (top-K local maxima), which defeats the purpose. The result is kept for history only.

### E04 First K-free attempt (`kfree_compare.py`)
sigma estimated from the median of `|A^H y|`; stop when the on-grid residual matches the noise.
Finding: fails. The median is contaminated by the sidelobes of the targets, so sigma_hat is 1.4x too large at 0 dB and 5.2x at 20 dB, which stops too early. With the true sigma it also fails at 15 to 20 dB because the on-grid residual includes grid-mismatch energy and the rule keeps adding atoms (mean K_hat up to 7.5).

### E05 Test after refinement (`kfree_v2.py`)
Refine for k = 1..kmax and apply the stopping rule to the refined residual (NOMP-style). With the true sigma, success at 20 dB goes from 0 % to 99 %. A BIC rule without sigma over-estimates K (success 37 to 60 %).

### E06 Extended BIC (`kfree_v3.py`)
Added the search penalty `2 gamma ln C(G,k)` (selection bias: each atom is the best of G grid points). At 10 dB success goes from about 50 % to about 92 % (gamma = 1), against 99 % with sigma known.

### E07 Validation and small-sample correction (`e07_*.py`)
Re-ran with a new seed and four other configurations (M = 16, 32; K = 5; coarse grid; 8-degree pair). EBIC (gamma = 1) failed for M = 16 (K_hat 4 to 4.5). Two small-sample fixes were compared on configurations A to E: V1 (variance with degrees-of-freedom correction) and V2 (AICc-type penalty plus the search penalty). V1 under-detects at 5 dB (mean K_hat 1.8 to 2.7); V2 does not. Chose V2. Config F (M = 20, K = 4, new seed) was held out: V2 gives 98 % / 98 % at 10 and 15 dB, equal to the sigma-known rule.

### E08 Close targets (`e08_close_targets.py`)
Pair at 40 deg with separation 8, 6, 5, 4, 3 deg plus one far target. The pipeline separates a 3-degree pair (half the Rayleigh limit, 2/M in sin-theta) in 94 % / 88 % (IMAT / OMP, K known) at 15 dB.

### E09 and E10: is IMAT better than OMP under V2?
With gamma = 1, IMAT-seq beat OMP-seq by 4 to 9 points in several cells (OMP picks slightly more spurious atoms: mean K_hat about 3.04 to 3.08 vs 2.99 to 3.02 for IMAT).
- E09 tested the hypothesis "IMAT has a shorter candidate list": false, IMAT produced the maximum of 12 candidates in every run of all six cells; capping both lists at 4, 6, 8 or 12 changed nothing.
- E10 swept gamma separately: with gamma around 1.5 to 2 the gap closes (best-gamma success within 3 points in every cell). So the edge was a calibration difference. A larger gamma (3) merges close pairs and under-detects, so a single best gamma does not exist; 1.5 is a compromise.

### E11 Compressive RIS (`e11_ris_compressive.py`)
N = 64, T = 24 / 32 / 48 random unit-modulus phase patterns, K = 4 / 7 / 10 random angles (at least 8 degrees apart) redrawn each trial, 10 and 15 dB per measurement.
Finding: works for T/K of about 6 or more (85 to 100 %); degrades below about 5; fails below about 3.5. Order selection is not the bottleneck (V2 tracks the K-known and sigma-known results); identifiability is. OMP is as good or better than IMAT, and candidate generation is about 3.4 times cheaper.
**Correction:** I had suggested IMAT with FFT could be cheaper than OMP for large RIS. For K of 4 to 10 that is wrong: OMP needs about K iterations with one matrix-vector product, IMAT needs about 85 with two.

### E12 IMAT tuning (`e12_imat_tuning.py`)
IMAT with 85 iterations was under-converged. With 400 iterations and alpha = 0.01 it reaches OMP's level in two of three hard cells (80 vs 80, 95 vs 87) and stays below in the third (82 vs 93); 60 runs per cell, standard error about 5 points.

### E13 Beamforming-level evaluation (`e13_beamforming_eval.py`)
- RIS phase alignment from the reconstructed channel: 98 to 99.6 % of the ideal gain for T = 48; random phases give about 2 %. 2-bit quantisation costs about 0.9 dB; snapping angles to the 1-degree grid costs 0.2 to 0.3 dB.
- Array LCMV: negligible loss for well-separated targets.
- **Flaw in the 4-degree-pair case:** the true angles (40 and 44 deg) lie on the 2-degree grid, so "on-grid" is a genie there, and the output-SNR ratio can exceed 100 % because the genie LCMV is ill conditioned. Not a meaningful loss measure.

## 4. Mistakes and corrections (summary)

| Where | What was wrong | Fix |
|---|---|---|
| Discussion | Suggested "IMAT + continuous refinement" as an open gap | Already done by Zamani et al. 2016 (steepest descent); not claimed as new |
| E03 | IMAT was given K through top-K peak picking | Redone K-free (E05 onward) |
| E04 | Median sigma estimate | Replaced by information criteria on the refined residual |
| Discussion | "Only active atoms move" was stated as a difference from NOMP | The gradient is zero for inactive atoms anyway, so DL-IMAT also moves only active atoms |
| Discussion | IMAT with FFT cheaper than OMP for large RIS | False for small K; measured 3.4x slower (E11) |
| E01/E02 | 10 dB RMSE looked worse for DL-IMAT | Dominated by about 1 % failures and my 20-degree penalty |
| E09 | IMAT edge explained by shorter candidate list | Tested and rejected; calibration of gamma explains it (E10) |
| E13 | 4-degree-pair LCMV result | Flagged as not meaningful (on-grid truth, ill-conditioned genie) |

## 5. Choices made after seeing data (selection risk)

- `gamma = 1` first, then `gamma = 1.5` (E10); the sweep and the "best gamma" were evaluated on the same data.
- V2 chosen over V1 and EBIC on configurations A to E; F is the only out-of-sample array check; RIS used `gamma = 1.5` without re-tuning.
- The constant 2.5 in the discrepancy rule and kmax = K + 5 were fixed by hand and not tuned.

## 6. Open items

- Systematic literature review (NOMP variants, SBL/ANM for RIS) before any novelty claim.
- Beamforming-level evaluation in the compressive regime below T/K of 5; cost of the T measurement slots versus the gain.
- Close targets in the RIS experiments (all RIS runs used at least 8 degrees).
- Multi-snapshot data, non-ULA geometries, 1-2 bit RIS phases in the measurement model, designed (not random) phase patterns.
- CRB comparison (not computed anywhere).
- Where IMAT could still help: very low SNR with proper tuning, large K, missing-data settings (untested).

## 7. After the first delivery

- The paper lacked the starting story, the formulas of the *problem* (as opposed to the method), and a classification of solution families (on-grid, grid plus correction, gridless, and so on). Added as Sections 1 to 3 of `paper/main.tex` (a classification table of eight families) and as `docs/BACKGROUND_FA.md`. Family names without a citation come from general knowledge and were not checked in this project.
- The citation that supported the "order K log(G/K) measurements" statement was moved to the compressive-sensing tutorial; the DOA paper is cited only for sparse-reconstruction DOA estimators.
- Added eight figures in `paper/figures/` (TikZ and pgfplots): problem setup for the array and the RIS, the estimate-to-beamformer chain, sparse representation with grid mismatch, the Rayleigh limit (computed from the Dirichlet kernel for M = 25), the family tree of solutions, the pipeline, and two result plots (close targets, compressive RIS). The two result plots use values copied from Tables 4 and 6 of the paper, not new runs.
