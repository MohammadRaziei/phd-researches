# Experiments (2026-11-30, all in codes/)

Common setup: N=500, normalized Laplacian `L = I - D^-1/2 A D^-1/2`, `U` = eigenvectors, mask `M` Bernoulli(p) with p=0.5 unless noted, IMATGI iteration `f <- (I-lam*M) U T(U^T f) + lam*y`, lam=1, threshold `tau_k = T0*exp(-decay*k)`, `T0 = max|U^T y|/p`.
Signals: K-sparse in GFT, random support uniform over all frequencies, magnitudes U[0.5,1.5], random signs, noise-free. Success = SNR > 30 dB.
Single run per script, one seed, code not independently reviewed.

## 1. Leakage non-uniformity (`codes/leak.py`)
Leakage variance of coefficient j: `Var_j = p(1-p) * sum_t U_tj^2 x_t^2` (checked by Monte Carlo on random geometric: corr 0.9998, ratio 1.0).
Off-support, K=20, 200 signals:

| graph | IPR*N | max Var / mean Var | p95/median |
|---|---|---|---|
| DCT | 1.50 | 1.20 | 1.07 |
| Ring | 1.50 | 1.18 | 1.07 |
| Grid 25x20 | 2.06 | 1.32 | 1.16 |
| Erdos-Renyi | 2.98 | 1.32 | 1.16 |
| Watts-Strogatz | 4.01 | 1.64 | 1.23 |
| Random geometric | 21.94 | 7.37 | 1.60 |
| Barabasi-Albert | 6.23 | 2.24 | 1.44 |

For DFT, `|U_tj|^2 = 1/N` gives uniform leakage (the white-noise picture in classical IMAT). On graphs the non-uniformity is mild except random geometric (and moderate BA).

## 2. Global vs coherence-weighted threshold (`codes/imat_adapt.py`)
Weights `w_j = sqrt(v_j/mean v)`, `v_j = sum_t U_tj^2 ref_t^2`, clipped to [0.5, 3]; ref = current iterate ("iter") or true signal ("oracle"). Decay tuned per cell from {0.03, 0.06, 0.1, 0.2}, 150 iterations, 20 trials.
- Erdos-Renyi, Barabasi-Albert, K=10..40: all methods succeed (rate 1.00). No difference.
- Random geometric, success rate global / iter / oracle: K=10: 0.95/0.95/0.80, K=20: 0.75/0.75/0.70, K=30: 0.55/0.50/0.55, K=40: 0.55/0.40/0.50.
- **Conclusion: this weighting did not help, even with oracle weights.** Failures are not a threshold problem. Only one heuristic weighting tried.

## 3. Diagnosis and non-uniform sampling (`codes/diag.py`, `codes/coh.py`)
Random geometric, K=30, p=0.5, 100 trials, decay 0.05, 300 iterations, uniform sampling: success 0.69.
- `sigma_min(M U_S)` (S = true support): quartile success 0.04 / 0.80 / 0.92 / 1.00. 14 cases with `sigma_min < 0.05` (unidentifiable), 0 recovered. 17 other failures with `sigma_min >= 0.05` (algorithmic, not informational; not yet studied).
- Barabasi-Albert: success 1.00, no failures.
- Non-uniform vertex sampling `p_t ∝ (1-mix)/N + mix*mu_t^2/sum(mu^2)`, `mu_t^2 = max_j U_tj^2`, same expected number of samples (250): success 0.68 (mix 0) -> 1.00 (mix 0.5) -> 1.00 (mix 1.0) on random geometric; BA 1.00 throughout. Median `sigma_min` barely changes (0.49 -> 0.47): the weighting removes the bad tail.
- Coherence quantities (10 graphs per type, single DCT): uniform `N*max U^2` vs weighted `sum_t max_j U^2`: DCT 2.0/2.0, ER 21.0/10.5, WS 69.1/17.0, BA 152.9/21.5, RGG 325.4/51.3 (ratios 1, 2, 4, 7, 6). From memory of CS theory (not verified here) these control the sample count for uniform vs weighted sampling.
- Caveat: BA has a large ratio but no failures at K=30 (worst-case quantity; matters only if the support hits localized eigenvectors).

## Limits of all of the above
One graph model for the sampling result (RGG, r=0.09, N=500), one K and p, noise-free, weighting needs full eigendecomposition and applies only when vertices to sample can be chosen (not for imposed missing data).

## 4. Phase-transition study, baselines, algorithm independence (2026-12-01; `codes/phase.py`, `codes/analyze.py`, output in `codes/phase_summary.txt`)
Setup: N=500, 60 independent graphs per family (graph, support, signal redrawn per trial; masks of all schemes share the same uniform random vector, so comparisons are paired), IMATGI with decay 0.05, 300 iterations, success = SNR>30 dB, Wilson 95% intervals (half-widths ~0.03-0.12). Four schemes at equal expected budget (realized samples ~200 of 500 at p=0.4 for all): uniform, degree-proportional, coherence mix eta=0.5 (`coh0.5`), eta=1.0 (`coh1.0`). Support uniform over all frequencies unless stated. Note: leverage-score sampling for the full orthonormal basis is uniform (every row of U has unit norm), so "uniform" is also the leverage baseline.
Machine: 1 core. Raw per-trial data (`phase_raw.json`, 1.4 MB) is not in the zip; to regenerate ( `phase.py` in chunks: `python3 phase.py 15 OFFSET rawX.json`, four chunks, then merge).

**Random geometric (K=30), success: uniform / degree / coh0.5 / coh1.0**
- p=0.30: 0.33 / 0.27 / 0.68 / 0.52; p=0.40: 0.43 / 0.43 / 0.98 / 1.00; p=0.50: 0.68 / 0.65 / 1.00 / 1.00; p=0.60: 0.78 / 0.75 / 1.00 / 1.00; p<=0.2: ~0 for all.
- Identifiable fraction (sigma_min>0.05), uniform vs coh1.0: p=0.15: 0.38 vs 0.95; p=0.30: 0.68 vs 1.00; p=0.60: 0.93 vs 1.00.
- Versus K at p=0.4: coh0.5 clearly better up to K=40 (0.92 vs 0.47), but K=50 all weak (0.60 / 0.38 / 0.33 for coh0.5 / coh1.0 / uniform).

**Other graphs (BA, ER, WS):** no gain from weighting; everything ~1.00 once p>=0.4. Small costs where weighting concentrates samples: BA K=50: uniform 1.00, coh0.5 0.97, coh1.0 0.90, degree 0.80; ER K=50: 0.98 / 0.98 / 0.92 (uniform / coh0.5 / coh1.0). BA at p=0.3: degree 0.75 vs ~0.95-0.97 others.

**Support only in the lowest 20% frequencies (K=30, p=0.4):** uniform already 1.00 on all four graph families (degree 0.92 on RGG). The effect vanishes when the support avoids high-frequency localized eigenvectors.

**Algorithm independence (RGG, K=30, p=0.4; OMP and IHT are given K, IMATGI is not):** IMATGI 0.43 -> 0.98 / 1.00; OMP 0.53 -> 0.92 / 0.92; IHT 0.40 -> 0.88 / 0.88 (uniform -> coh0.5 / coh1.0). The gain is not specific to IMAT.

**Reading:** the benefit is real and seed-robust on this random geometric family, beats uniform and degree-proportional sampling, is algorithm-independent, but is confined to graphs with strongly localized eigenvectors *and* supports that include them; elsewhere it is neutral or slightly harmful at large K (mixing eta=0.5 is the safer choice). At p=0.4 weighted sampling reaches ~0.98 where uniform has 0.43; uniform has 0.78 even at p=0.6, i.e. at least about one third fewer samples for similar success (the uniform 0.98 point was not measured).
Not done: designed sampling-set selection baselines (Anis, Chen), other random-geometric radii/N, noise, real data, theory, cause of large local coherence (suspect low-degree vertices; not checked).

## 5. Cause of high local coherence, cheap alternative, radius sweep (2026-12-01; `codes/cause.py structure|alt|radius`)
- **Structure (30 RGG, r=0.09):** Spearman(mu_t^2, degree) = -0.32, clustering 0.22, distance to border -0.38. Top-5% coherence vertices have mean degree 11.1 vs 11.8 overall, so low degree is NOT the cause (my earlier guess was wrong). The 10 most localized eigenvectors are mid-spectrum (mean eigenvalue 1.12 of [0,2]) and peak slightly nearer the border (0.11 vs 0.17).
- **Inverse-degree sampling (60 RGG, K=30; schemes uniform / coh0.5 / invdeg0.5 / invdeg1.0):** p=0.3: 0.33 / 0.63 / 0.32 / 0.32; p=0.4: 0.52 / 0.98 / 0.57 / 0.47; p=0.5: 0.68 / 1.00 / 0.70 / 0.70. A simple degree rule gives no gain; coherence weighting still does.
- **Radius sweep (N=500, K=30, p=0.4, 40 connected graphs per radius), success uniform / coh0.5, mean degree, IPR*N, coherence ratio:** r=0.07: 0.40/0.88, 7.2, 28.3, 4.1; r=0.09: 0.45/0.97, 11.7, 18.3, 6.1; r=0.12: 0.62/1.00, 20.3, 13.6, 8.1; r=0.15: 0.62/1.00, 30.9, 11.2, 10.3; r=0.20: 0.88/1.00, 52.6, 9.3, 10.7.
- **Reading:** the benefit exists at every radius tried (largest on sparse graphs, +0.48 at r=0.07, +0.12 at r=0.20). The coherence ratio of section 3 increases with r while the benefit decreases, so that ratio is NOT a reliable predictor of the benefit; IPR*N tracks it only roughly (non-monotone between r=0.07 and 0.09). Which structural property makes some vertices high-coherence is still unexplained (weak border effect only).
- Random draws differ from section 4, hence small differences (uniform 0.45 vs 0.43 at r=0.09).

## 6. Numerical check of the identifiability bounds (2026-12-01; `codes/theory_check.py`; theory in `notes/theory.md`)
- Toy twin-leaf graph (K=5, 20,000 masks): P[rank-deficient] = 0.492 / 0.248 / 0.094 vs lower bound (1-p)^2 = 0.49 / 0.25 / 0.09 at p = 0.3 / 0.5 / 0.7 (tight). Chernoff upper bound there > 1 (vacuous).
- RGG r=0.09, K=30, p=0.4, 60 graphs: exponent b = min_t p_t/||u_t||²: median 0.94 (uniform) vs 1.88 (coh0.5); b larger under weighting in 93% of graphs (median ratio 2.18); AUC for identifiability 0.94 (11 non-identifiable of 120). Identifiable 0.82 -> 1.00, IMATGI success 0.55 -> 0.97.
- Worst-case sample counts at K=30, eps=0.05: uniform 62,447, weighted 9,845 (N=500): vacuous.

## 7. Why does IMATGI fail on identifiable instances? (2026-12-02; `codes/fail.py`, `codes/fail2.py`)
RGG r=0.09, N=500, K=30, p=0.4, uniform sampling. Both runs are exploratory (50-60 instances).
- **Threshold clock is NOT the cause** (`fail.py`, 50 instances): decays 0.05/0.02/0.01/0.005 with iterations 300/750/1500/3000 give identical success (0.62 each); 0 of 19 default failures fixed by a slower schedule; instances with sigma_min in [0.15,0.30) fail at both 300 and 3000 iterations although the predicted iterations on the support (rate 1 - sigma_min^2) are only ~55. The linear rate on the support is e_{k+1} = (I - U_S^T M U_S) e_k, i.e. contraction 1 - sigma_min^2.
- **Failures are shared by other algorithms** (`fail2.py`, 60 instances, identifiable 48): imat / omp / iht / bp success among identifiable 0.65 / 0.73 / 0.58 / 0.73. Paired IMATGI vs BP among identifiable: BP ok & IMATGI fails 4; IMATGI ok & BP fails 0; both fail 13; both ok 31. So at most ~4/48 (8%) of identifiable instances are IMATGI-specific losses; ~27% are hard for everyone.
- **Predictor:** corr = max over off-support atoms j of ||P_{span(A_S)} a_j|| / ||a_j|| (A = observed rows of U): lowest tertile [0.46, 0.59]: all four algorithms succeed 16/16; middle [0.59, 0.99]: imat 0.69, omp 0.88, iht 0.62, bp 0.88; highest [0.99, 1.00]: imat 0.25, omp 0.31, iht 0.12, bp 0.31 (16 instances per tertile). Needs the true support S, so it is a diagnostic, not a design tool.
- The Exact Recovery Condition (max_j ||A_S^+ a_j||_1 < 1) held in 0 of 60 instances (too pessimistic here), so it does not discriminate.
- Not explained: why some off-support atoms are nearly in the span of the observed support columns (suspect nearly degenerate localized eigenvectors on the same vertices; not tested).
- Consequence: headroom for improving IMATGI itself on this problem is small; the remaining failures are near-ambiguity of the sampled problem.

## 8. Coherence estimation without eigendecomposition via KPM (2026-12-02; `codes/kpm.py`; exploratory, 30 graphs)
Idea: a localized eigenvector shows up as a tall peak of the local density of states (LDOS) at its vertices. LDOS rho_t(theta) comes from Chebyshev moments m_n(t) = [T_n(L - I)]_tt (sparse recursion, Jackson kernel); estimator W_t = largest Jackson-smoothed LDOS mass in a sliding window (width c*pi/M).
- Agreement with exact mu_t^2 = max_j U_tj^2 (30 RGG, N=500, r=0.09): M=100: Spearman 0.44 (window 1) / 0.42 (window 2), top-5% overlap 0.40 / 0.39; M=300: Spearman 0.65 / 0.63, top-5% overlap 0.44 / 0.44.
- Downstream IMATGI success (K=30, p=0.4, mix eta=0.5, same graphs/supports/masks): uniform 0.53; exact-coherence 0.97; KPM M=100 0.73; KPM M=300 0.90. So M=300 recovers most of the gain (with 30 graphs the uncertainty is about +-0.1), M=100 only part.
- Caveats: N=500 only; my implementation builds the full N x N Chebyshev matrices (cost M*nnz*N, quadratic in N, not cubic) to read the diagonal, which is NOT yet a scalable method; a scalable version needs per-vertex local recursion (Chebyshev degree M touches only the M-hop ball) or probing. Window width and M were set by hand (two values tried). Ranking agreement is only moderate (top-5% overlap 0.44) yet downstream gain is large, so the estimate may only need to be roughly right: untested why.
- Next: more graphs and M (200, 500), local-ball implementation, larger N (2000-5000) timing vs eigh, other graph families, compare with cheaper proxies (e.g. diag of A^k, return probabilities).

## 9. Why does weighting work? Counting poorly observed eigenvectors (2026-12-05; `codes/ell2_sim3.py`, `codes/ell2_sim2b.py`; outputs `codes/ell2_mechanism_results.txt`, `codes/ell2_hit_model_results.txt`)
RGG N=500, r=0.09, p=0.4. o_j = ||M u_j||^2 = observed energy of eigenvector j.
- **Fact:** under uniform sampling E[o_j] = p for every j (since sum_t U_tj^2 = 1), so a max-min design on E[o_j] is degenerate (uniform is already optimal). My earlier suggestion of an LP max-min on E[o_j] was wrong for this reason. What differs is Var(o_j) = sum_t p_t(1-p_t) U_tj^4 (inverse participation ratio) and, above all, the lower tail.
- **Counts per mask (60 graphs x 20 Bernoulli masks):** #{o_j<0.05} / #{o_j<0.1} / #{o_j<0.2}: uniform 5.41 / 6.90 / 10.61, min_j o_j 0.002; coh mu^2 eta=0.5 0.02 / 0.08 / 1.33, min_j o_j 0.184; coh sum_j U^4 eta=1 0.00 / 0.00 / 2.73, 0.189. min_j E[o_j] FALLS under weighting (0.40 -> 0.32 / 0.27): weighting trades mean for a thinner lower tail.
- **Support-hit model** (heuristic): P[success] ~ C(N-b,K)/C(N,K) ~ (1-b/N)^K, b = #{o_j<tau}. 110 graphs x 8 uniform fixed-size masks (m=200), observed success 0.51; predicted 0.72 / 0.65 / 0.59 / 0.52 for tau = 0.05 / 0.1 / 0.15 / 0.2 (mean b = 5.6 / 7.1 / 8.8 / 10.8). Agreement at tau=0.2 is post hoc (tau is free): consistency, not validation. Weighted: b(0.2)=1.33 -> predicted ~0.92, measured 0.98.
- **Remark (variance):** sum_j Var(normalized o_j) = sum_t (1/p_t - 1) ipr_t is minimized by p_t ~ sqrt(ipr_t). Empirically sqrt(ipr) is WORSE than ipr (0.90 vs 1.00), so the lower tail, not the variance, matters.

## 10. Estimators of the weights: l2 score, sharpness, resolution (2026-12-05; `codes/ell2_sim1.py`, `ell2_sim1b.py`, `ell2_sim1c.py`; outputs `ell2_estimators_results.txt`, `ell2_sharpness_results.txt`, `ell2_K50_lanczos_results.txt`)
Protocol as in section 4 (RGG N=500, K=30, p=0.4, Bernoulli, IMATGI, paired masks); own seeds (`10_000+i`), so uniform is 0.63 here (120 graphs) vs 0.43/0.57 in earlier runs.
- **l2 score** w_t = sum_{n>=1} g_n^2 m1_n(t) m2_n(t) (two independent probe sets; Parseval: ~ integral of (smoothed LDOS - mean)^2 ~ ipr_t when kernels do not overlap). Accumulated during the recursion: O(S N) memory instead of O(R N), no moment table. S=50: 0.90 (same as the stored-moment window estimator, 0.90); S=100: 0.92; sqrt of the score: 0.84 (worse). Exact sum_j U^4: 1.00; exact mu^2: 0.97 (paired se 0.04, difference within noise).
- **Resolution, not noise, is the limit at R=300:** exact (probe-noise-free) window peak of width 0.02 gives 0.91; width 0.05 gives 0.82. Spearman with mu^2 does not predict success; top-5% recall does (0.93 for ipr, ~0.44 for all estimators).
- **Degree (80 graphs, S=100), eta=0.5 / 1:** R=300 0.94 / 0.96; R=600 0.97 / 1.00; R=1200 0.99 / 1.00; exact mu^2 0.96 / 1.00; exact ipr 1.00 / 1.00. Exponent 2 on the weights: no consistent gain. R=600 is 1.2 N here: the memory advantage over a stored table is S/R, not measured.
- **K=50 (40 graphs, se ~0.08):** uniform 0.35; eta=0.5 / 1: exact mu^2 0.45 / 0.42, exact ipr 0.50 / 0.40, l2 (R=600) 0.68 / 0.40. eta=1 never better than 0.5 at K=50; keep eta=0.5 as default.
- Not done: N>=2000 for the l2 score, other families, noise, memory measurement.

## 11. Design-stage ideas that did not work (2026-12-05; same scripts + `ell2_sim2.py`; outputs `ell2_mask_stats_results.txt`, `ell2_mask_counts_results.txt`)
- **Graph smoothing of the weights** ((I + D^-1 A)/2, s=1,2,4 steps) on the S=50 estimate: 0.90 -> 0.80 / 0.73 / 0.69 (S=10: 0.82 -> 0.77 / 0.70 / 0.68). Spearman unchanged (~0.5), top-5% recall 0.43 -> 0.30: coherence is at isolated vertices.
- **Lanczos from e_t for every vertex** (batched, no reorthogonalization, window 0.02): k=20/40/80: 0.82 / 0.89 / 0.88 (120 graphs); no window, k=150 / 250: 0.95 / 0.88 (40 graphs, se 0.05; exact 0.97) at ~1.2 / 2.5 s per graph. No gain over probing; ghost eigenvalues probably hurt at large k (untested).
- **Rejecting bad masks by a spectral statistic** (110 graphs x 8 uniform masks, m=200, K=30; random mask succeeds 0.51): AUC for failure: sigma_min(M U_S) 0.94 (best of 8: 0.83; needs U and S); min_j o_j 0.54; windowed means 0.51-0.52 (exact or polynomial); #{o_j<0.15} with U 0.61 (best of 8: 0.65); polynomial count ~0.5. Only the support-aware statistic predicts failure: every uniform mask leaves some eigenvectors nearly unobserved and failure depends on whether the support hits one. Weighted Bernoulli on the same graphs: 0.98 (exact mu^2), 0.97 (l2, eta=0.5), 0.99 (l2, eta=1).

Reproduce: `cd codes; python3 ell2_sim1.py 0 60 r1a.json; python3 ell2_sim1.py 60 120 r1b.json; python3 ell2_sim1b.py 0 40 r1b_a.json; python3 ell2_sim1b.py 40 80 r1b_b.json; python3 ell2_sim2.py 0 50 r2a.json; python3 ell2_sim2.py 50 110 r2b.json; python3 ell2_sim2b.py 0 60 r2c_a.json; python3 ell2_sim2b.py 60 110 r2c_b.json; python3 ell2_sim3.py; python3 ell2_sim1c.py 0 40; python3 ell2_agg.py {1|1b|2|2b|model}` (about 12 min on one core; seeds fixed, a 2-3 graph rerun reproduced the stored results exactly). The `r*.json` files are not committed.

## 12. Recovery vs the condition number kappa(M U_S) (2026-12-05; `codes/ell2_kappa.py`, `ell2_kappa_why.py`, `ell2_kappa_move.py`)
RGG N=500, K=30, p=0.4, IMATGI, Bernoulli masks, 100 graphs x (4 uniform + 4 coherence-weighted masks) unless stated. Numbers below are from stdout of the scripts (results files not saved; seeds fixed).
- Uniform success 0.54, coherence 0.98. SNR is bimodal even without a cap: successes ~294 dB (machine precision, max 300.6), failures 6-20 dB (median 12.9), few values in between. So success/threshold choices do not matter for these data.
- Uniform success by kappa: <2 0.88 (n=102); 2-2.5 0.78 (142); 2.5-3 0.45 (31); 3-4 0.03 (33); >=4 0.00 (92, of which 54 have kappa > 1e9, numerically singular). Within uniform masks AUC for success: sigma_min 0.935, -kappa 0.905 (sigma_max varies 0.74-1.00, so kappa is not just 1/sigma_min). 124 of 184 uniform failures have kappa >= 3; 60 have kappa < 3.
- Uniform masks with kappa < 3 (n=275, success 0.78): success vs the max cosine between a seen off-support column (observed energy > 0.02) and span(M U_S): <0.5 1.00 (n=60); 0.5-0.9 0.90 (116); 0.9-0.99 0.68 (31); >0.99 0.44 (68). AUC 0.87 vs 0.71 for -kappa (diagnostic only: needs S and U).
- Pooled AUCs over both schemes are inflated (the schemes differ in both statistic and outcome): report within scheme. An earlier statistic `amb` = min_j sigma_min(M[U_S u_j]) was contaminated by off-support columns that the mask erases entirely (any erased column gives 0 without real ambiguity): do not use.
- Why a cliff at kappa ~ 2.5-3? Known-support least squares reaches SNR > 100 dB for every kappa < 6, so it is not an identifiability limit for known S. IMATGI with 1500 iterations and a 5x slower threshold decay: same cliff as 300 iterations. IHT(K): same cliff. OMP(K): milder (0.09 / 0.57 / 0.17 at kappa 3-3.5 / 3.5-4 / 4-6). In IMATGI failures a median of 1 coefficient is lost (10/90 pct: 1-2) and a median 92% of the on-support error lies in the weakest right-singular direction of M U_S; failure SNR ~ 10 log10(30/m).
- Rejected explanations: (i) weakest-component amplitude sigma_min |v_min^T c_S| against the largest first-iteration off-support leakage: AUC 0.74 (< kappa); (ii) Tropp's ERC max_j ||A_S^+ a_j||_1 < 1: true in 0 of 346 finite trials, AUC 0.50.
- Cliff vs (K, p) (70 graphs x 4 uniform masks each, running success over 25 trials; 5-14 trials per kappa bin near the cliff, so +-0.3): kappa where success falls below 0.5: 2.54 (K=30, p=0.4), 2.42 (30, 0.3), 2.16 (30, 0.5), 2.24 (15, 0.4), 2.56 (45, 0.4). The cliff barely moves although the leakage level changes by ~sqrt(3).
- Open: why kappa ~ 2.5 is nearly universal. Untested idea: conditioning of M U_{S u J} for small sets J of seen off-support atoms (the algorithm must work with supports larger than K).
Reproduce: `cd codes; python3 ell2_kappa.py 0 100 kappa.json; python3 ell2_kappa_why.py 0 100 why.json; for cfg in "30 0.4" "30 0.3" "30 0.5" "15 0.4" "45 0.4"; do set -- $cfg; python3 ell2_kappa_move.py $1 $2 70 mv_$1_$2.json; done` (about 6 minutes on one core).

## 13. What makes kappa(M U_S) large: erased localized eigenvectors = structural twins (2026-12-05; `codes/ell2_twin_mech.py`; outputs `ell2_kappa_split_results.txt`, `ell2_twin_structure_results.txt`, `ell2_families_results.txt`)
- sigma_min(M U_S) <= ||M u_j|| for every j in S, so kappa >= sigma_max / sqrt(min_{j in S} o_j). Held in all 400 trials. kappa >= 3 in 125/400 trials: median min_S o_j 0.004 (vs 0.27 for kappa < 3), weakest eigenvector on median 2 vertices (PR 2 vs 27). min_S o_j < 0.07 -> kappa >= 3 in 106/106; >= 0.15 -> 0/244.
- Only eigenvectors with PR < 10 (7.4% of all, ~37 per graph) were ever seen with < 7% of their energy (probability 0.168 per mask); PR >= 10: never (0 in all 400 masks). 1-(1-0.074*0.168)^30 = 0.31 vs 0.31 observed (same data: consistency only).
- These eigenvectors are NOT low-degree / boundary vertices (my earlier guess was wrong): carried on a median of 4 vertices of median degree 11 (graph median 12); 49% interior vs 66% overall. They are structural twins (identical closed neighbourhoods): e_a - e_b with eigenvalue 1 + 1/deg (median lambda 1.100). 30.6 twin dimensions vs 36.9 eigenvectors with PR < 10 per graph; 82.5% of their energy lies in the twin span. Remaining 17.5% (near-twins, other small structures) not investigated. Twin pairs with equal degree share an eigenvalue -> eigh basis arbitrary within it (PR 2.5 for a mixture of two pairs); effect on GFT sparsity not examined.
- Families (30 graphs each; K=30, p=0.4): P(kappa >= 3) = 0.33 RGG, 0.00 BA(m=2) / ER(p=0.03) / WS(k=6, beta=0.1); uniform IMAT success 0.50 / 1.00 / 1.00 / 1.00. Within RGG graph-level descriptors barely separate graphs (|Spearman| <= 0.16); smallest PR among support eigenvectors: -0.54.

## 14. Twin-stratified sampling (2026-12-05; `codes/ell2_twin.py`; output `codes/ell2_twin_results.txt`)
Eigen-free: classes of vertices with identical closed neighbourhoods by hashing, O(|E|). "twin": one random member per class forced into the mask; "twin_full": s-1 members of a class of size s (with k sampled members a subspace of dimension s-k-1 of the class eigenvectors is invisible); rest of the budget Bernoulli on the other vertices, expected total pN = 200. 100 RGGs x 4 paired masks, K=30, p=0.4, N=500:
- uniform 0.50 (P(kappa>=3) 0.34); twin 0.82 (0.05); **twin_full 0.96 (0.02)**; coherence (exact mu^2, eta=.5) 0.98 (0.03). Paired: twin_full - uniform +0.47 +- 0.03; coherence - twin_full +0.02 +- 0.01. twin_full failures: 15 (9 with kappa < 3).
- First version (one member per class) had two flaws that were fixed before the numbers above: it dropped the Bernoulli members of the classes without compensating (188 instead of 200 samples), and it left a (s-2)-dimensional invisible subspace in classes of size 3 and 4. The numbers in the table are after both fixes.
- Caveats: RGG only; exact twins only; one run at N=500, K=30, p=0.4; no noise; stratified, not Bernoulli, design. Useless on graphs without twins (uniform already succeeds there). Not tested: N=2000, K=50, other radii, near-twins.
Reproduce: `cd codes; python3 ell2_twin.py 0 100 twin.json; python3 ell2_agg.py twin; python3 ell2_twin_mech.py kappa|twins|families` (about 4 minutes).

## 15. Twin audit and a parameter-free success prediction (2026-12-05; `codes/ell2_twin_audit.py`; outputs `ell2_audit_validate_results.txt`, `ell2_audit_families_results.txt`)
- A class of s twins with k sampled members hides max(s-k-1, 0) of its s-1 eigenvectors; h = expected hidden dimensions per uniform mask (T(1-p)^2 for pairs); P(success) ~ (1 - h/N)^K ~ exp(-K h / N). No fitted parameter.
- RGG N=500, 70 graphs x 4 uniform masks (T mean 30.7): (K,p) predicted / observed: (30,.4) 0.50 / 0.56; (30,.3) 0.39 / 0.41; (30,.5) 0.62 / 0.67; (15,.4) 0.71 / 0.78; (45,.4) 0.36 / 0.41. Always 0.02-0.07 below the observation.
- Families (30 graphs x 4 masks, K=30, p=.4): predicted / observed uniform: RGG 0.51 / 0.50; BA 0.92 / 1.00 (NOT validated: T=4.0, no failure in 120 masks; cause not investigated, maybe the repeated eigenvalue 1 makes the eigenbasis arbitrary); ER 1.00 / 1.00; WS 1.00 / 1.00. twin_full observed: 0.97 / 1.00 / 1.00 / 1.00; forced samples = 15% of the budget on RGG.
- API: `twin_classes(A)`, `audit(A, K, p)` -> T, h, predicted success, forced share; `twin_full_mask(A, p, rng)`. If T >= pN the budget cannot be met (not tested).
Reproduce: `cd codes; python3 ell2_twin_audit.py validate; python3 ell2_twin_audit.py families` (about 3 minutes).

## 16. Figures for Section VI-P (2026-12-05; `codes/ell2_figs.py` -> `report/figs/fig_twins.pdf`, `fig_twin_rule.pdf`, `fig_rule_pred.pdf`)
`cd codes; python3 ell2_figs.py` (about 10 s). Fig. twins: graph 65 of the ell2_kappa stream (an illustration chosen among 100 for having masks with kappa >= 3.5 and < 2.3 and a strongly localized weakest eigenvector, PR 2.5), same S and eigenvector under the first bad and the first good uniform mask. Fig. twin rule: window of the same graph with 9 twin classes; the uniform mask shown is the draw (seeds 1-60) whose hidden dimensions in the window (3) is closest to the expectation (3.2); bars read `ell2_twin_results.txt`. Fig. rule_pred reads `ell2_audit_validate_results.txt` and `ell2_audit_families_results.txt` (the grey +-0.07 band is a visual guide).

## 17. Memory of the sampling design (2026-12-05; `codes/ell2_memcheck.py`, `ell2_twin_audit.py` (sparse); output `codes/ell2_memcheck_results.txt`)
- Fix: `twin_classes` used `A.todense()` (O(N^2) memory, although the algorithm is O(|E|)); now it hashes CSR neighbour lists. Same classes as the dense version on 60/60 graphs (RGG, BA, ER, WS x 15).
- Peak extra RSS (MB), one fresh process per point, RGG with constant mean degree: l2 score (S=100 in two sets of 50, M=0.6N): 2 / 3 / 5 / 10 / 17 at N = 500 / 1000 / 2000 / 4000 / 8000. Twin audit: <1 up to N=4000, 1 at 8000, 2 at 16000. Reference, same session: dense eigh+U 42 / 159 / 621 (N=1000/2000/4000); stored-moment design (S=50) 14 / 33 / 107; band IMAT recovery 1 / 2 / 2.
- l2 time O(S R |E|) = quadratic in N for R ~ N (46 s at N=8000, 1 core): the memory is linear, the time is not. A smaller memory-time trade-off (pairs of probes run separately) was not tried.
- What can be claimed: linear memory, which is the order of the output (Omega(N) for N weights). Not: optimal, in memory or in sample efficiency (no lower bound, no comparison with other memory-light designs such as partial eigendecompositions for low-pass supports).
