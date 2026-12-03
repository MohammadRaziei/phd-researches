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
