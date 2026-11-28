# Handoff: IMAT acceleration proposal + simulation study

## Update (after the P0 / Richardson columns and the proofs)
- **Done:** P0, T2 Rich. and T2+M2 Rich. are in the bench, speedup, ablation, stop and speed_methods tables (`bench.py`, `stop_more.py A`, `speed_methods.py` are now incremental / extended; `run_p0` has an optional `target_db`). Item 1 of section 3 is closed except for `tab:speed` (pairwise, with noise rows) and the noise tables, which have no P0.
- **Done:** Theorem A and Proposition B are in the appendix (A.7, A.8) with numerical checks (`imat_accel/theory_checks.py`, `results/theory_checks.json`, tables `theory_propb_table.tex`, `theory_thma_table.tex`, paragraph before the P0 subsection). Results: DCT identity exact (w_0 = 1, the cosine formula holds for j >= 1); Theorem A holds in 149/149 stalled runs (max a/(kappa^2|T|) = 0.45); **nu_* of Prop. B is 2.3-3.0 at N=1024, not 1.3-1.5** (the earlier estimate forgot 1/sqrt(1-eta), eta about 0.5), empirical required nu: mean 0.92, 95 % 1.08.
- **New finding:** 127 of 149 stalls are at c = 0, and "c = 0 is T2-stationary iff nu >= nu0 = max|A^T y| / (kappa_1 ||y||)" predicts stall vs no stall in 160/160 runs (median nu0 1.65 / 1.37 / 1.24 / 1.15 for K=30 / 60 / 90 / K=60,p=0.2). A cap nu <= nu0 at the first iteration is untested.
- **Code reorganised (no number changed):** `config.py`, `run_all.py`, `sync_report.py`, `check_numbers.py`, `check_unchanged.py`, `README.md`; one output location; a from-scratch rerun of the whole core chain reproduced 21 of the 22 json files, all tables of the report (except the two wall-clock tables) and the report figures exactly; the 22nd, `leakage.json`, was stale before. Rerunning `leakage_check` (stale since the grid refinement) does change `leakage.json`; its new output was set aside and not put into the report yet (`run_all.py --list` shows it stale).
- Still open: section 3 items 3-4 (stale leakage_check / lena_* / tab:wall / sections 1-10), burst-mask extension of Prop. B, Farrell / arXiv 1701.01211 check.


State as of 27 Nov 2026. Everything below is in this zip: `report/` (LaTeX, PDF, figures, result tables) and `imat_accel/` (code, results).

## 1. What is where

- `report/proposal.tex`, `report/proposal.pdf` (44 pages). Build: `cd report && latexmk -pdf proposal.tex`. Tables are `\input` from `report/results/*.tex`, figures from `report/figures/`.
- `imat_accel/imat_accel.py`: all methods (`run`, `run_m5`, `run_p0`), `make_problem`. `tests.py` passes.
- **Regenerating everything (run from `imat_accel/`; see `imat_accel/README.md`):** `python run_all.py` runs the stale steps in dependency order and copies the assets the report uses (`sync_report.py`); `python run_all.py --list` shows what is stale and why; `--all` adds the optional steps (`leakage_check`, `lena_p0`, `lena_q2`, `noise_study.py naive`); `--force <step>` recomputes from scratch. All shared constants (seeds, grids, scenarios) are in `config.py`; every script writes only to `results/` and `figures/`. The core chain took 337 s on one core (experiments 84 s, noise_study 82 s, bench 41 s dominate), the optional steps another 180 s. Order, for reference: `bench -> bench_p0 -> experiments -> ablation_t2 -> make_ablation_table -> noise_study -> make_p0_report -> speed_compare -> make_speed_table -> bench_stop -> stop_more -> make_stop_table -> nu_sensitivity -> stall_guard -> speed_methods -> theory_checks` (`experiments` now needs `bench_p0.json` because the bench table has a P0 column).
- `python check_numbers.py`: recomputes the headline numbers that were typed into the tex (abstract ranges, P0 / Richardson paragraphs, theory checks, speed paragraph) and reports those it cannot find. Run it after every rerun. `python check_unchanged.py <old results dir>` proves that a refactor changed no number.
- Optional steps are *not* in the default chain: `leakage_check`, `lena_p0`, `lena_q2` (not rerun after the grid refinement, see section 3) and the naive-rule noise variant, which is now scripted (`python noise_study.py naive` -> `results/noise_naive.json`, reproduces the earlier hand-made file exactly).
- `imat_accel/exploratory/s3b_check.py`: the quick check that showed the burst-loss loss of T2 was a coarse-grid artefact. Not used by the report.

## 2. Naming (changed late; the text follows it)

- **P0** = IMAT exactly as published (`run_p0`; IMAT.m parameter rules and stop; nothing tuned). Appears only in the P0 section (1-D scenarios with its own rules, and Lena).
- **M0s** = P0's iteration (lambda = 1.8) with alpha tuned and an oracle stop. Formerly "P0 (lambda=1.8, alpha tuned)", "P0" in the old tables, and before that "M0 site". The name is my choice; a global replace changes it.
- **M0** = plain IMAT with the Richardson step; **M0 size** = size-rule step; M1 Chebyshev, M2 CG, M2+M4 diagonal preconditioner, T2 residual-proportional threshold, T3 growth, M5 event-driven.
- Tuning: 8 tune seeds, 20 test seeds, grids refined late (alpha steps of sqrt(2), nu in 0.7..1.6, delta in {1,2,3,4,6}); ties go to the smallest grid value. Pure renaming was checked: all numbers identical before/after.

## 3. Incomplete or stale (most important first)

1. **P0 is not in the main comparison tables** (requested, not done). Add a P0 column (own rules, no tuning) next to M0s/M0/.../T2+M2 in the bench, ablation, speed and stop tables. `bench_p0.py` already runs P0; success rates 85/35/0/0/25/100/0 % on S1a/S1b/S1c/S1d/S3a/S3b/S4 (stops at 9-25 dB where it fails). Use "--" where it does not reach the target.
2. **Two proofs are derived but not written into the LaTeX and not numerically checked** (section 5 below). The report still has the leakage argument and the stall explanation as heuristics/numerics.
3. **Stale after the grid refinement and the rename:**
   - `leakage_check.py` (fig_leakage, `results/leakage.json`, the ratios 1.09/1.14/1.22/1.39, the nu windows in Sec. 11.11 item 3) was run before the grid change; it reads tuned parameters from `bench.json`, which changed slightly (key renamed to `M0s (lam=1.8)`). Rerun and recheck the numbers in item 2 and item 3 of that section.
   - `lena_p0.py`, `lena_q2.py`: own grids, not rerun; the Lena table is unchanged. The refined-grid argument was not applied to them.
   - Timing repeatability (0.92-1.14 over 3 runs, extremes 0.86/1.20) was measured before the rename; code and method are the same. `speed_methods.json` holds one run.
   - Table `tab:wall` (P0-vs-T2 wall clock, old non-interleaved timing) is still in Sec. 11.13 and fluctuates by tens of percent; replace it with the interleaved measurement (it only has noise-free rows from `speed_methods.py`).
   - Sections 1-10 (written before the experiments) were not revised; they still describe the prior ranking and mention P0 with lambda = 1.8. Sec. 11 prevails (stated in the "Status of this draft" paragraph).
4. **Numbers in the abstract, intro, scorecard and Sec. 11 text were edited by hand** from the regenerated tables. After any rerun, recheck them against `results/` (the quickest check: search the tex for the tables' headline ratios).

## 4. Open scientific questions

- Pre-registered success criterion (i) is **not met**: T2+M2 loses 27 % to M0* in S1c (0.73x), 7 % in S1a, 8 % in S3b.
- T2 is ahead of M0 only in S1b, S1d, S4 (1.5-2.1x) with the oracle stop; large part of the gain over M0s is the step size.
- nu for burst-loss masks: lower edge rises with burst length (about 1.0, 1.1, 1.3 for 4, 8, 16). No rule predicts it from the mask. No single nu works for both Bernoulli-dense (S1b stalls at nu = 1.1) and burst masks.
- S1d under the relative-change stop: tuned nu = 1.6 (vs 0.9 for the oracle stop); not investigated.
- Stall guard and nu sweeps: noise-free, 1-D, T2+CG with lambda = 1.8 only. No noisy, 2-D or image test. Only one image (Lena) in the whole study.
- Tried and dropped: estimating the leakage level from u itself (median|u_off|/0.6745) instead of the residual. Equal to T2 on 5 scenarios, worse on S1b, fails on filtered S4 (attenuated coefficients make the median about 0). Code reverted, not in the report.
- M6 of the proposal is not implemented (M3 = size rule and M4 exist as options of `run`).
- Spectral-edge conjecture (Sec. 4): Farrell (J. Fourier Anal. Appl. 2011) gives the limiting singular-value law for DFT matrices with random rows/columns removed (Haar case as corollary); extreme eigenvalues ("no outliers") and the DCT case are not covered by what I read. A paper titled "Random Subsets of Structured Deterministic Frames have MANOVA Spectra" (arXiv 1701.01211) should be checked; I only saw its title. Global convergence of T2+CG: nothing proved.

## 5. Proof notes (derived, not yet in LaTeX)

Setting: G = M Psi (noise-free y = G c*), r = y - G c, u = c + lambda G^T r, T2 threshold tau = nu sqrt(2 ln N) lambda sqrt((1-p)/N) ||r||, hard threshold c+ = u 1{|u| > tau}. Sigma = supp c*, S = supp c. Write kappa_nu^2 = 2 nu^2 (1-p) ln N / N; lambda cancels in all comparisons.

**Theorem A (a stationary point of T2 cannot have a few missing coefficients).** Let c be a stationary point (c+ = c), S subset of Sigma, T = Sigma \ S non-empty, a_Sigma = lambda_min(G_Sigma^T G_Sigma) > 0. Then
a_Sigma <= kappa_nu^2 (||c*_T||_1 / ||c*_T||_2)^2 <= kappa_nu^2 |T|, i.e. |T| >= a_Sigma N / (2 nu^2 (1-p) ln N).
Proof. (1) Stationarity on S: kept entries equal u_j, so c_j = u_j gives (G^T r)_S = 0. (2) Stationarity off S: |lambda (G^T r)_j| <= tau, so |(G^T r)_j| <= kappa_nu ||r|| for j not in S. (3) r = G eps with eps = c* - c supported in Sigma (S subset of Sigma), eps_T = c*_T. Then ||r||^2 = (G^T r)^T eps = sum_{j in T} (G^T r)_j eps_j <= kappa_nu ||r|| ||eps_T||_1, so ||r|| <= kappa_nu ||eps_T||_1. (4) ||r|| = ||G_Sigma eps|| >= sqrt(a_Sigma) ||eps|| >= sqrt(a_Sigma) ||eps_T||_2. Combine (3), (4); r != 0 because G_Sigma is injective and eps != 0. QED.
Consequences: no stall is possible while |T| < a_Sigma N / (2 nu^2 (1-p) ln N); so stall needs many comparable missing coefficients, i.e. dense supports or small p. Sufficient for never stalling (S inside Sigma): nu < sqrt(a_Sigma N / (2 (1-p) K ln N)). With the conjectured a_Sigma ~ (u-v)^2 (N=1024, p=0.3, K=30: a about 0.158) this is nu < 0.75, so the bound is conservative by a factor of about 2 in nu (stall was observed only from nu about 1.3-1.5). Needs no randomness and no CG assumption. Does not cover false inclusions (S not in Sigma): there a_{S union T} replaces a_Sigma.

**Proposition B (one-step false-inclusion bound, Bernoulli mask, error vector independent of the mask).** Fix eps (support Sigma_eps), e = Psi eps, mask i.i.d. Bernoulli(p), r = M e, J = complement of Sigma_eps. For j in J: (G^T r)_j = sum_t (m_t - p) psi_j(t) e_t (mean 0 since Psi^T e = eps_j = 0). Define w_j = N sum_t psi_j(t)^2 e_t^2 / ||e||^2, mu_e = max_J w_j, mu_Psi = N max |Psi_tj|^2, rho_e = ||e||^2/||e||_inf^2, ell = ln(4N/delta), eta = sqrt(2 ln(2/delta) / (p rho_e)) < 1.
(i) Bernstein + union bound: with prob >= 1 - delta/2, max_J |(G^T r)_j| <= sqrt(2 p (1-p) mu_e ||e||^2 ell / N) + sqrt(mu_Psi/N) ||e||_inf ell / 3.
(ii) Lower tail for sum of non-negative terms: with prob >= 1 - delta/2, ||r||^2 >= p ||e||^2 (1 - eta).
(iii) Together, with prob >= 1 - delta, max_J |(G^T r)_j| <= kappa_nu ||r|| as soon as
nu >= nu_* := sqrt(mu_e / (1-eta)) sqrt(ell / ln N) + sqrt(mu_Psi) ell / (3 sqrt(2 p (1-p) (1-eta) rho_e ln N)).
As N grows (delta fixed, rho_e >> ln N / (p(1-p))): nu_* -> sqrt(mu_e), which is 1 for a spread error (w_j = 1) and at most 2^(1/2) for the DCT. For DCT-II, w_j = 1 + sum_t e_t^2 cos(pi j (2t+1)/N) / ||e||^2, i.e. 1 plus a cosine coefficient of the error's energy profile. This is the sqrt(2 ln N) scaling and the value nu = 1 of formula (17), including why the lower edge of nu does not move with N.
Caveats: (a) at N = 1024, delta = 0.05 the factor sqrt(ell / ln N) is about 1.28, so nu_* is about 1.3-1.5, above the empirical lower edge (0.8-0.9); the bound is sufficient, the matching lower bound (a false inclusion occurs below nu about 1) is NOT proved (it needs a Gaussian-comparison argument for the max of dependent u_j). (b) In the algorithm the iterate depends on the mask, so eps is not independent of M: needs sample splitting or a uniform RIP-type bound with worse constants. (c) Burst masks: the same computation gives variance p(1-p) a^T R a with R the mask correlation matrix; for stationary correlated masks leakage at j near a true index i is inflated by the mask's spectral density at omega_j - omega_i. This would explain the rising nu edge with burst length (1.39x measured leakage in S3b) but is not computed.

**Numerical checks still to run:** (1) Monte Carlo coverage of Prop. B (N=1024, p=0.3, K=30, flat amplitudes; compare max_J |G^T r|/||r|| with kappa_1 and with nu_*); (2) Theorem A on stalled runs: `run(..., method="cg", schedule="residual", lam=1.8, nu=1.5)`, take `res.c`, form S, T, a_Sigma = lambda_min(G_Sigma^T G_Sigma), check a_Sigma <= kappa_nu^2 |T|; (3) check the DCT identity for w_j.
To put into the report: Theorem A and Proposition B as `[T]` items in the appendix (the report already has an appendix of proofs), refer to them from Sec. 5.5 and Sec. 11.11, and update the scorecard (the stall reading changes from "plausible" to "necessary condition proved") and the limitations paragraph.
