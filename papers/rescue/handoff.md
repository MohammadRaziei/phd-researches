# Handoff: RESCUE paper (`papers/rescue`) - pruning cost, density-dependent threshold, validation

State as of 10 Dec 2026, remote commit `e8c5fa9` plus the files added with this handoff (`exp_edge.py`, `complex/exp_cx_edge.py`, their results). The other handoff (`../../handoff.md`) is about the IMAT-acceleration study and is unrelated.

## 1. What changed in the code (`codes/rescue.py` only)

`rescue(prob, nu=1.0, lam=1.0, tol=0.01, a=5.0, maxit=150, do_prune=True, use_cg=True, nu_rule="auto", prune_tol=1e-3)`

- `prune_tol` (CG tolerance inside `prune`): default **1e-3**, was 1e-9.
- `nu_rule`: `False` | `True` | `"auto"` (default). When active, the entry threshold is multiplied by `sqrt(0.7/(1-p))`, so `kappa = nu * sqrt(0.7) * sqrt(2 ln N / N) * lam` (no `sqrt(1-p)`). `"auto"` = active only for **p > 0.5**; for p <= 0.5 the threshold is exactly the old one.
- The first version is `rescue(prob, prune_tol=1e-9, nu_rule=False)`. Checked bit for bit against the original code on 90 problems (`c`, pairs, `n_batch`, `n_exact`); the new default equals "tol only" on 72 problems with p <= 0.5 and "rule + tol" on 18 problems with p > 0.5.
- **Not changed:** `rescue_core()` (default `nu_rule=False`), `prune()` (default `tol=1e-9`), `core.py`, `complex/cx.py` (a separate port, does not import `rescue.py`).
- Consequence: only callers of `rescue()` with default arguments change numerically (e.g. `exp_rescue.py` line 32, the main table). Direct callers of `rescue_core()` / `prune()` do not: `exp_rescue.py` lines 94-98, `exp_cap_real.py`, `exp_real_half.py`, everything in `complex/`. **The paper's tables are therefore a mix of old and new settings until the scripts are unified (see section 5).**

## 2. Evidence (every script: fresh seeds, real DCT model, rescue_core then prune(a=5) unless stated; success = stopped and within 3 dB of LS on the true support)

Seed ranges already used (use others for new held-out tests): 95000-95039, 96000-96039, 97000-97039, 98000-98039, 99000-99039, 100000-100039, 101000-101039, 102000-102039, 103000-103029, 104000-104039, 105000-105079, 106000-106029, 107000-107029 (`hi`), 107500-107529 (`lo`), 108000-108029 (complex). The first two seeds of 95000 were also seen in a smoke test; nothing was tuned on them.

| script (results file) | what | headline |
|---|---|---|
| `exp_inloop.py` (`inloop_*.json`) | cost split of the paper's prune; "itb" = batch step repeated, no exact step; 6 scenarios x 40/20/10 dB x 40 seeds = 720 | base 77.5 %, median 56 pairs; itb 77.6 %, 42 pairs; the exact step usually removes nothing (median `n_exact` 0, mean 1.3) and costs about 14 pairs for one rejected removal |
| `exp_tol.py` (`tol_*.json`) | CG tolerance inside prune, same 720-run design | tol 1e-9 / 1e-6 / 1e-4 / 1e-3: 77.2 / 77.2 / 77.2 / 77.4 %, median pairs 56 / 42 / 31 / 26; `ncg` 10 alone: 56 -> 50 |
| `exp_B.py` (`B_*.json`) | exit test inside the `rescue_core` loop | not adopted: tabu 74.4 %, re-entry allowed 65.3 % (cycling, cap hit in 235/720); B + itb equals itb |
| `exp_bh.py` (`bh_*.json`) | Benjamini-Hochberg step-up instead of `a ln(N/s)` | q 0.002-0.005 about equal to a = 5 on this family; q >= 0.05 much worse (63.9 / 57.5 %); **not reproduced** on the second family (88.1 % vs 90.7 %) |
| `exp_val.py` (`val_*.json`) | second family (11 (N,K) pairs x 4 conditions x 40/20/10 dB, 1320 runs) and noise-free (440 + 240 runs) | base 90.7 %, 52 pairs; tol 1e-3: 90.5 %, 24 pairs; noise-free exact support 71.4 % -> 97.3 % (grid), 57.1 % -> 80.8 % (six scenarios); SNR >= 40 dB unchanged |
| `exp_scen.py` (`scen_*.json`) | 17 new scenarios (density, K, burst length, geometric amplitudes, bases, noise levels), 2120 runs | tol 1e-3 = paper's prune in success (76.9 %), half the cost; HTP (exact K, sigma) 75.7 %; weak: p = 0.15, p = 0.7, K = 70, geometric amplitudes, 5 dB. **Haar basis not evaluable** (LS on the true support is singular in all 120 runs) |
| `exp_nu.py` (`nu_pscan.json`) | is the entry threshold the cause of the p = 0.15 / 0.7 failures? | p = 0.7: nu = 1 45.8 % -> rule 100 %; p = 0.15: 5.8 -> 35 %; p = 0.3 identical |
| `exp_nu_val.py` (`nu_val.json`) | held-out check of the rule, 2640 runs, N 1024/2048, K 20/40, p 0.2-0.8, burst mask | 80.4 % -> 97.0 %, paired 440 vs 1 |
| `exp_nu_val2.py` (`nu_val2.json`) | third check: N 512/4096, p 0.35-0.9, Laplace / Student-t(5) / uniform noise, 2610 runs | 72.5 % -> 99.2 %, paired 697 vs 0; constant nu = 1.5 control 77.3 % |
| `exp_final.py` (`final.json`), `exp_ablate.py` (`ablate.json`) | main-table scenarios with the two options, separately | prune_tol alone: same success, pairs 56 -> 25; **rule alone is slightly worse in S4 at 10 dB** (68.8 -> 56.2 %, paired 0 vs 10) because nu = 1.08 at p = 0.4; hence "auto" |
| `exp_default.py` (`default.json`) | shipped defaults vs the first version, 106000+ | main-table scenarios: 540 noisy runs with identical outcomes, median pairs 56 -> 26; noise-free exact support 55.6 -> 82.2 %; p = 0.6: 84.4 -> 100 %, p = 0.8: 33.3 -> 100 % |
| `exp_edge.py` (`edge.json`) | constant c in sqrt(c/(1-p)), and low p | p > 0.5: success 100 % for every c in [0.5, 1.4] (nu = 1: 66.1 %), so 0.7 is not delicate; c = 1 is the universal threshold sqrt(2 ln N) on the gradient noise and gives identical outcomes. p <= 0.25, real model: rule 28 runs better / 2 worse of 1080 (p = 0.1: 62.2 -> 69.6 %) |
| `complex/exp_cx_edge.py` (`complex/results/cx_edge_*.json`) | complex analogue nu = (1/sqrt 2) sqrt(0.7/(1-p)), a = 2.5, models `pdft` and `phase`, N = 1024, K = 30 | p = 0.6: 27.4 -> 100 %, p = 0.8: 0 -> 100 %, p = 0.3 unchanged; **p = 0.15 hurts: 97.5 -> 87.5 % (0 better, 12 worse)**; sample sizes small: 30 seeds per cell (pdft), 12 (phase p = 0.6), 6 (phase p = 0.8) |

Rationale of the decisions: `prune_tol = 1e-3` was neutral or better in every held-out set; the rule is needed from p about 0.55 and harmless or neutral at 0.4-0.5 on random supports; it was dropped for p < 0.3 because the real model gains a few points but the complex model loses 10.

## 3. What the rule means (my reading, not proved)

- Noise-only gradient coordinates have sd about sigma sqrt(p) and ||r|| about sigma sqrt(pN), so the old threshold is `nu sqrt(2 ln N) sqrt(1-p)` gradient-sd units: 3.1 at p = 0.3, about 2.0 at p = 0.7 (too low, hundreds of false entries at 20 dB), 3.4 at p = 0.15. The factor `sqrt(1-p)` comes from the mask-leakage argument of the noise-free analysis; noise does not carry it.
- The constant 0.7 was calibrated at p = 0.3 (where nu = 1 works); no derivation. The switch point p > 0.5 is **my choice** from the observations above.
- Section IV of the paper (noise-free) is not rewritten. With the rule `kappa^2 = 1.4 nu^2 ln N / N` for p > 0.5: the leakage proposition still holds (kappa' >= kappa when p >= 0.3, and the sufficient condition is monotone in kappa); Theorem 1, its corollary and the zero-vector proposition remain true as statements in kappa, but their explicit forms contain `nu^2 (1-p)`, to be replaced by 0.7 nu^2, i.e. `|T| >= a_Sigma N / (1.4 nu^2 ln N)`; the guarantee is weaker by the factor 0.7/(1-p): 1.4 at p = 0.5, about 2.3 at 0.7, 3.5 at 0.8.

## 4. Paper edits already made (patch 0004, in the remote)

Related Work now cites Esmaeili-Marvasti 2016 (already in the bib, was uncited), Feng-Selesnick 2025, Abramovich-Benjamini-Donoho-Johnstone 2006, Birge-Massart 2001, Baraud-Giraud-Huet 2009, and compares a ln(N/s) with the Benjamini-Hochberg level (N = 1024, s = 50: z^2 = 9.2 at q = 0.05; a = 5 gives 15.1, about q = 0.002; own computation, stated as such). Bibliographic details (volume, pages, DOI) come from search results and were not checked; the LaTeX was **never compiled**.

## 5. To do (most important first)

1. **Unify the scripts** so one setting is reported: `exp_rescue.py` (lines 94-98), `exp_cap_real.py`, `exp_real_half.py` call `rescue_core()` / `prune()` directly (old defaults). Pass `tol=1e-3` (and the rule where p > 0.5) or state in the paper which table uses which.
2. **Regenerate and re-check every number that depends on `rescue()` defaults.** Cost claims (57 pairs, "3.4x", the pruned vs unpruned costs) will change to about 25 pairs; success numbers at p <= 0.5 are expected unchanged (identical in the 540-run check) but must be regenerated, not assumed. Search `main.tex` for the cost sentences and for the "pruning costs" statements in Limitations. Run `check_numbers`-style verification if the paper has one.
3. Rewrite the parts of Section IV listed in section 3, and add a remark that the noisy-data threshold has no `sqrt(1-p)`; the README / docs must say what was not verified (below).
4. Complex port `complex/cx.py`: the analogue of the rule is tested only with small samples; decide whether to add it (p > 0.5 only) and re-run VI-H.
5. Compile the LaTeX and check the new bibliography entries.

## 6. Not verified

Complex model beyond the cells above (and `phase` at p >= 0.6 with 12 / 6 seeds); N > 4096; non-DCT bases with the rule (dht / hadamard / rand only with the paper's nu); long burst masks (>= 16) with the rule; noise-free with the rule at p > 0.5; correlated or signal-dependent noise; real data; p <= 0.2 (weak for both nu); the constant 0.7 and the switch p > 0.5 have no theory; the exit-test and BH variants were only tried on the real DCT model.

## 7. Pitfalls met

- `codes/results/nu.json` is the paper's own nu-scan; the p-scan of `exp_nu.py` writes `results/nu_pscan.json` (a first version of the script overwrote the original in a working copy; fixed before delivery).
- `oracle_snr` raises `LinAlgError` for Haar (columns whose samples are all masked); `exp_scen.py` skips and counts such runs.
- `cx.prune` returns an array, `prune` in `rescue.py` a tuple `(c, n_batch, n_exact)`.
- Complex `phase` runs are slow at high p (minutes per 20 seeds): run each (model, p) separately, they are written incrementally.
- Noise-free has no 3 dB reference: the scripts use their own measures (`sup` = support equals the true support, `snr40` = SNR >= 40 dB); they are not the paper's.
- In `prune`, `fmax = 60` never binds for a = 5 and N <= 4096 (largest level 38.1); the paper text does not mention it.
- A median of pairs over successes and over all runs differ; the scripts say which one they report.

## 8. Reproduce

From `papers/rescue/codes` (each script is independent and writes to `results/`; seconds to a minute, except `complex/`): `python3 exp_inloop.py <0..5> 95000 40`, `exp_tol.py <0..5> 96000 40`, `exp_B.py <0..5> 97000 40`, `exp_bh.py <0..5> 98000 40`, `exp_val.py <grid_noisy|grid_free|sc6_free> <index>`, `exp_scen.py <family>`, `exp_nu.py`, `exp_nu_val.py`, `exp_nu_val2.py`, `exp_final.py`, `exp_ablate.py`, `exp_default.py`, `exp_edge.py`; complex: `cd complex && python3 exp_cx_edge.py <pdft|phase> <p> <nseed> [snr,snr]`.

---

## Final method: RESCUE = `codes/rescue2.py` (added in the last session)

`c, info = rescue2(prob)`; `info`: pairs, rho, beta_star, second_pass, stopped.  `rescue.py` is untouched and is "RESCUE-1" (first version) in the paper.

Algorithm (all constants fixed, no K, no sigma): pass 1 = core (tau = kappa ||r||, CG when the support repeats, relative-change stop) + clean-up
(sigma^2 floored at (1e-3 ||y||)^2, repeated batch F-test, gated exact backward step, up to 3 growth rounds) -> rho = RSS/||y||^2 ->
beta*(rho) = 1 - 0.5 S(clip((rho-0.3)/0.3,0,1)), S(x)=3x^2-2x^3 -> pass 2 = core with tau_i = kappa max(beta*, exp(-0.1(i-1))) ||r|| (support <= m/2) + clean-up
(growth threshold kappa beta* ||r||); for beta*=1 pass 2 is not run.  For p>0.5 sqrt(1-p) in kappa is replaced by sqrt(0.7).

Results (seeds 20000-20039, results/main2.json, hard.json): pooled success 80.0% (RESCUE-1 77.5, tuned IMAT 59.3, HTP with K and sigma 66.5, CGIHT-R 45.3); the second pass runs only in S1b
(41/120 runs, +13 successes, 0 losses); p=0.15,K=30 at 40 dB: 77.5% (one pass 7.5, HTP 80); K=70,p=0.3: 100% (one pass 37.5, HTP 97.5).  rho_A is bimodal (0 of 2160 problems in [0.3,0.6]).

Reproduce:  `python exp_rescue2.py main|hard|rho`, `python exp_gen.py <basis> <N> <K> <seeds> <tag>`, `python exp_cost.py <seeds> N1024` and `python exp_cost.py scaling`, then `python make_tables.py`
(tables/*.tex, tables/numbers.tex, TikZ data in tables/fig_rho.tex and fig_hard.tex).  `codes/patch_tex.py` was applied ONCE to the first-version main.tex (it refuses to run twice).  `python test_rescue2.py` is a 5 s check.
Exploratory scripts (design history, results/*_{F,G,H,I,J,K,L,M,N,O,P,Q,R,S,V,W,X,U}.json are not committed): exp_tol/exp_inloop (prune tolerance, batch vs exact), exp_itb3/exp_itb3b (gate c), exp_floor (sigma floor),
exp_ideas (floor+gate+grow), exp_beta/exp_growbeta (lowered threshold), exp_select (two candidates + J), exp_stall, exp_cont (continuous beta), exp_curve, exp_smooth, exp_mid, exp_time.

Open: main.tex was compiled only with an `article` stand-in (IEEEtran is not installed here); the studies of nu, a, complex matrices still use RESCUE-1; the final method was not run on complex matrices;
constants of the clean-up and of pass 2 were chosen in exploratory runs on the same scenario families (other seeds); no proof for clean-up, growth or pass 2.
