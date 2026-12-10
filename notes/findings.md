# Interesting findings that are not (or only partly) in the paper

Each item: what we saw, numbers, how strong the evidence is, where it lives, how to firm it up. Dates 2026-12-01 unless noted. All numbers: single run, fixed seeds, code not independently reviewed.

## 1. The exponent b = min_t p_t / ||u_t||^2 predicts identifiability   (md only; removed from the paper)
- b is the exponent of the upper bound (Prop. 3), `u_t` = row t of `U_S`. The bound itself is vacuous at N=500 (K·exp(-b) > 1 in all 120 instances), but b is informative as a score.
- RGG r=0.09, K=30, p=0.4, 60 graphs, uniform vs coh0.5 on the same graphs/supports: b rises under weighting in 93% of graphs (median factor 2.18); median b 0.94 -> 1.88; AUC for predicting identifiability (sigma_min > 0.05) = 0.94.
- Evidence strength: weak. Only 11 non-identifiable instances of 120, pooled over two schemes (not independent: same graph and support appear twice), so the AUC is imprecise and could be optimistic.
- Firm up: more graphs and p values, report AUC per scheme with a bootstrap interval, compare with the simpler score max_t ||u_t||^2 under uniform sampling, test on BA/ER/WS. If it holds up, b is a cheap per-instance diagnostic, and a possible tool to choose the mixing eta.
- Code: `codes/theory_check.py` (Part B).

## 2. Weighting removes the bad tail, not the typical case   (in the paper, one sentence in older drafts)
- Median sigma_min(M U_S) barely changes (0.49 -> 0.47) while the identifiable fraction goes 0.82 -> 1.00 (K=30, p=0.4). Suggests the benefit comes from rare supports that contain localized eigenvectors.
- Firm up: split instances by whether the support contains one of the most localized eigenvectors (top IPR) and compare failure rates inside each group. This would turn the mechanism from plausible to demonstrated.

## 3. Identifiable but still failing = near-ambiguity shared by all algorithms   (in the paper, exploratory; updated 2026-12-02)
- Uniform sampling: identifiable 0.80 vs IMATGI success 0.52 (60 instances). Slower threshold schedules do not help (identical success for 4 schedules). BP, OMP and IMATGI fail on the same instances: BP ok & IMATGI fails 4 of 48 identifiable, IMATGI ok & BP fails 0, both fail 13.
- Predictor (needs the true support): max correlation of an off-support atom with the span of the observed support columns; lowest tertile all algorithms succeed, highest tertile (>0.99) success 12-31%.
- Meaning: only ~8% of identifiable instances are IMATGI-specific losses, so improving IMATGI has little headroom here. Unexplained: why such near-ambiguous atoms occur (nearly degenerate localized eigenvectors?). Firm up: more instances, test degeneracy of eigenvalues near localized eigenvectors, check whether weighted sampling reduces this correlation.
- Code: `codes/fail.py`, `codes/fail2.py`.

## 4. The worst-case coherence ratio does not predict the benefit   (negative finding, in the paper)
- Ratio uniform/weighted coherence grows with the RGG radius (4.1 at r=0.07 to 10.7 at r=0.20) while the gain of weighting shrinks (+0.48 to +0.12). Worst-case quantity vs typical behaviour.
- Idea: a support-averaged version, e.g. the expected `max_t ||u_t||^2` for a random support, or the probability that a random K-subset contains a strongly localized eigenvector (see notes/theory.md, last section).

## 5. The benefit disappears for low-frequency supports and large K   (in the paper)
- Support in the lowest 20% of the spectrum: uniform already 1.00 on all four graph families. Large K (50) with eta=1: slight loss on BA and ER.
- Practical meaning: weighting is for signals that may contain high-frequency localized components; eta=0.5 is the safer default.

## 6. Degree is not what makes coherence high   (in the paper)
- Top-5% coherence vertices have mean degree 11.1 vs 11.8; Spearman with degree -0.32, border distance -0.38, clustering 0.22; inverse-degree sampling gives no gain. The cause of high local coherence is still unexplained.

## 7. Exact rank loss explains fewer than half of the failures   (in the paper since 2026-12-05; correction of the earlier wording)
- From the numbers already in the paper (RGG, K=30, p=0.5, uniform, 100 trials): 31 failures; 14 have sigma_min < 0.05, 17 have sigma_min >= 0.05; 24 of 31 fall in the lowest sigma_min quartile (< 0.42). So the failures follow CONDITIONING of M U_S, and "identifiability lost" (sigma_min = 0) is only the extreme case. The abstract/intro/discussion were reworded accordingly.
- Related untested conjecture: sigma_min(M U_S) is a KNOWN-support criterion. With unknown S, uniqueness needs M U_{S u S'} full rank for all |S'| = K (spark/RIP of order 2K); the identifiable-but-failing cases (corr > 0.99 of an off-support atom with the span) may be of this kind.
- Firm up: test whether the max over off-support atoms of the correlation is explained by pairs of nearly degenerate localized eigenvectors; check sigma_min of M U_{S u {j}} for the worst j.

## 8. Mechanism: weighting removes the nearly unobserved eigenvectors   (in the paper, Sections III-D and VI-M)
- Uniform sampling: a typical mask leaves ~5-10 of 500 eigenvectors with o_j < 0.05-0.2 (min_j o_j = 0.002); weighting: ~0-1.3 (min_j o_j ~ 0.18). Heuristic P[success] ~ (1 - b/N)^K reproduces the uniform success rate at tau = 0.2 (0.52 vs 0.51), but tau was picked post hoc. Evidence: single run, one family.
- Correction: E[o_j] = p for every j under uniform sampling, so a max-min LP on E[o_j] is degenerate. Do not pursue it. A design must target the lower tail of o_j (or ipr_t = sum_j U_tj^4).
- Firm up: choose tau a priori (e.g. from a held-out set of graphs), other families (BA/ER/WS have almost no poor eigenvectors, which would be a useful negative control), K = 50.

## 9. l2 score: O(S N) memory, same success as the stored-moment estimator   (in the paper, Sections V-D and VI-N)
- S=50: 0.90 vs 0.90; S=100: 0.92; R=600 (1.2 N), eta=1: 1.00 (80 graphs, exact mu^2 1.00). Exact ipr 1.00 vs mu^2 0.97 (within noise). sqrt of the score or of ipr is worse (0.84 / 0.90).
- Evidence strength: moderate at N=500 (80-120 graphs, one family, noiseless). NOT tested at N >= 2000, where the claim matters. Memory not measured. At K=50 eta=1 hurts; use eta=0.5.
- Firm up: N=2000, K=120, R=1200, S=100 with exact ipr and mu^2 as references; memory and time vs the stored-moment version; BA/ER/WS for a negative control.

## 10. Design-stage negative results   (in the paper, Section VI-O)
- Graph smoothing of the weights hurts (0.90 -> 0.69 after 4 steps); long Lanczos gives no gain over probing; rejecting bad masks with support-agnostic spectral statistics fails (AUC 0.51-0.54; 0.61 with U for the count statistic; 0.94 only with the support).

## 11. Why kappa is large: structural twins   (in the paper, Section VI-P)
- kappa >= sigma_max / sqrt(min_{j in S} o_j): large kappa <=> the mask nearly erases an eigenvector of the support. Only eigenvectors with PR < 10 get erased (never otherwise), and on RGG ~83% of their energy is in the span of structural twins (identical closed neighbourhoods). Correction: they are not low-degree/boundary vertices (median degree 11 vs 12).
- Family check: kappa >= 3 only on RGG (0.33); none on BA(m=2)/ER(0.03)/WS. Evidence: one parameter setting per family, N=500.
- Firm up: other radii and K, N = 2000; the other 17.5% of the localized energy; whether the kappa cliff at ~2.5 (notes 12) has a cause beyond "one direction lost".

## 12. Twin rule: graph-only sampling that nearly matches coherence weighting   (in the paper, Section VI-P)
- twin_full 0.96 vs coherence 0.98 vs uniform 0.50 at equal expected budget (100 RGGs x 4 paired masks). Cost O(|E|), no eigenvectors, no probing. One run, RGG only, noiseless, stratified design.
- Firm up: N=2000, K=50, noise, a different radius; near-twins; check IMATGI's behaviour under the stratified design on other metrics (convergence speed); compare with a design that forces the PR<10 eigenvectors found by the l2 score.

## 13. Rule of thumb: success of uniform sampling ~ exp(-K h / N), h from the twin classes   (in the paper, Section VI-P, Table "rule")
- Within 0.02-0.07 of the observed success on RGG for (K,p) in {(30,.4),(30,.3),(30,.5),(15,.4),(45,.4)}; matches RGG/ER/WS in the family check; **fails on BA** (0.92 predicted, 1.00 observed). Evidence: one run each, N=500, noiseless.
- Firm up: N=2000, other radii, why BA does not fail, what happens when T approaches pN, near-twins (the 17.5% of the localized energy that is not twin).
