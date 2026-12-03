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
