# Ideas and open questions

## Current best idea  (NOTE 2026-12-02: the sampling rule itself is NOT new, see literature.md, Huang et al.; the paper is now framed as an empirical/analysis study)
**Coherence-weighted vertex sampling for IMAT-type recovery of signals sparse in the GFT.**
- Sample vertex t with probability ∝ local coherence `mu_t^2 = max_j |U_tj|^2` (optionally mixed with uniform).
- Targets the failure mode where a localized eigenvector in the support loses all its mass under the mask (`sigma_min(M U_S) ≈ 0`).
- Predictors: ratio (uniform coherence)/(weighted coherence), and `sigma_min(M U_S)`.
- Applies to sensor placement / chosen sampling sets, not to imposed missing data.

## Possible contributions
1. Phase-transition curves (success vs p) for uniform vs weighted sampling over several graphs and K. Candidate main figure.
2. Theory: recovery guarantee for IMAT-type iteration (or at least for the identifiable regime) under coherence-proportional sampling. Check Krahmer-Ward-type importance-sampling bounds, Emmrich et al. 2025, Huang et al. 2025 first.
3. Handle the 17 "algorithmic" failures (information present, iteration fails): e.g. least-squares refit on the identified support, or better threshold schedule.
4. Scalability without eigendecomposition: coherence estimation via polynomial proxies (Anis et al. 2016), thresholding in a frame domain.

## Dropped / weakened
- Simple coherence-weighted *threshold* (global `tau` times `sqrt(leakage variance)`): no gain, even with oracle weights.
- Leakage non-uniformity is only large on localized-eigenvector graphs (random geometric); ER, grid, Watts-Strogatz are near DCT.

## Open questions
- Does the sampling gain hold across N, K, p, noise, and real sensor graphs?
- How does the weighting interact with the sparsity support being non-uniform (low-frequency-heavy signals)?
- What is the sample-complexity scaling in K for weighted vs uniform (log factors)?
- Is the effect still visible for directed graphs or time-vertex signals?
