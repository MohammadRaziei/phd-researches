# Theory notes (2026-12-01): identifiability under random vertex sampling

Setting: `U` orthonormal N x N, support S, |S| = K, `u_t^T` = row t of `U_S` (K-vector), mask `omega_t ~ Bernoulli(p_t)` independent. Identifiability = `sigma_min(M U_S) > 0`. (Recovery by thresholding is NOT covered.)

## Results (in report as Propositions 2-4)
1. **Lower bound.** If S contains j with supp(u_j) ⊂ B, then P[not identifiable] ≥ Π_{t∈B}(1-p_t). Proof: mask zero on B ⇒ M u_j = 0. Checked on a toy graph (random graph + two degree-one vertices on the same neighbour; eigenvalue 1, eigenvector exactly (e_a - e_b)/√2): simulated 0.492 / 0.248 / 0.094 vs bound 0.49 / 0.25 / 0.09 at p = 0.3 / 0.5 / 0.7. Tight there.
2. **Upper bound.** P[not identifiable] ≤ K · exp(-min_t p_t / ||u_t||²). Proof: G = Σ (ω_t/p_t) u_t u_t^T has the same kernel as M U_S, E G = I_K, summands PSD with λmax ≤ ||u_t||²/p_t; matrix Chernoff lower tail (Tropp, Found. Trends Mach. Learn. 2015, Thm 5.1.1) with μ_min = 1, then ε → 1.
3. **Design principle.** ||u_t||² ≤ K μ_t² (μ_t² = max_j U_tj²) for every K-sparse support, so exponent ≥ min_t p_t/(K μ_t²). Maximized by p_t ∝ μ_t² (η = 1). Guaranteed failure prob < ε needs m ≥ K · N max_t μ_t² · ln(K/ε) (uniform) vs m ≥ K · Σ_t μ_t² · ln(K/ε) (weighted). These are the two columns of the coherence table.

## What it explains
- Why local coherence is the right quantity and why weighting helps in the worst case; why degree-proportional sampling has no reason to help.
- The "17 algorithmic failures" are NOT explained (identifiable but IMATGI fails).

## What it does not do (be honest)
- Vacuous at N=500, K=30, eps=0.05: needs m ≥ ~6.2e4 (uniform) and ~9.8e3 (weighted) for RGG (coherence 325.4 and 51.3). Realized K·exp(-b) > 1 in all 120 instances.
- Factor K and ln K come from the matrix Chernoff step and the worst case over supports; no matching lower bound for the random-support case.
- Worst-case ratio (uniform/weighted coherence) increases with RGG radius while the observed benefit decreases (section 5 of experiments.md), so the ratio does not predict the benefit.
- η = 1 is optimal for the bound; in practice η = 0.5 was safer (large K, other graph families). Not reconciled by theory.

## Empirical support for the exponent b = min_t p_t/||u_t||² (RGG, K=30, p=0.4, 60 graphs, `codes/theory_check.py`)
b rises under weighting in 93% of graphs (median factor 2.18); AUC for predicting identifiability (sigma_min > 0.05) = 0.94, but only 11 non-identifiable instances out of 120 (pooled over uniform and coh0.5), so the AUC is imprecise. Identifiable fraction / IMATGI success: uniform 0.82 / 0.55, coh0.5 1.00 / 0.97.

## Ideas to tighten
- Bound for a *random* support (E ||u_t||² = K/N; the max over t is driven by localized eigenvectors in S): P[S contains a localized eigenvector] × P[mask erases it] could give a realistic estimate of the failure rate (lower bound of type 1 summed over localized eigenvectors).
- Replace worst-case K μ_t² by a spectral-norm-type quantity; look at Rauhut/Krahmer-Ward style local-coherence results (unverified, not read).
- A bound for the thresholding iteration itself (not only identifiability).
