# Rules of thumb for the sampling set (status 2026-12-05)
Setting of all evidence: IMATGI (also OMP/IHT in part), noiseless, N=500 (RGG also N=2000 for the coherence rule only), K/N about 0.06, uniform random support over the whole spectrum, p about 0.4. "Evidence" says what was actually measured; nothing here is a theorem.

| # | Rule | Evidence | Where it fails / unknown |
|---|---|---|---|
| 1 | **Audit first.** Hash the neighbourhoods (O(|E|)) to find classes of twins (identical closed or open neighbourhood). T = sum(s-1). Predict uniform success ~ (1 - h/N)^K, h = sum over classes of E[max(s-k-1,0)], k ~ Bin(s,p) (h = T(1-p)^2 for pairs). `codes/ell2_twin_audit.py` | RGG: within 0.02-0.07 of observed for 5 settings of (K,p), N=500 | **BA: predicts 0.92, observed 1.00.** Other radii, N=2000, noise: untested |
| 2 | If K h / N < ~0.1, uniform sampling is enough | ER, WS: T about 0, success 1.00 | the threshold 0.1 is my round number, not fitted; BA shows the decision can be conservative |
| 3 | Otherwise **force s-1 members of every twin class** into the mask and spread the rest of the budget uniformly (`twin_full_mask`) | RGG: 0.96-0.97 vs 0.50 uniform vs 0.98 coherence (exact mu^2), equal expected budget | needs T < pN (forced share was 15% of the budget; larger shares untested); exact twins only; stratified, not Bernoulli design |
| 4 | For the localized eigenvectors that are not twins (about 17.5% of their energy) use the coherence rule with the l2 score (two independent probe sets, no moment table, R >= N at N=500, eta=0.5) | N=500, 80-120 graphs: 0.92-1.00 | N >= 2000 untested for the l2 score; at K=50 eta=1 hurts, keep eta=0.5 |
| 5 | After the fact, kappa(M U_S) < 2.5 is safe and > 3.5 fails (IMATGI, IHT; OMP is milder) | cliff stays at kappa 2.2-2.6 for K in {15,30,45}, p in {.3,.4,.5} | needs S, so it is a diagnostic, not a design tool; the reason for the cliff is unknown |

## Do not
- Smooth the weights over the graph (0.90 -> 0.69 after 4 steps).
- Reject masks with support-agnostic spectral statistics (AUC 0.51-0.54; only sigma_min(M U_S), which needs S, gets 0.94).
- Weight vertices by degree or distance to the boundary: the localized eigenvectors sit on ordinary vertices (median degree 11 vs 12).
- Design a max-min on E||M u_j||^2: it equals p for every j under uniform sampling, so uniform is already optimal for it.
- Use the variance-optimal square-root rule p ~ sqrt(ipr): worse than p ~ ipr (0.90 vs 1.00).
- Use long Lanczos per vertex instead of probing: no gain, similar cost.

## Open questions
Why is the kappa cliff at about 2.5? Why does BA not fail although it has twins? What happens when T approaches pN? Is the rule useful at N >= 2000, with noise, on real graphs?

## Memory (measured, `codes/ell2_memcheck_results.txt`)
Twin audit: <1 MB extra up to N=4000, 2 MB at N=16000 (sparse hashing, O(|E|)). l2 score (S=100): 2-17 MB for N=500-8000 (linear), against 6-348 MB for the stored-moment estimator and 13-621 MB for dense eigh. Say "linear memory", not "memory-optimal": no lower bound beyond the trivial Omega(N), and the time of the l2 score is quadratic in N when R ~ N.
