# Handoff 2: gimat, state at 2026-12-03 (continues `handoff.md`; read that first for the model, protocol and earlier findings)

## Where we stand (one paragraph)
The coherence-sampling idea is orthogonal to IMATGI (recovery algorithm is swappable: OMP/IHT gain the same). A literature search showed the two "eigendecomposition-free" halves are already partly in the literature, so the contribution is a **regime study + an estimator extension + identifiability diagnostics**, not a new principle. Realistic target is still a workshop / short (Letters-style) paper. All new numbers below are preliminary; code is not independently reviewed.

## Housekeeping
- `report/main.tex` was renamed with `mv` to `report/gimat.tex` (there is no `article/` folder; the folder is `report/`). `report/main.pdf` and the references to `main.tex` in `handoff.md` are now stale. Compile with `pdflatex gimat.tex` twice.
- A second tex (new framing, see "Planned framing") is still to be written later; not started.

## Literature search (alphaXiv + web; Consensus NOT yet used; "not found" is weak evidence)
- **Puy, Tremblay, Gribonval, Vandergheynst, arXiv 1511.05118 (ACHA 2018):** estimate local graph coherence `||U_k^T delta_i||^2` for k-bandlimited signals by polynomial-filtering random Gaussian vectors (L >~ log(n)/delta^2 vectors, L = 2 log n used in practice, cutoff by bisection). This IS Hutchinson-type probing, so our Hutchinson-KPM estimator is an extension (band-pass windows + max over windows, for sparse support of unknown location), not a new idea.
- **Sakiyama et al., arXiv 1809.01827:** eigendecomposition-free sampling-set selection with localization operators of arbitrary spectral kernel (only abstract/snippets read).
- **Emmrich, Juhnke-Kubitzke, Kunis, arXiv 2310.11292:** Prony / annihilating-filter recovery of frequency-sparse graph signals without eigendecomposition, but from samples in the (2s-1)-neighbourhood of a vertex (Hankel + companion matrix). Not scattered random samples; for K=30 on our RGG (diameter roughly 15-20 hops, my estimate) the neighbourhood is the whole graph. They cite Marques et al. 2016 (successive local aggregations) and Graph-FRI (circulant graphs).
- **Huang et al., arXiv 2410.18005:** the sampling rule and sample complexity (already noted in `handoff.md`).
- KPM/LDoS is a known tool (e.g. arXiv 2502.07558, sparsification of simplicial complexes), not for sampling.
- Not yet checked: Anis/Gadde/Ortega, Chen et al. sampling-set baselines; Marques 2016 and Sakiyama in full; Consensus search; terms "band-pass coherence", "sparse graph Fourier", "random vertex sampling".

## New experiments (code in `codes/`, outputs next to it)
Protocol as before unless stated: RGG, p=0.4, eta=0.5, same graphs/supports/masks across methods, success = SNR>30 dB with IMATGI.

1. **Hutchinson-KPM vs deterministic KPM, N=500, K=30, 60 graphs** (`kpm_hutch.py`, `hutch_results.txt`). Success (Spearman / top-5% recall vs exact mu_t^2):
   uniform 0.57+-0.06; exact coherence 0.98+-0.02; det KPM M=200 0.88 (0.54/0.43), M=300 0.88 (0.61/0.43); Hutchinson M=300: S=10 0.78 (0.43/0.39), S=50 0.87 (0.55/0.41), S=200 0.88 (0.59/0.42); Hutchinson M=200: S=10 0.70, S=50 0.77, S=200 0.82. Moderate rank agreement (Spearman about 0.5-0.6) already gives most of the gain; M matters more than S.
2. **Timing** (`kpm_timing.py`, `timing_results.txt`), RGG with constant mean degree about 12.5, M=300: N=2000 eigh 1.8 s vs Hutchinson 0.2 s (S=10) / 0.5 s (S=50); N=5000 eigh 23 s vs 0.4 s / 0.9 s. Timing only.
3. **Quality at N=2000** (`kpm_scale.py`, `scale_N2000_K120.txt`): r=0.045 (constant degree), K=120 (same K/N as before), 30 graphs, S=50. uniform 0.33+-0.09; exact 1.00; Hutchinson M=600 0.90+-0.05 (Spearman 0.48, recall 0.45); M=1200 0.97+-0.03 (0.55, 0.46). So **M must scale about linearly with N** (M=300 gave 0.50 on a 2-graph smoke test). K=30 at N=2000 is too easy (uniform already succeeds in the 2-graph smoke test), so K must scale with N to see a gap.
4. **Annihilating-filter recovery from random scattered samples** (`annih.py`, `annih_results.txt`), N=500, p=0.4, alternating x-step / q-step in a Chebyshev basis. **Negative:**
   - K=5, 20 graphs: even with the true annihilator q given (x-step only) success is 0.65 (median SNR 225 dB, so when it works it works exactly); with q perturbed by 0.3 relative noise 0.20; from zero-fill initialisation 0.15.
   - K=10, 20 graphs: oracle q 0.45 (median 20.9 dB); perturbed 0.00; zero-fill 0.00.
   - K=30, 3 graphs only: all 0.00.
   Reading: the x-step is already ill-conditioned with the exact q (polynomial is tiny on the dense bulk of the RGG spectrum), and the alternation has no useful basin. Naive route is not viable; only conclusion supported is "this formulation fails", not that no eigendecomposition-free recovery exists.

5. **Band-restricted recovery (user clarified: the problem is the DENSE N x N eigenbasis, not eigenvectors per se)** (`bandrec.py`, `bandrec2.py`, `diag_band*.py`, results in `bandrec_results.txt`, `bandrec2_results.txt`, `diag_band3_results.txt`). Idea: detect active spectral windows without eigenvectors (Chebyshev moments of g = y/p_t, noise-corrected window energy, KPM density for eigenvalue counts), compute eigenpairs only inside chosen windows (here SIMULATED by selecting columns of `eigh`; no real partial eigensolve was written), recover on V (N x D). N=500, K=30, p=0.4, M=300, 15 graphs:
   - One-shot detection + IMAT on V: **0.00 success** for every budget. Active eigenvalues covered: 0.30 (D about 70), 0.47 (D about 132), 0.74 (D about 248). Missing even a few active components kills SNR>30 dB.
   - Diagnosis (3 graphs): moment-based window energy matches exact window energy (corr 0.93-0.98), so it is not a bug. Even with EXACT window energies, coverage at D about 60 is only 0.2-0.4 with energy ranking; ranking by energy per eigenvalue improves it to 0.27-0.60 at D about 63 and 0.73-0.87 at D about 250. Window sizes are very uneven (mean 3.3 eigenvalues per window, median 1, max about 40). By contrast, coefficient-level selection with exact eigenvectors (top-3K of |u_j^T g|) covers about 93% of the actives at D=3K, so the loss comes from window granularity.
   - Iterative version (lazy window dictionary + OMP, residual-driven window detection, <= 10 rounds): covers about 0.93-0.94 of actives but D grows to about 390-400 of 500 (about 80% of the dictionary), and success is only 0.20 (uniform) / 0.13 (hutch-coh) vs full OMP 0.80 / 1.00. Not a scalable saving, and OMP on the large partial dictionary also mis-selects.
   - Conclusion: this formulation does not give an N x D saving with D << N at N=500, K=30. My estimate (not measured): resolving single eigenvalues needs M of order N, i.e. detection cost O(M |E|) = O(N^2), the same order as the dense approach.

## Novelty ranking (honest)
1. Regime study of when coherence sampling helps for sparse-in-GFT signals with unknown support (strong effect on RGG; none on BA/ER/WS and low-frequency supports; slight harm at large K with eta=1; algorithm-independent; not caused by vertex degree). Empirical, mostly single graph family, noiseless.
2. Hutchinson-KPM estimator for the unknown-support model (band-pass window, max over windows) and the finding that a coarse ranking suffices. Natural extension of Puy et al.
3. Identifiability diagnostics (sigma_min(M U_S), lower bound, vacuous matrix-Chernoff upper bound at N=500); not yet compared with the literature.
4. Negative results (variance-weighted threshold, shared failures with BP/OMP, annihilating-filter route).

## Planned framing (for the second tex, not written)
Three modules: (1) sampling design (rule from Huang et al., estimator extension here), (2) recovery as a plug-in (IMATGI/OMP/IHT, algorithm independence as a positive claim), (3) identifiability and when it helps. Caveat to state openly: recovery in the GFT basis still uses U, so "eigendecomposition-free" holds for the sampling-design step only; pipeline use case is sensor placement (design cheap and early, recover offline).

## Caveats
- Single graph family for all quality numbers (RGG), single p, no noise, single seed per experiment; N=2000 only at K=120.
- Band-recovery tests use `eigh` to simulate the partial eigensolve (no real shift-invert/FEAST timing), only N=500, only 15 graphs (6 in the first smoke runs), OMP/IMAT with K known.
- Hutchinson-KPM M and window width (2*pi/M) were not tuned beyond the values listed.
- Code not independently reviewed; success criterion (SNR>30 dB), weighting rule and signal model are my choices.
- Literature claims rest on abstracts/snippets plus targeted queries on three papers; see the "not yet checked" list.

## Suggested next steps (in order)
1. Noise and a second graph model (e.g. sensor-network or real graph) for the Hutchinson pipeline; N=2000 with K=60 and K=180 for a scaling curve.
2. Consensus + a second alphaXiv sweep (terms above); read Sakiyama and Marques in full; compare against Anis and Chen samplers.
3. Check whether Puy's Theorem 4.1 extends to the band-pass + max estimator; if so make it the small theory section.
4. Independent review of `codes/` (especially `kpm_hutch.py`, `kpm_scale.py`).
5. Write the second tex with the framing above; update `notes/experiments.md` with sections for items 1-4 of "New experiments".

## Open questions to the user
- Clarified goal: avoid the dense N x N basis (memory O(N^2), eigh O(N^3)); eigenvectors themselves are fine. Candidates not yet tried: (a) out-of-core/blocked eigenvectors (compute and store U in float32 or on disk, streaming windows) which removes the O(N^3) cost but keeps O(N^2) memory and per-iteration matvec; (b) Chebyshev-filtered subspace iteration / FEAST on a larger union of windows; (c) recovery on a coarser, wavelet-like band dictionary (a new signal model, loses exact K-sparsity).
- Theory-flavoured paper (guarantees under coherence sampling) or applied (sensor graphs, real data)? Still undecided.
- Should the unused ideas (Krylov/Lanczos initialisation, spectral-band relaxation with band-pass filters as a new signal model) be tried, or is the annihilating-filter failure enough to drop eigendecomposition-free recovery?
