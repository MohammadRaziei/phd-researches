# Handoff: gimat (graph IMAT research), state at 2026-12-01

## Status of novelty (2026-12-02) — READ FIRST
The coherence-weighted sampling rule p_t ∝ max_j U_tj^2 and its sample complexity (sum_t max_j U^2) are already in Huang et al. (arXiv 2410.18005, JFAA 2025). The paper has been reframed accordingly (title "...: When Does It Help?", contributions say we do not claim the rule). What is still ours: IMAT angle + negative threshold result, identifiability diagnosis/lower bound, empirical regimes (RGG, radii, low-frequency supports, algorithm independence). See `notes/literature.md` last section. Realistic target: workshop/short paper or a Letters-style study unless a stronger result is added.

## Goal
Find a publishable contribution around IMAT / IMATGI (iterative method with adaptive thresholding on graphs) for signals sparse in the graph Fourier basis, sampled on a random vertex subset. User (Persian speaker) wants literature first, then ideas tested with small experiments.

## What exists
- `notes/findings.md`: interesting findings kept out of (or only partly in) the paper, with evidence strength and how to firm each up (e.g. the exponent b as a predictor of identifiability).
- `notes/theory.md`: propositions, proofs sketches, what they do and do not give.
- `notes/storyline.md`: Persian summary of the paper's narrative (idea, prior work, its problems, our idea).
- `notes/literature.md`: literature review (alphaXiv + Consensus), gaps, what is not yet covered.
- `notes/experiments.md`: all numerical results with setup.
- `notes/ideas.md`: current best idea, possible contributions, dropped ideas, open questions.
- `report/main.tex`: IEEEtran two-column draft (authors Mohammad Raziei and Arash Amini; "working draft", not final), 5 pages, includes storyline/block-diagram/identifiability TikZ figures, two algorithms, phase-transition pgfplots figure, all experiments incl. section 4 of `notes/experiments.md`. `report/IEEEtran.cls` is bundled (extracted from Ubuntu texlive-publishers) so it compiles with `pdflatex main.tex` twice; `main.pdf` included.
- `codes/`: `leak.py` (leakage variance vs graph), `imat_adapt.py` (global vs weighted threshold), `diag.py` (sigma_min diagnosis + non-uniform sampling), `coh.py` (coherence quantities). Python 3 with numpy, scipy, networkx; run each as `python3 <file>.py` (a few minutes at most; `diag.py` is the slowest).

## Key findings (all single seed, preliminary)
1. Leakage variance per coefficient `Var_j = p(1-p) sum_t U_tj^2 x_t^2` (verified by Monte Carlo). Uniform for DFT/DCT; clearly non-uniform only on localized-eigenvector graphs (random geometric: max/mean ~7.4; BA ~2.2; ER/grid/WS ~1.3-1.6).
2. Variance-weighted threshold did NOT help, even with oracle weights.
3. On random geometric graphs, failures track `sigma_min(M U_S)`: 14/100 unidentifiable cases (sigma_min<0.05), 17 more failures with information present (algorithmic, unexplained).
4. Coherence-weighted vertex sampling (`p_t ∝ max_j U_tj^2`, mixed with uniform) raised success 0.68 -> 1.00 on random geometric at equal expected sample count; BA unaffected (all 1.00).

5. (2026-12-01) Phase-transition study, 60 graphs/family: weighted sampling beats uniform and degree-proportional on random geometric (p=0.4: 0.43 -> 0.98/1.00), gain also with OMP and IHT (not IMAT-specific), no gain on BA/ER/WS, no gain when the support is low-frequency only, slight harm at large K for eta=1 (details in `notes/experiments.md` section 4).

6. (2026-12-01) Cause check: high-coherence vertices are not low-degree (top-5% degree 11.1 vs 11.8), inverse-degree sampling gives no gain, benefit persists for radii 0.07-0.20 but the coherence ratio does not predict it (`notes/experiments.md` section 5).

7. (2026-12-01) Theory: lower bound (tight on a toy graph) and matrix-Chernoff upper bound for identifiability, design principle p_t ∝ max_j U_tj² optimal for the worst-case bound; bound vacuous at N=500 and covers identifiability only (`notes/theory.md`, report Propositions 2-4, `notes/experiments.md` section 6).

8. (2026-12-02) Failures on identifiable instances: not caused by the threshold schedule, shared with BP/OMP (IMATGI-specific loss ~4/48), predicted by max correlation of an off-support atom with the observed support span (`notes/experiments.md` section 7). Little headroom for improving IMATGI itself on this problem.

9. (2026-12-02) Direction explored after the novelty check: eigendecomposition-free coherence estimate via KPM/LDOS peak. N=500, 30 graphs: M=300 recovers most of the gain (IMATGI success 0.90 vs exact 0.97 vs uniform 0.53), M=100 only 0.73; not yet scalable (dense Chebyshev matrices). Details `notes/experiments.md` section 8.

## Caveats to keep in mind
- Code was run once and not independently reviewed; success metric (SNR>30 dB), weighting rule (sqrt of variance, clipped [0.5,3]) and signal model (magnitudes U[0.5,1.5]) are my own choices.
- Sampling result: one graph model (RGG r=0.09, N=500), one K=30, one p=0.5, noise-free.
- Applies only when sampled vertices can be chosen; needs full eigendecomposition.
- Claim that coherence quantities govern sample counts is from memory of CS theory, not verified in this project.
- "Nothing found" in the literature review means not found in those searches; run direct searches before claiming novelty (coherence-adaptive threshold, unrolled graph IHT, weighted sampling for sparse-in-GFT recovery).

## KPM direction: what it is, what "sparse" means here, and how it could scale (2026-12-02)
Goal: get the local coherence mu_t^2 = max_j U_tj^2 (needed for the sampling rule) WITHOUT an eigendecomposition (O(N^3)).
- Idea: a localized eigenvector is a tall peak in the local density of states (LDOS) at its vertices. LDOS comes from Chebyshev moments m_n(t) = e_t^T T_n(L - I) e_t, which need only repeated products of the sparse Laplacian with vectors (kernel polynomial method, Jackson kernel). The estimate W_t = largest windowed LDOS mass is used in place of mu_t^2.
- Sparse matrices are a tool, not the idea: L is sparse, so L*v is cheap (O(|E|)), but its eigenvectors are dense and an eigendecomposition stays O(N^3). The idea is to read spectral information from polynomials of L instead of from eigenvectors.
- Current code (`codes/kpm.py`) is NOT scalable: it builds dense N x N Chebyshev matrices only to read the diagonal (cost M*nnz*N). It only demonstrates that the estimate is good enough (N=500, 30 graphs: IMATGI success uniform 0.53, exact coherence 0.97, KPM M=300 0.90, KPM M=100 0.73).
- Two ways to make it scale:
  1. Per-vertex recursion from e_t, cost about N*M*|E|. Honest caveat: for N=5000, M=300, average degree ~12 this is the same order as N^3 and on geometric graphs the M-hop ball is almost the whole graph, so little gain.
  2. Hutchinson-type probing with S random +-1 vectors z: diag estimate from mean of z * T_n(L) z, cost S*M*|E| (linear in N). Truly scalable, but the probing noise might hide the narrow peaks; untested.
- Next experiment (decided, not yet run): on N=500 test route 2 with S in {10, 50, 200} and M in {200, 300}: agreement with exact mu_t^2 and downstream IMATGI success (same protocol as `kpm.py`). If it holds, time it on N=2000-5000 against `numpy.linalg.eigh`. If the noise kills it, the idea only serves medium graphs.
- Novelty not checked: KPM for LDOS is a known tool; its use for sampling-set design on graphs was not found in any search so far, but no dedicated literature search was done.

## Suggested next steps (in order)
0. KPM direction: local-ball implementation, larger N timing vs eigh, more graphs, other families (see experiments.md section 8). Also still open: add l1 (FISTA) and CoSaMP to the algorithm-independence experiment; compare against the known-support oracle; try a real field with a non-graph baseline (kriging/GP) to answer why use a graph at all.
1. Review code (still not independently reviewed); other random-geometric radii and N; noise.
2. Add designed-sampling baselines (Anis, Chen); explain what makes local coherence large (degree is ruled out; weak border effect only) and find a predictor of the benefit better than the coherence ratio.
3. Study the 17 algorithmic failures (e.g. least-squares refit on the identified support).
4. Literature check: is the identifiability bound (Prop. 3-4) known (Emmrich et al. 2025, Huang et al. 2025, Krahmer-Ward-type bounds)? Tighten it for random supports (see `notes/theory.md`, last section).
5. Add noise; try real sensor/graph data.

## Open question to the user
Theory-oriented paper (guarantees for IMAT-type iteration under coherence sampling) or application-oriented (real sensor graphs, datasets)?
