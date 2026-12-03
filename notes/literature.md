# Literature notes (2026-11-30)

Sources: alphaXiv search + Consensus review (thread 0HQ4K7u7SJ6RD77jROLgpw).
"Not found" below means not found in these searches, not proven absent.

## IMAT and the graph version
- **IMAT**: Marvasti et al., "A unified approach to sparse signal processing", EURASIP JASP 2012.
- **IMATGI** (IMAT for Graph Interpolation): Boloursaz Mashhadi, Fallah, Marvasti, arXiv 1607.06694 (SampTA 2017).
  - Iteration: `f_{k+1} = (I - lam*S) g_k + lam*f_s`, `g_k = U T(U^T f_k)`, `t(k) = beta*exp(-alpha*k)`.
  - Thm 1: unbiased in the mean for `0 < lam < 2/p` (error ratio `1 - lam*p` per surviving coefficient). Argument is in-mean.
  - Thm 2 / Remark 1: threshold must stay above leakage std (`t(k) >= gamma*sigma_k`, gamma>1) -> not checkable by the iteration; params tuned empirically.
  - Experiments: random graph N=1000, three recommender datasets (Movielens, Jester, BX-books). No perfect recovery in simulations (20 iterations).
- **ITCSR** (Cao et al., EURASIP JASP 2024): threshold function, parameters tuned by sparrow search, RIP-based convergence analysis.
- Distributed adaptive-thresholding graph RLS (Maleki, Azghani, Sadeghi, CSSP 2024).
- HT-GLMS (Mohanty & Das, SPCOM 2026): hard-thresholding graph LMS (bandlimited signals).

## Sampling theory on graphs
- Chen, Varma, Sandryhaila, Kovacevic, "DSP on graphs: sampling theory", IEEE TSP 2015 (bandlimited; directed + undirected).
- Puy, Tremblay, Gribonval, Vandergheynst, "Random sampling of bandlimited signals on graphs", arXiv 1511.05118 (local graph coherence, non-uniform sampling; bandlimited, not sparse).
- Puy & Perez, "Structured sampling and fast reconstruction of smooth graph signals", Inf. Inference 2018 (group cumulative coherence).
- Tsitsvero, Barbarossa, Di Lorenzo, "Signals on graphs: uncertainty principle and sampling", IEEE TSP 2016.
- Anis, Gadde, Ortega, "Efficient sampling set selection ... graph spectral proxies", IEEE TSP 2016 (no eigendecomposition).
- Valsesia, Fracastoro, Magli, randomized local aggregations, IEEE TSIPN 2018 (any orthonormal basis, unknown support).

## Sparse-in-GFT theory (closest to our direction)
- Emmrich, Juhnke-Kubitzke, Kunis, "Sparse graph signals - uncertainty principles and recovery", GAMM-Mitt. 2025: uniqueness + stable basis-pursuit recovery from random samples using eigenvector boundedness. Uniform sampling, BP (not IMAT-type iterations).
- Huang, Li, Tang, Yao, JFAA 2025: weighted coherence `nu_{k,T}`, RIP with `O(nu^2 s log(k/s))` samples; for sparse bandlimited graph *diffusion* fields. They state sampling theory for sparse-in-GFT signals is underdeveloped.
- Gong & Huang, IEEE TIT 2025: spectral graph weighted coherence for affine graph dynamical systems.
- Lai, Chai, Xu, arXiv 2412.20041: diffused graph signals with sparse inputs in the *vertex* domain; adaptive variable-density sampling (arXiv only).
- Krahmer et al., arXiv 2601.18782: quantization of bandlimited graph signals; graph incoherence in error bounds.

## Gaps (ranked by Consensus, annotated)
1. Coherence-adaptive threshold schedules for IMAT/IMATGI. *Our first test did not support the simple version, see experiments.md.*
2. RIP / recovery guarantees for arbitrary sparse GFT signals under coherence-proportional vertex sampling. *Our experiments point here.*
3. Frame / polynomial-domain thresholding to avoid eigendecomposition.
4. Unrolled (LISTA-style) IMAT for graphs: nothing found.
5. Directed graphs, time-vertex signals with unknown support.

## Not covered yet
AMP / message passing on graph bases; Zhu & Rabbat 2012 (graph spectral CS); Marques et al. 2016 (aggregation sampling); direct searches for "coherence-adaptive threshold", "unrolled graph IHT".

## Close prior work read in detail (2026-12-02)  **changes the novelty assessment**

### Huang, Li, Tang, Yao — "Random space-time sampling and reconstruction of sparse bandlimited graph diffusion field" (arXiv 2410.18005; JFAA 2025)
- Model: s-sparse, k-bandlimited graph signals (support inside the first k eigenvectors; k can be up to N) evolving by a known linear operator (heat diffusion); T time steps, T=1 is the static case.
- Weighted coherence: nu_{k,t} = max_{i,j} |U_ij| / sqrt(p_t(i)) (their Def. 3). **Optimal distribution (Prop. 5): p(i) ∝ max_j U_ij^2, giving nu^2 = sum_i max_j U_ij^2.** This is exactly our mu_t^2 rule and our "weighted coherence" sum_t mu_t^2.
- Thm 3 (RIP): m_t >= C nu^2 delta^-2 s log^2(s) log(k) log(nT). Recovery with CoSaMP (Prop. 4, noise + approximate sparsity). Samples drawn with replacement, reweighting operator Psi (sampling is Bernoulli-free); l1/CoSaMP recovery, not IMAT.
- Experiments: ring graph (uniform = optimal, same phase transition) and Minnesota graph (n=2642; uniform needs more samples than optimal). They remark that a "spread-out" eigenbasis (small infinity norms) is desirable when eigenvalues have multiplicities.
- They state sampling theory for signals sparse in the GFT domain is underdeveloped; earlier related work: their ref [43] (l1 recovery of dynamic graph signals), Puy et al. (bandlimited, l2-type coherence).
- **Consequence:** our sampling rule, our worst-case sample counts (uniform N max mu^2 vs weighted sum mu^2) and the design principle (our Prop. 4) are, in spirit, known. Our identifiability bound is a weaker rank-only version of their RIP analysis.

### Hashemi, Shafipour, Vikalo, Mateos — "A novel scheme for support identification and iterative sampling of bandlimited graph signals" (GlobalSIP 2018)
- Deterministic OMP-like greedy selection of the sampling set for k-bandlimited signals whose support is KNOWN; k samples give exact noiseless recovery (CU invertible; Thm 1). Unknown support: learn it from P fully observed historical signals by row-norm thresholding (Thm 2).
- Experiments: ER graphs; baselines uniform, leverage score, "optimal random" (Puy et al.); success rate = fraction of instances where CU is invertible (definition from Chen et al. 2015) = our identifiability criterion. Real data: US input-output table, 64 sectors, low-pass signal.
- Different setting (support known or learned from full observations; deterministic), so not a direct baseline for support-agnostic random sampling, but a useful ORACLE/upper reference: with known support, k greedily chosen samples suffice.

## What remains new (honest list)
1. The IMAT angle: white-leakage premise, closed-form leakage variance, negative result for leakage-weighted thresholds.
2. Diagnosis of failures as identifiability lost to localized eigenvectors, with a simple lower bound (1-p)^|B| (tight on a toy graph).
3. Empirical study: random geometric graphs with localized eigenvectors (they used ring and Minnesota), 60 graphs/family, radius sweep, four graph families, low-frequency supports, large K, algorithm independence (IMATGI, OMP, IHT), degree-proportional baseline, Bernoulli sampling without reweighting.
4. Negative/diagnostic findings: coherence ratio does not predict benefit; degree is not the cause of high coherence.
Not new: the sampling rule and its worst-case complexity.
