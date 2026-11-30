# Lean 4 formalisation of the deterministic parts of the RESCUE analysis

Status: **written but not compiled by the author of these files** (there was no Lean
installation in the environment where they were written). Run `lake build` and fix whatever the
compiler reports before relying on them.

## Build

```
cd article/codes/lean
lake exe cache get      # downloads the prebuilt Mathlib
lake build
```

`lean-toolchain` and the `rev` of Mathlib in `lakefile.toml` are pinned together at `v4.20.0`.
If that tag is not available, or you want a newer Mathlib, set `rev` to a Mathlib tag, copy
`.lake/packages/mathlib/lean-toolchain` over `lean-toolchain`, and fix any renamed lemmas.

## What is formalised

| Paper | Lean | File |
|---|---|---|
| Prop. 1, scalar core: worst eigenvalue factor at an endpoint | `abs_one_sub_mul_le` | `Richardson.lean` |
| Prop. 1: optimal step `λ = 2/(a+b)` gives `(b-a)/(a+b)`, and nothing is better | `factor_at_optimal`, `factor_ge`, `optimal_step_is_optimal` | `Richardson.lean` |
| Prop. 1: contraction iff `λ b < 2` | `factor_lt_one_iff` | `Richardson.lean` |
| `ρ_S = 1 - 2/(κ_S+1)` | `rho_eq` | `Richardson.lean` |
| Theorem 1 (`T ≠ ∅`, the three bounds) | `stationary_bound` | `Stationary.lean` |
| Theorem 1 (`T = ∅` gives `c = c⋆`) | `stationary_exact` | `Stationary.lean` |
| Corollary 1 | `no_stall` | `Stationary.lean` |
| Prop. 3 (zero vector, `ν₀`) | `zero_stationary_iff` | `Stationary.lean` |
| Lemma (DCT squared entries) | `dct_sq`, `dct_sq_index` | `Dct.lean` |

The linear algebra is written in coordinates with finite sums, so no matrix API is needed.
`FrameLower A Sg a` is the statement `a ≤ λ_min(F_Sg)` in Rayleigh-quotient form.

All Lean statements are over `ℝ`. The paper states Props. 1–3 and Theorem 1 for unitary `Ψ` over `ℝ` or `ℂ`; the complex case is not formalised.

## What is not formalised

* The matrix recursion `e_k = (I - λ F_S) e_{k-1}` and the bound `‖e_k‖ ≤ q^{k-k0} ‖e_{k0}‖`
  of Prop. 1 (only the scalar facts about the eigenvalue factors are proved).
* Prop. 2 (CG on a support): it is quoted from Gröchenig, not proved in the paper.
* Prop. 4 (leakage bound): it uses Bernstein's inequality and a lower-tail bound for sums of
  non-negative variables, which are probabilistic and are not formalised here.
* Convergence of RESCUE to a stationary point: not proved in the paper either.
