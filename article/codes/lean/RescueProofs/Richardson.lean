import Mathlib

/-!
# Scalar core of Proposition 1 (plain iteration on a constant support)

On a constant support `S` the error obeys `e_k = (I - λ F_S) e_{k-1}`.  The eigenvalues of
`I - λ F_S` are `1 - λ μ` with `μ ∈ [a, b] = [a_S, b_S]`.  This file proves the three
scalar facts about these eigenvalues used in the paper:

* the worst eigenvalue is attained at an endpoint of `[a, b]`,
* the best constant step is `λ = 2 / (a + b)` and gives the factor `(b - a) / (a + b)`,
* the iteration contracts if and only if `λ b < 2`.

The matrix recursion itself (`e_k = (I - λ F_S) e_{k-1}`) is not formalised here.
-/

namespace Rescue

/-- Every eigenvalue factor is bounded by the larger of the two endpoint factors. -/
theorem abs_one_sub_mul_le {a b l μ : ℝ} (hl : 0 < l) (haμ : a ≤ μ) (hμb : μ ≤ b) :
    |1 - l * μ| ≤ max |1 - l * a| |1 - l * b| := by
  have h1 : 1 - l * b ≤ 1 - l * μ := by
    have := mul_le_mul_of_nonneg_left hμb hl.le
    linarith
  have h2 : 1 - l * μ ≤ 1 - l * a := by
    have := mul_le_mul_of_nonneg_left haμ hl.le
    linarith
  have h := abs_le_max_abs_abs h1 h2
  rwa [max_comm] at h

/-- At the step `λ = 2 / (a + b)` both endpoint factors equal `(b - a) / (a + b)`. -/
theorem factor_at_optimal {a b : ℝ} (ha : 0 < a) (hab : a ≤ b) :
    max |1 - (2 / (a + b)) * a| |1 - (2 / (a + b)) * b| = (b - a) / (a + b) := by
  have hs : a + b ≠ 0 := by linarith
  have h1 : 1 - (2 / (a + b)) * a = (b - a) / (a + b) := by
    field_simp <;> ring
  have h2 : 1 - (2 / (a + b)) * b = -((b - a) / (a + b)) := by
    field_simp <;> ring
  have h3 : 0 ≤ (b - a) / (a + b) := div_nonneg (by linarith) (by linarith)
  rw [h1, h2, abs_neg, abs_of_nonneg h3, max_self]

/-- No step can do better than `(b - a) / (a + b)`. -/
theorem factor_ge {a b l : ℝ} (ha : 0 < a) (hab : a ≤ b) :
    (b - a) / (a + b) ≤ max |1 - l * a| |1 - l * b| := by
  have hs : 0 < a + b := by linarith
  have hu : 1 - l * a ≤ max |1 - l * a| |1 - l * b| :=
    (le_abs_self _).trans (le_max_left _ _)
  have hw : -(1 - l * b) ≤ max |1 - l * a| |1 - l * b| :=
    (neg_le_abs _).trans (le_max_right _ _)
  rw [div_le_iff₀ hs]
  nlinarith [mul_le_mul_of_nonneg_left hu (by linarith : (0 : ℝ) ≤ b),
             mul_le_mul_of_nonneg_left hw ha.le]

/-- The optimal constant step is exactly `λ = 2 / (a + b)`: its factor equals the lower bound. -/
theorem optimal_step_is_optimal {a b : ℝ} (ha : 0 < a) (hab : a ≤ b) (l : ℝ) :
    max |1 - (2 / (a + b)) * a| |1 - (2 / (a + b)) * b| ≤ max |1 - l * a| |1 - l * b| := by
  rw [factor_at_optimal ha hab]
  exact factor_ge ha hab

/-- Contraction (`factor < 1`) holds if and only if `λ b < 2`. -/
theorem factor_lt_one_iff {a b l : ℝ} (ha : 0 < a) (hab : a ≤ b) (hl : 0 < l) :
    max |1 - l * a| |1 - l * b| < 1 ↔ l * b < 2 := by
  simp only [max_lt_iff, abs_lt]
  constructor
  · rintro ⟨⟨-, -⟩, h, -⟩
    linarith
  · intro h
    have hab' : l * a ≤ l * b := mul_le_mul_of_nonneg_left hab hl.le
    have h1 : 0 < l * a := mul_pos hl ha
    have h2 : 0 < l * b := mul_pos hl (by linarith)
    refine ⟨⟨by linarith, by linarith⟩, by linarith, by linarith⟩

/-- `ρ = (κ - 1) / (κ + 1) = 1 - 2 / (κ + 1)`: the plain factor is `1 - O(1/κ)`. -/
theorem rho_eq {κ : ℝ} (h : 0 < κ + 1) : (κ - 1) / (κ + 1) = 1 - 2 / (κ + 1) := by
  have h' : κ + 1 ≠ 0 := h.ne'
  field_simp <;> ring

end Rescue
