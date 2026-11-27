import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.GCongr

open Finset

namespace RIPProof

variable {ι : Type*} [DecidableEq ι]

/-- Gershgorin / coherence bound in quadratic-form shape (note, section "Background"):
if `M` has zero diagonal and off-diagonal entries bounded by `μ`, then for every vector
supported on `S` (with `|S| = k`),
`|∑ i j, x i * M i j * x j| ≤ μ (k - 1) ∑ x i ^ 2`. -/
theorem coherence_quadForm_le (S : Finset ι) (M : ι → ι → ℝ) (μ : ℝ)
    (hμ0 : 0 ≤ μ) (hdiag : ∀ i, M i i = 0) (hμ : ∀ i j, i ≠ j → |M i j| ≤ μ) (x : ι → ℝ) :
    |∑ i ∈ S, ∑ j ∈ S, x i * M i j * x j| ≤ μ * ((S.card : ℝ) - 1) * ∑ i ∈ S, x i ^ 2 := by
  have h1 : |∑ i ∈ S, ∑ j ∈ S, x i * M i j * x j|
      ≤ ∑ i ∈ S, ∑ j ∈ S, |x i| * |M i j| * |x j| := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    refine Finset.sum_le_sum fun i _ => ?_
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    refine Finset.sum_le_sum fun j _ => ?_
    rw [abs_mul, abs_mul]
  have h2 : ∀ i j, |x i| * |M i j| * |x j|
      ≤ μ * (|x i| * |x j|) - (if i = j then μ * x i ^ 2 else 0) := by
    intro i j
    by_cases hij : i = j
    · subst hij
      have hh : |x i| * |x i| = x i ^ 2 := by rw [← sq, sq_abs]
      rw [hdiag i, abs_zero, if_pos rfl, hh]
      simp
    · rw [if_neg hij, sub_zero]
      have h3 := hμ i j hij
      have h4 : 0 ≤ |x i| * |x j| := by positivity
      calc |x i| * |M i j| * |x j| = |M i j| * (|x i| * |x j|) := by ring
        _ ≤ μ * (|x i| * |x j|) := by gcongr
  have h3 : ∑ i ∈ S, ∑ j ∈ S, |x i| * |M i j| * |x j|
      ≤ μ * (∑ i ∈ S, |x i|) ^ 2 - μ * ∑ i ∈ S, x i ^ 2 := by
    calc ∑ i ∈ S, ∑ j ∈ S, |x i| * |M i j| * |x j|
        ≤ ∑ i ∈ S, ∑ j ∈ S, (μ * (|x i| * |x j|) - (if i = j then μ * x i ^ 2 else 0)) :=
          Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => h2 i j
      _ = μ * (∑ i ∈ S, |x i|) ^ 2 - μ * ∑ i ∈ S, x i ^ 2 := by
          simp only [Finset.sum_sub_distrib]
          congr 1
          · rw [sq, Finset.sum_mul_sum, Finset.mul_sum]
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [Finset.mul_sum]
          · rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun i hi => ?_
            rw [Finset.sum_ite_eq, if_pos hi]
  have hcs : (∑ i ∈ S, |x i|) ^ 2 ≤ (S.card : ℝ) * ∑ i ∈ S, x i ^ 2 := by
    simpa [sq_abs] using
      Finset.sum_mul_sq_le_sq_mul_sq S (fun _ => (1 : ℝ)) (fun i => |x i|)
  calc |∑ i ∈ S, ∑ j ∈ S, x i * M i j * x j|
      ≤ μ * (∑ i ∈ S, |x i|) ^ 2 - μ * ∑ i ∈ S, x i ^ 2 := h1.trans h3
    _ ≤ μ * ((S.card : ℝ) * ∑ i ∈ S, x i ^ 2) - μ * ∑ i ∈ S, x i ^ 2 := by
        linarith [mul_le_mul_of_nonneg_left hcs hμ0]
    _ = μ * ((S.card : ℝ) - 1) * ∑ i ∈ S, x i ^ 2 := by ring

end RIPProof
