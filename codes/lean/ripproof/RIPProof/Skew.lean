import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Matrix.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.LinearCombination

open Finset

namespace RIPProof

variable {n : Type*} [Fintype n]

/-- Item 8 of the note (algebraic core): for a skew-symmetric matrix `X`, the bilinear form
`∑ i j, x i * X i j * x j` vanishes. -/
theorem skew_quadForm_eq_zero {R : Type*} [CommRing R] [NoZeroDivisors R] [CharZero R]
    (X : Matrix n n R) (hX : ∀ i j, X j i = - X i j) (x : n → R) :
    ∑ i, ∑ j, x i * X i j * x j = 0 := by
  set S := ∑ i, ∑ j, x i * X i j * x j with hS
  have h : S = -S := by
    calc S = ∑ j, ∑ i, x i * X i j * x j := Finset.sum_comm
      _ = ∑ i, ∑ j, x j * X j i * x i := rfl
      _ = ∑ i, ∑ j, -(x i * X i j * x j) := by
          refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
          rw [hX i j]; ring
      _ = -S := by simp [hS, Finset.sum_neg_distrib]
  have h2 : (2 : R) * S = 0 := by linear_combination h
  rcases mul_eq_zero.mp h2 with h | h
  · exact absurd h two_ne_zero
  · exact h

/-- Item 8 for a Gram matrix of the form `G = 1 + c • X` with `X` skew-symmetric:
the quadratic form of `G` on any vector equals `∑ x i ^ 2`, i.e. `δ = 0`. -/
theorem gram_quadForm_eq {R : Type*} [CommRing R] [NoZeroDivisors R] [CharZero R]
    [DecidableEq n] (X : Matrix n n R) (hX : ∀ i j, X j i = - X i j) (c : R) (x : n → R) :
    ∑ i, ∑ j, x i * (1 + c • X) i j * x j = ∑ i, x i ^ 2 := by
  have h1 : ∀ i j, x i * (1 + c • X) i j * x j
      = x i * (1 : Matrix n n R) i j * x j + c * (x i * X i j * x j) := by
    intro i j; simp [Matrix.add_apply]; ring
  simp_rw [h1, Finset.sum_add_distrib, ← Finset.mul_sum]
  rw [skew_quadForm_eq_zero X hX x]
  simp [Matrix.one_apply, pow_two]

end RIPProof
