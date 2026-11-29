import Mathlib

/-!
# Lemma (DCT): the squared entries of the orthonormal DCT-II matrix

For `j ≥ 1` the entries are `Ψ_{tj} = sqrt(2/N) · cos(π j (2t+1) / (2N))`, and
`Ψ_{tj}² = (1 + cos(π j (2t+1) / N)) / N`.
-/

namespace Rescue

theorem dct_sq (N : ℝ) (hN : 0 < N) (θ : ℝ) :
    (Real.sqrt (2 / N) * Real.cos θ) ^ 2 = (1 + Real.cos (2 * θ)) / N := by
  have hN' : N ≠ 0 := hN.ne'
  rw [mul_pow, Real.sq_sqrt (div_nonneg (by norm_num) hN.le), Real.cos_sq θ]
  field_simp
  ring

theorem dct_sq_index (N j t : ℕ) (hN : 0 < N) :
    (Real.sqrt (2 / (N : ℝ)) * Real.cos (Real.pi * j * (2 * t + 1) / (2 * N))) ^ 2
      = (1 + Real.cos (Real.pi * j * (2 * t + 1) / N)) / N := by
  have hN' : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hN.ne'
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  have h := dct_sq (N : ℝ) hNpos (Real.pi * j * (2 * t + 1) / (2 * N))
  have h2 : 2 * (Real.pi * j * (2 * t + 1) / (2 * N)) = Real.pi * j * (2 * t + 1) / N := by
    field_simp
    ring
  rw [h2] at h
  exact h

end Rescue
