import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Algebra.Field.GeomSum

/-!
# Step 2 of formalising Theorem 4: the Fejér/Dirichlet bound

For real `θ` with `sin (θ/2) ≠ 0` and any `k`:
`‖∑_{j<k} exp(i θ j)‖² · sin²(θ/2) ≤ 1`  (`geom_sq_mul_sin_sq_le`).
This is all that tex Lemma `lem:tail` needs from the Fejér kernel (`F ≤ 1/sin²`).

Not yet compiled when written (see `README.md`).
-/

open Complex Finset

namespace RIP

lemma sq_norm_exp_sub_one (θ : ℝ) :
    ‖Complex.exp (θ * Complex.I) - 1‖ ^ 2 = 4 * Real.sin (θ / 2) ^ 2 := by
  rw [Complex.sq_norm, Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin]
  simp only [Complex.normSq_apply, Complex.sub_re, Complex.add_re, Complex.ofReal_re,
    Complex.mul_re, Complex.I_re, Complex.mul_im, Complex.I_im, Complex.sub_im, Complex.add_im,
    Complex.ofReal_im, Complex.one_re, Complex.one_im]
  have h : Real.cos θ = 1 - 2 * Real.sin (θ / 2) ^ 2 := by
    have h2 := Real.cos_two_mul (θ / 2)
    rw [show 2 * (θ / 2) = θ by ring] at h2
    nlinarith [Real.sin_sq_add_cos_sq (θ / 2)]
  nlinarith [Real.sin_sq_add_cos_sq θ, h]

theorem geom_sq_mul_sin_sq_le (θ : ℝ) (k : ℕ) (hs : Real.sin (θ / 2) ≠ 0) :
    ‖∑ j ∈ range k, Complex.exp (((θ * j : ℝ) : ℂ) * Complex.I)‖ ^ 2 * Real.sin (θ / 2) ^ 2 ≤ 1 := by
  set z : ℂ := Complex.exp (θ * Complex.I) with hz
  have hsq := sq_norm_exp_sub_one θ
  have hs2 : 0 < Real.sin (θ / 2) ^ 2 := by positivity
  have hz1 : z ≠ 1 := by
    intro h
    rw [hz] at h
    rw [h, sub_self, norm_zero] at hsq
    nlinarith
  have hterm : ∀ j : ℕ, Complex.exp (((θ * j : ℝ) : ℂ) * Complex.I) = z ^ j := by
    intro j
    rw [hz, ← Complex.exp_nat_mul]
    congr 1
    push_cast; ring
  simp_rw [hterm]
  rw [geom_sum_eq hz1 k]
  have hne : z - 1 ≠ 0 := sub_ne_zero.2 hz1
  have hnz : ‖z‖ = 1 := by rw [hz]; exact Complex.norm_exp_ofReal_mul_I θ
  have h2 : ‖z ^ k - 1‖ ≤ 2 := by
    calc ‖z ^ k - 1‖ ≤ ‖z ^ k‖ + ‖(1 : ℂ)‖ := norm_sub_le _ _
      _ = 2 := by rw [norm_pow, hnz]; simp; norm_num
  have h3 : ‖(z ^ k - 1) / (z - 1)‖ * ‖z - 1‖ = ‖z ^ k - 1‖ := by
    rw [norm_div]
    exact div_mul_cancel₀ _ (norm_ne_zero_iff.2 hne)
  have h4 : (‖(z ^ k - 1) / (z - 1)‖ * ‖z - 1‖) ^ 2 ≤ 4 := by
    rw [h3]; nlinarith [norm_nonneg (z ^ k - 1)]
  have h5 : ‖(z ^ k - 1) / (z - 1)‖ ^ 2 * (4 * Real.sin (θ / 2) ^ 2) ≤ 4 := by
    rw [← hsq]; nlinarith [h4]
  nlinarith [h5]

end RIP
