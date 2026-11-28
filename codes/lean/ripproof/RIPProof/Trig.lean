import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds

/-!
# Step 1 of formalising Theorem 4 (tex item 18): the cotangent tail bound

For `h = π/q` and `1 ≤ w ≤ M` with `M h ≤ π/2`:
`∑_{m=w+1}^{M} h / sin²(m h) ≤ cot(w h)`  (`csc_sq_tail_le`).
Proof: the one-step inequality `h / sin² b ≤ cot(b-h) - cot b` (`csc_sq_step`, from `h ≤ tan h`),
then telescoping.  This replaces the integral comparison of tex Lemma `lem:tail`.

Not yet compiled when written (see `README.md`).
-/

open Real Finset

namespace RIP

/-- `cot x = cos x / sin x` -/
noncomputable def cotR (x : ℝ) : ℝ := cos x / sin x

theorem csc_sq_step {h b : ℝ} (hh : 0 < h) (hb : h < b) (hb2 : b ≤ π / 2) :
    h / (sin b) ^ 2 ≤ cotR (b - h) - cotR b := by
  have hsb : 0 < sin b := sin_pos_of_pos_of_lt_pi (by linarith) (by linarith [pi_pos])
  have hsa : 0 < sin (b - h) := sin_pos_of_pos_of_lt_pi (by linarith) (by linarith [pi_pos])
  have hsh : 0 < sin h := sin_pos_of_pos_of_lt_pi hh (by linarith [pi_pos])
  have hcb : 0 ≤ cos b := cos_nonneg_of_mem_Icc ⟨by linarith [pi_pos], hb2⟩
  have htan : h * cos h ≤ sin h := by
    have h1 := lt_tan hh (by linarith)
    rw [tan_eq_sin_div_cos] at h1
    have hch : 0 < cos h := cos_pos_of_mem_Ioo ⟨by linarith [pi_pos], by linarith⟩
    rw [lt_div_iff₀ hch] at h1
    linarith
  have hnum : cos (b - h) * sin b - sin (b - h) * cos b = sin h := by
    rw [cos_sub, sin_sub]
    have e : (cos b * cos h + sin b * sin h) * sin b - (sin b * cos h - cos b * sin h) * cos b
        = sin h * (sin b ^ 2 + cos b ^ 2) := by ring
    rw [e, sin_sq_add_cos_sq, mul_one]
  have key : cotR (b - h) - cotR b = sin h / (sin (b - h) * sin b) := by
    unfold cotR
    rw [div_sub_div _ _ hsa.ne' hsb.ne', hnum]
  rw [key, div_le_div_iff₀ (by positivity) (mul_pos hsa hsb)]
  have h1 : h * sin (b - h) ≤ sin h * sin b := by
    rw [sin_sub]
    nlinarith [mul_nonneg hsb.le (sub_nonneg.2 htan), mul_nonneg (mul_nonneg hh.le hcb) hsh.le]
  have h2 := mul_le_mul_of_nonneg_right h1 hsb.le
  nlinarith [h2]

theorem csc_sq_tail {h : ℝ} (hh : 0 < h) (w : ℕ) (hw : 1 ≤ w) :
    ∀ M : ℕ, w ≤ M → (M : ℝ) * h ≤ π / 2 →
      ∑ m ∈ Finset.Ioc w M, h / (sin ((m : ℝ) * h)) ^ 2
        ≤ cotR ((w : ℝ) * h) - cotR ((M : ℝ) * h) := by
  intro M hM
  induction M, hM using Nat.le_induction with
  | base => intro _; simp
  | succ M hwM ih =>
    intro hMh
    have hM1 : 1 ≤ M := le_trans hw hwM
    have hM1r : (1 : ℝ) ≤ M := by exact_mod_cast hM1
    have hcast : ((M + 1 : ℕ) : ℝ) = (M : ℝ) + 1 := by push_cast; ring
    have hMh' : (M : ℝ) * h ≤ π / 2 := by
      rw [hcast] at hMh; nlinarith
    rw [Finset.sum_Ioc_succ_top hwM]
    have hstep := csc_sq_step (h := h) (b := ((M + 1 : ℕ) : ℝ) * h) hh
      (by rw [hcast]; nlinarith) hMh
    have hb : ((M + 1 : ℕ) : ℝ) * h - h = (M : ℝ) * h := by rw [hcast]; ring
    rw [hb] at hstep
    have := ih hMh'
    linarith

theorem csc_sq_tail_le {h : ℝ} (hh : 0 < h) (w M : ℕ) (hw : 1 ≤ w) (hwM : w ≤ M)
    (hM : (M : ℝ) * h ≤ π / 2) :
    ∑ m ∈ Finset.Ioc w M, h / (sin ((m : ℝ) * h)) ^ 2 ≤ cotR ((w : ℝ) * h) := by
  have h1 := csc_sq_tail hh w hw M hwM hM
  have hMr : (1 : ℝ) ≤ M := by exact_mod_cast le_trans hw hwM
  have hMpos : 0 < (M : ℝ) * h := by positivity
  have hc : 0 ≤ cotR ((M : ℝ) * h) := by
    unfold cotR
    exact div_nonneg (cos_nonneg_of_mem_Icc ⟨by linarith [pi_pos], hM⟩)
      (sin_pos_of_pos_of_lt_pi hMpos (by linarith [pi_pos])).le
  linarith

end RIP
