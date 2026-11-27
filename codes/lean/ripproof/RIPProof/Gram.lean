import RIPProof.Spec

/-!
# From an integer certificate to a failure of the RIP (tex Remark 1, item 18c, Conjecture 1)

For `q ≡ 3 (mod 4)` prime, the Gauss sum `g = ∑ χ(a) e(a/q)` satisfies `g² = -q`, and
`∑ s, χ s F s = g * ∑_{l,m} χ(l-m) x_l conj(x_m)`.
For a *real* vector `v` supported on `S` with `4‖X_S v‖² > q‖v‖²` the vector `x = v + i s X_S v`
(`s² = ‖v‖²/‖X_S v‖²`) then satisfies `|‖Φ x‖² - ‖x‖²| > ‖x‖²/2`, i.e. `δ_S > 1/2`.
The main result is `rip_fails_of_cert`.
-/

open Finset ZMod

namespace RIP

variable (q : ℕ) [hq : Fact q.Prime] (ψ : AddChar (ZMod q) ℂ)

/-- complex-valued quadratic character -/
noncomputable def chic : MulChar (ZMod q) ℂ :=
  (quadraticChar (ZMod q)).ringHomComp (Int.castRingHom ℂ)

lemma chic_apply (a : ZMod q) : chic q a = ((chi q a : ℝ) : ℂ) := by
  simp [chic, chi]

/-- the Gauss sum -/
noncomputable def g : ℂ := gaussSum (chic q) ψ

variable {q} {ψ}

lemma chic_ne_one (hq2 : q ≠ 2) : chic q ≠ 1 := by
  have hF : ringChar (ZMod q) ≠ 2 := by rwa [ZMod.ringChar_zmod_n]
  exact (MulChar.ringHomComp_ne_one_iff (Int.castRingHom ℂ).injective_int).2
    (quadraticChar_ne_one hF)

lemma chic_mul_self {d : ZMod q} (hd : d ≠ 0) : chic q d * chic q d = 1 := by
  rw [chic_apply]
  rcases chi_cases q hd with h | h <;> simp [h]

lemma g_sq (hψ : ψ.IsPrimitive) (hq2 : q ≠ 2) (hneg : quadraticChar (ZMod q) (-1) = -1) : g q ψ ^ 2 = -(q : ℂ) := by
  have h : gaussSum (chic q) ψ ^ 2 = chic q (-1) * (Fintype.card (ZMod q) : ℂ) :=
    gaussSum_sq (chic_ne_one hq2)
      ((quadraticChar_isQuadratic (ZMod q)).comp (Int.castRingHom ℂ)) hψ
  have h1 : g q ψ = gaussSum (chic q) ψ := rfl
  rw [h1, h]
  simp [chic, hneg, ZMod.card]

lemma gauss_shift (hq2 : q ≠ 2) (d : ZMod q) :
    ∑ s, chic q s * ψ (s * d) = chic q d * g q ψ := by
  by_cases hd : d = 0
  · subst hd
    simp only [mul_zero, AddChar.map_zero_eq_one, mul_one, MulChar.map_zero, zero_mul]
    exact MulChar.sum_eq_zero_of_ne_one (chic_ne_one hq2)
  · have hu : IsUnit d := isUnit_iff_ne_zero.2 hd
    have h := gaussSum_mulShift (chic q) ψ hu.unit
    have hs : gaussSum (chic q) (AddChar.mulShift ψ (hu.unit : ZMod q)) =
        ∑ s, chic q s * ψ (s * d) := by
      simp only [gaussSum, AddChar.mulShift_apply, IsUnit.unit_spec]
      exact Finset.sum_congr rfl fun s _ => by rw [mul_comm d s]
    rw [hs] at h
    have h2 : chic q d * g q ψ = chic q d * (chic q d * ∑ s, chic q s * ψ (s * d)) := by
      have : chic q (hu.unit : ZMod q) = chic q d := by simp
      rw [this] at h
      have hg : g q ψ = gaussSum (chic q) ψ := rfl
      rw [hg, ← h]
    rw [h2, ← mul_assoc, chic_mul_self hd, one_mul]

/-- `∑ χ F` as a quadratic form in `x` -/
lemma sum_chi_F (hq2 : q ≠ 2) (x : ZMod q → ℂ) :
    ((∑ s, chi q s * F q ψ x s : ℝ) : ℂ) =
      g q ψ * ∑ l, ∑ m, chic q (l - m) * (x l * (starRingEnd ℂ) (x m)) := by
  push_cast
  have e1 : ∀ s : ZMod q, ((chi q s : ℝ) : ℂ) * (F q ψ x s : ℂ) =
      ∑ l, ∑ m, x l * (starRingEnd ℂ) (x m) * (chic q s * ψ (s * (l - m))) := by
    intro s
    rw [F_expand q ψ, Finset.mul_sum]
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun m _ => ?_
    rw [chic_apply]; ring
  simp_rw [e1]
  have e2 : ∑ s : ZMod q, ∑ l : ZMod q, ∑ m : ZMod q,
      x l * (starRingEnd ℂ) (x m) * (chic q s * ψ (s * (l - m)))
      = ∑ l, ∑ m, x l * (starRingEnd ℂ) (x m) * ∑ s, chic q s * ψ (s * (l - m)) := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun m _ => ?_
    rw [Finset.mul_sum]
  rw [e2, Finset.mul_sum]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun m _ => ?_
  rw [gauss_shift hq2]; ring

/-! ### real skew form -/

/-- the real Legendre matrix `X_{lm} = χ(l-m)` -/
noncomputable def Xr (l m : ZMod q) : ℝ := chi q (l - m)

lemma Xr_skew (hneg : quadraticChar (ZMod q) (-1) = -1) (l m : ZMod q) :
    Xr m l = - Xr l m := by
  unfold Xr chi
  have : m - l = (-1) * (l - m) := by ring
  rw [this, map_mul, hneg]
  push_cast; ring

lemma skew_form_zero (hneg : quadraticChar (ZMod q) (-1) = -1) (a : ZMod q → ℝ) :
    ∑ l, ∑ m, Xr l m * (a l * a m) = 0 := by
  have h : ∑ l, ∑ m, Xr l m * (a l * a m) = ∑ l, ∑ m, Xr m l * (a m * a l) := by
    rw [Finset.sum_comm]
  have h2 : ∑ l, ∑ m, Xr m l * (a m * a l) = - ∑ l, ∑ m, Xr l m * (a l * a m) := by
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun m _ => ?_
    rw [Xr_skew hneg l m]; ring
  linarith

/-- bilinear expansion of the form `B(a + i b)` -/
lemma B_decomp (a b : ZMod q → ℝ) :
    ∑ l, ∑ m, chic q (l - m) *
        (((a l : ℂ) + Complex.I * (b l : ℂ)) * (starRingEnd ℂ) ((a m : ℂ) + Complex.I * (b m : ℂ)))
      = ((∑ l, ∑ m, Xr l m * (a l * a m + b l * b m) : ℝ) : ℂ)
        + Complex.I * ((∑ l, ∑ m, Xr l m * (b l * a m - a l * b m) : ℝ) : ℂ) := by
  push_cast
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun m _ => ?_
  simp only [map_add, map_mul, Complex.conj_ofReal, Complex.conj_I, chic_apply, Xr]
  ring_nf
  simp [Complex.I_sq]
  ring

/-- **Main theorem.** An integer (real) certificate for `X_S` makes the RIP fail with `δ = 1/2`. -/
theorem rip_fails_of_cert (hψ : ψ.IsPrimitive) (hq2 : q ≠ 2)
    (hneg : quadraticChar (ZMod q) (-1) = -1)
    (S : Finset (ZMod q)) (v : ZMod q → ℝ) (hvS : ∀ l ∉ S, v l = 0)
    (hR : 0 < ∑ l, (v l) ^ 2)
    (hcert : (q : ℝ) * ∑ l, (v l) ^ 2 < 4 * ∑ i ∈ S, (∑ m, chi q (i - m) * v m) ^ 2) :
    ∃ x : ZMod q → ℂ, (∀ l ∉ S, x l = 0) ∧ 0 < nrm q x ∧
      (1 / 2) * nrm q x < |energy q ψ x - nrm q x| := by
  classical
  obtain ⟨R, hRdef⟩ : ∃ R : ℝ, R = ∑ l, (v l) ^ 2 := ⟨_, rfl⟩
  rw [← hRdef] at hR hcert
  obtain ⟨u, hu⟩ : ∃ u : ZMod q → ℝ, ∀ i, u i = ∑ m, chi q (i - m) * v m := ⟨_, fun _ => rfl⟩
  simp only [← hu] at hcert
  obtain ⟨w, hw⟩ : ∃ w : ZMod q → ℝ, ∀ i, w i = if i ∈ S then u i else 0 := ⟨_, fun _ => rfl⟩
  obtain ⟨P, hP⟩ : ∃ P : ℝ, P = ∑ i, (w i) ^ 2 := ⟨_, rfl⟩
  have hPS : P = ∑ i ∈ S, (u i) ^ 2 := by
    rw [hP]
    rw [← Finset.sum_subset (Finset.subset_univ S) (f := fun i => (w i) ^ 2)
      (fun i _ hi => by simp [hw, hi])]
    exact Finset.sum_congr rfl fun i hi => by simp [hw, hi]
  have hq0 : (0 : ℝ) < q := q_pos q
  have hqR : 0 < (q : ℝ) * R := mul_pos hq0 hR
  have hPR : (q : ℝ) * R < 4 * P := by rw [hPS]; exact hcert
  have hPpos : 0 < P := by linarith
  obtain ⟨s, hs2⟩ : ∃ s : ℝ, s ^ 2 = R / P := ⟨Real.sqrt (R / P), Real.sq_sqrt (div_nonneg hR.le hPpos.le)⟩
  have hs2' : s ^ 2 * P = R := by rw [hs2]; field_simp
  obtain ⟨x, hx⟩ : ∃ x : ZMod q → ℂ,
      ∀ l, x l = (v l : ℂ) + Complex.I * ((s * w l : ℝ) : ℂ) := ⟨_, fun _ => rfl⟩
  have hnormSq : ∀ a b : ℝ, Complex.normSq ((a : ℂ) + Complex.I * (b : ℂ)) = a ^ 2 + b ^ 2 := by
    intro a b; simp [Complex.normSq_apply]; ring
  have hnrm : nrm q x = 2 * R := by
    unfold nrm
    have : ∀ l, Complex.normSq (x l) = (v l) ^ 2 + s ^ 2 * (w l) ^ 2 := by
      intro l; rw [hx l, hnormSq]; ring
    simp_rw [this]
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← hRdef, ← hP]
    linarith
  have hT1 : ∑ l, ∑ m, Xr l m * (v l * v m + (s * w l) * (s * w m)) = 0 := by
    have e : ∀ l m : ZMod q, Xr l m * (v l * v m + (s * w l) * (s * w m))
        = Xr l m * (v l * v m) + s ^ 2 * (Xr l m * (w l * w m)) := fun l m => by ring
    simp_rw [e, Finset.sum_add_distrib, ← Finset.mul_sum]
    rw [skew_form_zero hneg v, skew_form_zero hneg w]; ring
  have hwu : ∀ l, w l * u l = (w l) ^ 2 := by
    intro l; by_cases hl : l ∈ S <;> simp [hw l, hl, sq]
  have hT2 : ∑ l, ∑ m, Xr l m * ((s * w l) * v m - v l * (s * w m)) = 2 * s * P := by
    have h1 : ∑ l, ∑ m, Xr l m * ((s * w l) * v m) = s * P := by
      have : ∀ l, ∑ m, Xr l m * ((s * w l) * v m) = s * (w l) ^ 2 := by
        intro l
        have e : ∑ m, Xr l m * ((s * w l) * v m) = s * (w l * u l) := by
          rw [hu l]; simp only [Xr]; rw [Finset.mul_sum, Finset.mul_sum]
          exact Finset.sum_congr rfl fun m _ => by ring
        rw [e, hwu]
      simp_rw [this]; rw [← Finset.mul_sum, ← hP]
    have h2 : ∑ l, ∑ m, Xr l m * (v l * (s * w m)) = - (s * P) := by
      rw [Finset.sum_comm]
      have : ∀ m, ∑ l, Xr l m * (v l * (s * w m)) = - (s * (w m) ^ 2) := by
        intro m
        have e : ∑ l, Xr l m * (v l * (s * w m)) = - (s * (w m * u m)) := by
          rw [hu m]; simp only [Xr]
          rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_neg_distrib]
          refine Finset.sum_congr rfl fun l _ => ?_
          have := Xr_skew hneg l m
          simp only [Xr] at this
          rw [this]; ring
        rw [e, hwu]
      simp_rw [this]; rw [Finset.sum_neg_distrib, ← Finset.mul_sum, ← hP]
    have e : ∀ l m : ZMod q, Xr l m * ((s * w l) * v m - v l * (s * w m))
        = Xr l m * ((s * w l) * v m) - Xr l m * (v l * (s * w m)) := fun l m => by ring
    simp_rw [e, Finset.sum_sub_distrib]
    rw [h1, h2]; ring
  have hB : ∑ l, ∑ m, chic q (l - m) * (x l * (starRingEnd ℂ) (x m))
      = Complex.I * ((2 * s * P : ℝ) : ℂ) := by
    have := B_decomp (q := q) v (fun l => s * w l)
    beta_reduce at this
    simp only [hx]
    rw [this, hT1, hT2]; simp
  have hgsq : Complex.normSq (g q ψ) = q := by
    have h := g_sq hψ hq2 hneg
    have h2 : Complex.normSq (g q ψ) ^ 2 = (q : ℝ) ^ 2 := by
      rw [← map_pow, h]; simp [Complex.normSq_neg]; ring
    nlinarith [Complex.normSq_nonneg (g q ψ), hq0]
  have hE := sum_chi_F (q := q) (ψ := ψ) hq2 x
  rw [← energy_sub q ψ hψ x] at hE
  rw [hB] at hE
  obtain ⟨E, hEdef⟩ : ∃ E : ℝ, E = energy q ψ x - nrm q x := ⟨_, rfl⟩
  rw [← hEdef] at hE
  have hE2 := congrArg Complex.normSq hE
  simp only [Complex.normSq_ofReal, map_mul, hgsq, Complex.normSq_I] at hE2
  have hE3 : (q : ℝ) ^ 2 * E ^ 2 = 4 * q * R * P := by
    calc (q : ℝ) ^ 2 * E ^ 2 = (q * E) * (q * E) := by ring
      _ = q * (1 * ((2 * s * P) * (2 * s * P))) := hE2
      _ = 4 * q * (s ^ 2 * P) * P := by ring
      _ = 4 * q * R * P := by rw [hs2']
  refine ⟨x, ?_, ?_, ?_⟩
  · intro l hl
    rw [hx l, hvS l hl, hw l, if_neg hl]; simp
  · rw [hnrm]; linarith
  · rw [← hEdef, hnrm]
    by_contra hcon
    push_neg at hcon
    have h1 : E ^ 2 ≤ R ^ 2 := by nlinarith [abs_nonneg E, sq_abs E]
    have h2 : (q : ℝ) ^ 2 * (R ^ 2 - E ^ 2) ≥ 0 := mul_nonneg (sq_nonneg _) (sub_nonneg.2 h1)
    have h3 := mul_pos hqR (sub_pos.2 hPR)
    nlinarith [h2, h3, hE3]

end RIP
