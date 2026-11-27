import Mathlib.NumberTheory.GaussSum
import Mathlib.NumberTheory.LegendreSymbol.QuadraticChar.Basic

/-!
# Spectral identity and spectral-bias bounds (tex items 17a, 18)

For an odd prime `q` let `Φ` be the Fourier-type matrix of Construction 1: rows indexed by `s = 0`
(weight `1/√q`) and by the quadratic residues `s` (weight `√(2/q)`), entries `e(s l / q)`.
For `x : ZMod q → ℂ` put `y s = ∑ l, x l * e(s l / q)` and `F s = ‖y s‖²`.

Proved here (no `sorry`):
* `sum_F`        : Parseval, `∑ s, F s = q ∑ l, ‖x l‖²`;
* `energy_eq`    : `q * ‖Φ x‖² = ∑ s, (1 + χ s) F s`;
* `energy_sub`   : `q * (‖Φ x‖² - ‖x‖²) = ∑ s, χ s * F s`  (tex Lemma `lem:spec`);
* `bias_pos`, `bias_neg` : tex Proposition `prop:bias` (without the final division).
-/

open Finset ZMod Classical

namespace RIP

variable (q : ℕ) [hq : Fact q.Prime] (ψ : AddChar (ZMod q) ℂ)

instance instNeZeroQ : NeZero q := ⟨hq.out.ne_zero⟩

-- NOTE: `ψ` is an arbitrary additive character; the theorems that need it to be *primitive*
-- take `hψ : ψ.IsPrimitive`.  The standard `ψ s = exp(2πi s/q)` is primitive
-- (`ZMod.isPrimitive_stdAddChar`, in `Mathlib.Analysis.Fourier.ZMod`, not imported here).

/-- `y x s = ∑ l, x l * e(s l / q)` -/
noncomputable def y (x : ZMod q → ℂ) (s : ZMod q) : ℂ := ∑ l, x l * ψ (s * l)

/-- power spectrum `F = |y|²` -/
noncomputable def F (x : ZMod q → ℂ) (s : ZMod q) : ℝ := Complex.normSq (y q ψ x s)

/-- the Legendre symbol as a real number -/
noncomputable def chi (a : ZMod q) : ℝ := ((quadraticChar (ZMod q) a : ℤ) : ℝ)

/-- `‖x‖²` -/
noncomputable def nrm (x : ZMod q → ℂ) : ℝ := ∑ l, Complex.normSq (x l)

/-- `‖Φ x‖²`: row `0` has weight `1/q`, each residue row has weight `2/q` (squared weights). -/
noncomputable def energy (x : ZMod q → ℂ) : ℝ :=
  (1 / (q : ℝ)) * F q ψ x 0 + (2 / (q : ℝ)) * ∑ s ∈ univ.filter (fun s => chi q s = 1), F q ψ x s

lemma chi_zero : chi q 0 = 0 := by simp [chi, quadraticChar_zero]

lemma chi_cases {a : ZMod q} (ha : a ≠ 0) : chi q a = 1 ∨ chi q a = -1 := by
  rcases quadraticChar_dichotomy ha with h | h <;> simp [chi, h]

lemma chi_le_one (a : ZMod q) : chi q a ≤ 1 := by
  by_cases h : a = 0
  · subst h; simp [chi_zero]
  · rcases chi_cases q h with h | h <;> simp [h]

lemma neg_one_le_chi (a : ZMod q) : -1 ≤ chi q a := by
  by_cases h : a = 0
  · subst h; simp [chi_zero]
  · rcases chi_cases q h with h | h <;> simp [h]

lemma F_nonneg (x : ZMod q → ℂ) (s : ZMod q) : 0 ≤ F q ψ x s := Complex.normSq_nonneg _

lemma q_pos : (0 : ℝ) < q := by exact_mod_cast hq.out.pos

/-- `q ‖Φ x‖² = ∑ s, (1 + χ s) F s`. -/
theorem energy_eq (x : ZMod q → ℂ) :
    (q : ℝ) * energy q ψ x = ∑ s, (1 + chi q s) * F q ψ x s := by
  have hq0 : (q : ℝ) ≠ 0 := (q_pos q).ne'
  have key : ∀ s : ZMod q, (1 + chi q s) * F q ψ x s =
      (if s = 0 then F q ψ x s else 0) + (if chi q s = 1 then 2 * F q ψ x s else 0) := by
    intro s
    by_cases h0 : s = 0
    · subst h0; simp [chi_zero]
    · rcases chi_cases q h0 with h | h
      · rw [if_neg h0, if_pos h, h]; ring
      · rw [if_neg h0, if_neg (by rw [h]; norm_num), h]; ring
  simp_rw [key]
  rw [Finset.sum_add_distrib, Finset.sum_ite_eq' univ (0 : ZMod q), if_pos (mem_univ _),
    ← Finset.sum_filter, ← Finset.mul_sum]
  unfold energy
  rw [mul_add, ← mul_assoc, ← mul_assoc]
  have h1 : (q : ℝ) * (1 / q) = 1 := by field_simp
  have h2 : (q : ℝ) * (2 / q) = 2 := by field_simp
  rw [h1, h2]; ring

/-- expansion of the spectrum as a double sum (complex-valued). -/
theorem F_expand (x : ZMod q → ℂ) (s : ZMod q) : (F q ψ x s : ℂ) =
    ∑ l, ∑ m, x l * (starRingEnd ℂ) (x m) * ψ (s * (l - m)) := by
  unfold F
  rw [← Complex.mul_conj]
  unfold y
  rw [map_sum (starRingEnd ℂ), Finset.sum_mul_sum]
  refine Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun m _ => ?_
  rw [map_mul (starRingEnd ℂ), ← AddChar.map_neg_eq_conj]
  have : ψ (s * (l - m)) = ψ (s * l) * ψ (-(s * m)) := by
    rw [← AddChar.map_add_eq_mul]; congr 1; ring
  rw [this]; ring

/-- Parseval. -/
theorem sum_F (hψ : ψ.IsPrimitive) (x : ZMod q → ℂ) : ∑ s, F q ψ x s = q * nrm q x := by
  have hprim := hψ
  have h := F_expand q ψ x
  have h2 : ((∑ s, F q ψ x s : ℝ) : ℂ) = ((q * nrm q x : ℝ) : ℂ) := by
    push_cast
    simp_rw [h]
    have e1 : ∑ s : ZMod q, ∑ l : ZMod q, ∑ m : ZMod q,
        x l * (starRingEnd ℂ) (x m) * ψ (s * (l - m))
        = ∑ l, ∑ m, x l * (starRingEnd ℂ) (x m) * ∑ s, ψ (s * (l - m)) := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun l _ => ?_
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun m _ => ?_
      rw [Finset.mul_sum]
    rw [e1]
    have e2 : ∀ l m : ZMod q, ∑ s, ψ (s * (l - m)) = if l - m = 0 then (q : ℂ) else 0 := by
      intro l m
      have := AddChar.sum_mulShift (ψ := ψ) (l - m) hprim
      simpa [ZMod.card] using this
    simp_rw [e2]
    simp only [mul_ite, mul_zero, sub_eq_zero, Finset.sum_ite_eq, mem_univ, ↓reduceIte]
    simp only [nrm]
    push_cast
    simp only [Complex.mul_conj, Finset.mul_sum]
    refine Finset.sum_congr rfl fun l _ => ?_
    first | ring | (simp [Complex.mul_conj]; ring)
  exact_mod_cast h2

/-- `q (‖Φ x‖² - ‖x‖²) = ∑ s, χ s F s`  (tex Lemma `lem:spec`). -/
theorem energy_sub (hψ : ψ.IsPrimitive) (x : ZMod q → ℂ) :
    (q : ℝ) * (energy q ψ x - nrm q x) = ∑ s, chi q s * F q ψ x s := by
  have h1 := energy_eq q ψ x
  have h2 := sum_F q ψ hψ x
  have : ∑ s, (1 + chi q s) * F q ψ x s = ∑ s, F q ψ x s + ∑ s, chi q s * F q ψ x s := by
    rw [← Finset.sum_add_distrib]; refine Finset.sum_congr rfl fun s _ => by ring
  linarith

/-- tex Proposition `prop:bias`, case `ε = +1`: `2 P ≤ q ‖Φ x‖²`. -/
theorem bias_pos (x : ZMod q → ℂ) (W : Finset (ZMod q)) (hW : ∀ s ∈ W, chi q s = 1) :
    2 * ∑ s ∈ W, F q ψ x s ≤ (q : ℝ) * energy q ψ x := by
  rw [energy_eq]
  have h1 : ∑ s ∈ W, (1 + chi q s) * F q ψ x s = 2 * ∑ s ∈ W, F q ψ x s := by
    rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun s hs => by rw [hW s hs]; ring
  rw [← h1]
  refine Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ W) fun s _ _ => ?_
  exact mul_nonneg (by linarith [neg_one_le_chi q s]) (F_nonneg q ψ x s)

/-- tex Proposition `prop:bias`, case `ε = -1`: `q ‖Φ x‖² ≤ 2 (q‖x‖² - P)`. -/
theorem bias_neg (hψ : ψ.IsPrimitive) (x : ZMod q → ℂ) (W : Finset (ZMod q)) (hW : ∀ s ∈ W, chi q s = -1) :
    (q : ℝ) * energy q ψ x ≤ 2 * ((q : ℝ) * nrm q x - ∑ s ∈ W, F q ψ x s) := by
  rw [energy_eq, ← sum_F q ψ hψ]
  rw [← Finset.sum_add_sum_compl W (fun s => (1 + chi q s) * F q ψ x s),
    ← Finset.sum_add_sum_compl W (fun s => F q ψ x s)]
  have h0 : ∑ s ∈ W, (1 + chi q s) * F q ψ x s = 0 :=
    Finset.sum_eq_zero fun s hs => by rw [hW s hs]; ring
  have h1 : ∑ s ∈ Wᶜ, (1 + chi q s) * F q ψ x s ≤ 2 * ∑ s ∈ Wᶜ, F q ψ x s := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun s _ => ?_
    nlinarith [mul_nonneg (sub_nonneg.2 (chi_le_one q s)) (F_nonneg q ψ x s)]
  linarith

end RIP
