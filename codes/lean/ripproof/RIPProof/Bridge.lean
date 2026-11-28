import RIPProof.Gram
import Mathlib.Tactic.NormNum.Prime
import RIPCert.Defs
import RIPCert.Q1019
import RIPCert.Q2003
import RIPCert.Q4003
import RIPCert.Q8011

/-!
# Bridge: integer certificates  ⟹  failure of the RIP with δ = 1/2   (tex Conjecture 1, q = 1019, 2003, 4003, 8011)

`RIPCert` (core Lean) checks `q ‖v‖² < 4 ‖X_S v‖²` with a bitmask-based Legendre symbol.
`RIPProof.Gram.rip_fails_of_cert` (Mathlib) turns such an inequality into a vector `x` with
`|‖Φx‖² − ‖x‖²| > ‖x‖²/2` for the Fourier-type matrix `Φ` of Construction 1.
This file connects the two:

* `testBit_sqMask`, `chi_bridge` : the bitmask `sqMask q` detects squares, so `RIPCert.chi` is the
  Legendre symbol `quadraticChar (ZMod q)`;
* `cert_to_fail`                 : generic bridge from the *finite-sum* certificate `CertSum`;
* `q1019_fails`, … `q8011_fails` : the four instances, `k = ⌊q/15⌋`.

`ψ` is an arbitrary primitive additive character (the standard `exp(2πi s/q)` is one).
The kernel computation for `q = 4003, 8011` uses `native_decide`
(adds the axiom `Lean.ofReduceBool`); `q = 1019, 2003` use `decide +kernel`.
-/

open Finset ZMod

namespace RIP

/-! ### 1. the bitmask detects squares -/

lemma bit_iff (m r : ℕ) : ((m >>> r) % 2 == 1) = m.testBit r := by
  rw [Nat.testBit_eq_decide_div_mod_eq, Nat.shiftRight_eq_div_pow]
  exact Bool.eq_iff_iff.2 (by simp)

lemma testBit_sqMask (q r : ℕ) :
    (RIPCert.sqMask q).testBit r = decide (∃ t ∈ List.range q, t * t % q = r) := by
  unfold RIPCert.sqMask
  have key : ∀ (l : List ℕ) (m : ℕ),
      (l.foldl (fun m t => m ||| (1 <<< (t * t % q))) m).testBit r
        = (m.testBit r || decide (∃ t ∈ l, t * t % q = r)) := by
    intro l
    induction l with
    | nil => intro m; simp
    | cons a l ih =>
      intro m
      rw [List.foldl_cons, ih, Bool.eq_iff_iff]
      simp only [Nat.testBit_or, Nat.one_shiftLeft, Nat.testBit_two_pow, Bool.or_eq_true,
        decide_eq_true_eq, List.mem_cons, exists_eq_or_imp]
      tauto
  simpa using key (List.range q) 0

/-- `RIPCert.chi` (bitmask Legendre symbol) is the Legendre symbol of `ZMod q`. -/
lemma chi_bridge {q : ℕ} [Fact q.Prime] (n : ℕ) :
    ((RIPCert.chi q (RIPCert.sqMask q) n : ℤ) : ℝ) = chi q (n : ZMod q) := by
  unfold RIPCert.chi RIP.chi
  by_cases h0 : n % q = 0
  · have h : (n : ZMod q) = 0 := (ZMod.natCast_eq_zero_iff n q).2 (Nat.dvd_of_mod_eq_zero h0)
    simp [h0, h]
  · have hne : (n : ZMod q) ≠ 0 := fun h =>
      h0 (Nat.mod_eq_zero_of_dvd ((ZMod.natCast_eq_zero_iff n q).1 h))
    have hbit : ((RIPCert.sqMask q >>> (n % q)) % 2 == 1) = true ↔ IsSquare (n : ZMod q) := by
      rw [bit_iff, testBit_sqMask]
      simp only [decide_eq_true_eq, List.mem_range]
      constructor
      · rintro ⟨t, _, h⟩
        have h2 := (ZMod.natCast_eq_natCast_iff' (t * t) n q).2 h
        exact ⟨(t : ZMod q), by simpa [Nat.cast_mul] using h2.symm⟩
      · rintro ⟨r, hr⟩
        refine ⟨r.val, ZMod.val_lt r, ?_⟩
        have h2 : ((r.val * r.val : ℕ) : ZMod q) = (n : ZMod q) := by
          simp [hr]
        exact (ZMod.natCast_eq_natCast_iff' _ _ _).1 h2
    by_cases hs : IsSquare (n : ZMod q)
    · have h1 : quadraticChar (ZMod q) n = 1 := (quadraticChar_one_iff_isSquare hne).2 hs
      simp [h0, hbit.2 hs, h1]
    · have h1 : quadraticChar (ZMod q) n = -1 := quadraticChar_neg_one_iff_not_isSquare.2 hs
      have h2 : ¬ ((RIPCert.sqMask q >>> (n % q)) % 2 == 1) = true := fun h => hs (hbit.1 h)
      simp [h0, h2, h1]

/-! ### 2. generic bridge -/

/-- the certificate as finite integer sums (`v j` is the `j`-th entry, `0 ≤ j < k`) -/
def CertSum (q k mask : ℕ) (v : ℕ → ℤ) : Prop :=
  (q : ℤ) * ∑ j ∈ range k, (v j) ^ 2 <
    4 * ∑ i ∈ range k, (∑ j ∈ range k, RIPCert.chi q mask (j + q - i) * v j) ^ 2

/-- the RIP with `δ = 1/2` fails on some `k`-subset `S`:
there is `x` supported on `S` with `|‖Φx‖² - ‖x‖²| > ‖x‖²/2`. -/
def RIPFails (q k : ℕ) [Fact q.Prime] (ψ : AddChar (ZMod q) ℂ) : Prop :=
  ∃ S : Finset (ZMod q), S.card = k ∧ ∃ x : ZMod q → ℂ, (∀ l ∉ S, x l = 0) ∧ 0 < nrm q x ∧
    (1 / 2) * nrm q x < |energy q ψ x - nrm q x|

theorem cert_to_fail (q k : ℕ) [Fact q.Prime] (hq3 : q % 4 = 3) (hk : k ≤ q)
    (v : ℕ → ℤ) (hv : 0 < ∑ j ∈ range k, (v j) ^ 2)
    (hc : CertSum q k (RIPCert.sqMask q) v)
    (ψ : AddChar (ZMod q) ℂ) (hψ : ψ.IsPrimitive) : RIPFails q k ψ := by
  classical
  have hq2 : q ≠ 2 := by omega
  have hneg : quadraticChar (ZMod q) (-1) = -1 := by
    have hF : ringChar (ZMod q) ≠ 2 := by rwa [ZMod.ringChar_zmod_n]
    rw [quadraticChar_neg_one hF, ZMod.card q]
    exact ZMod.χ₄_nat_three_mod_four hq3
  have hlt : ∀ j, j < k → j < q := fun j hj => lt_of_lt_of_le hj hk
  have hval : ∀ j, j < k → ((j : ZMod q)).val = j := fun j hj => ZMod.val_cast_of_lt (hlt j hj)
  have hinj : Set.InjOn (fun j : ℕ => (j : ZMod q)) (range k : Set ℕ) := by
    intro a ha b hb h
    have ha' : a < k := Finset.mem_range.1 (Finset.mem_coe.1 ha)
    have hb' : b < k := Finset.mem_range.1 (Finset.mem_coe.1 hb)
    have := congrArg ZMod.val h
    simpa [hval a ha', hval b hb'] using this
  set S : Finset (ZMod q) := (range k).image (fun j : ℕ => (j : ZMod q)) with hS
  have hcard : S.card = k := by
    rw [hS, Finset.card_image_of_injOn hinj, Finset.card_range]
  let V : ZMod q → ℝ := fun a => if a.val < k then (v a.val : ℝ) else 0
  have hVj : ∀ j, j < k → V (j : ZMod q) = (v j : ℝ) := by
    intro j hj; simp [V, hval j hj, hj]
  have hVS : ∀ l ∉ S, V l = 0 := by
    intro l hl
    by_contra hne
    have hl' : l.val < k := by
      by_contra h; exact hne (by simp [V, h])
    exact hl (Finset.mem_image.2 ⟨l.val, Finset.mem_range.2 hl', ZMod.natCast_zmod_val l⟩)
  have hsumS : ∀ f : ZMod q → ℝ, (∀ l ∉ S, f l = 0) →
      ∑ l, f l = ∑ j ∈ range k, f (j : ZMod q) := by
    intro f hf
    rw [← Finset.sum_subset (Finset.subset_univ S) (fun l _ hl => hf l hl), hS,
      Finset.sum_image hinj]
  have hR : ∑ l, (V l) ^ 2 = ∑ j ∈ range k, ((v j : ℝ)) ^ 2 := by
    rw [hsumS (fun l => (V l) ^ 2) (fun l hl => by simp [hVS l hl])]
    exact Finset.sum_congr rfl fun j hj => by rw [hVj j (Finset.mem_range.1 hj)]
  have hrow : ∀ j, j < k → ∑ m, chi q ((j : ZMod q) - m) * V m
      = - ∑ l ∈ range k, ((RIPCert.chi q (RIPCert.sqMask q) (l + q - j) : ℤ) : ℝ) * (v l : ℝ) := by
    intro j hj
    rw [hsumS (fun m => chi q ((j : ZMod q) - m) * V m) (fun m hm => by simp [hVS m hm])]
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun l hl => ?_
    have hl' := Finset.mem_range.1 hl
    rw [hVj l hl', chi_bridge]
    have hcast : (((l + q - j : ℕ)) : ZMod q) = (l : ZMod q) - (j : ZMod q) := by
      rw [Nat.cast_sub (by omega), Nat.cast_add, ZMod.natCast_self]; ring
    rw [hcast]
    have hsk := Xr_skew hneg (j : ZMod q) (l : ZMod q)
    simp only [Xr] at hsk
    rw [hsk]; ring
  have hcR : (q : ℝ) * ∑ l, (V l) ^ 2 <
      4 * ∑ i ∈ S, (∑ m, chi q (i - m) * V m) ^ 2 := by
    have h' := (Int.cast_lt (R := ℝ)).2 hc
    push_cast at h'
    have e : ∑ j ∈ range k, (∑ m, chi q ((j : ZMod q) - m) * V m) ^ 2
        = ∑ j ∈ range k, (∑ l ∈ range k,
            ((RIPCert.chi q (RIPCert.sqMask q) (l + q - j) : ℤ) : ℝ) * (v l : ℝ)) ^ 2 :=
      Finset.sum_congr rfl fun j hj => by rw [hrow j (Finset.mem_range.1 hj), neg_sq]
    rw [hR, hS, Finset.sum_image hinj, e]
    exact h'
  have hRpos : 0 < ∑ l, (V l) ^ 2 := by
    rw [hR]; exact_mod_cast hv
  exact ⟨S, hcard, rip_fails_of_cert hψ hq2 hneg S V hVS hRpos hcR⟩

/-! ### 3. the four instances (`k = ⌊q/15⌋`) -/

instance : Fact (Nat.Prime 1019) := ⟨by norm_num⟩
instance : Fact (Nat.Prime 2003) := ⟨by norm_num⟩
instance : Fact (Nat.Prime 4003) := ⟨by norm_num⟩
instance : Fact (Nat.Prime 8011) := ⟨by norm_num⟩

theorem q1019_fails (ψ : AddChar (ZMod 1019) ℂ) (hψ : ψ.IsPrimitive) : RIPFails 1019 67 ψ := by
  refine cert_to_fail 1019 67 (by norm_num) (by norm_num)
    (fun j => RIPCert.v1019.getD j 0) ?_ ?_ ψ hψ
  · decide +kernel
  · have hm : RIPCert.mask1019 = RIPCert.sqMask 1019 :=
      (RIPCert.Cert_sound RIPCert.cert_1019).2.2.2.2.1
    rw [← hm]; unfold CertSum; decide +kernel

theorem q2003_fails (ψ : AddChar (ZMod 2003) ℂ) (hψ : ψ.IsPrimitive) : RIPFails 2003 133 ψ := by
  refine cert_to_fail 2003 133 (by norm_num) (by norm_num)
    (fun j => RIPCert.v2003.getD j 0) ?_ ?_ ψ hψ
  · decide +kernel
  · have hm : RIPCert.mask2003 = RIPCert.sqMask 2003 :=
      (RIPCert.Cert_sound RIPCert.cert_2003).2.2.2.2.1
    rw [← hm]; unfold CertSum; decide +kernel

theorem q4003_fails (ψ : AddChar (ZMod 4003) ℂ) (hψ : ψ.IsPrimitive) : RIPFails 4003 266 ψ := by
  refine cert_to_fail 4003 266 (by norm_num) (by norm_num)
    (fun j => RIPCert.v4003.getD j 0) ?_ ?_ ψ hψ
  · native_decide
  · have hm : RIPCert.mask4003 = RIPCert.sqMask 4003 :=
      (RIPCert.Cert_sound RIPCert.cert_4003).2.2.2.2.1
    rw [← hm]; unfold CertSum; native_decide

theorem q8011_fails (ψ : AddChar (ZMod 8011) ℂ) (hψ : ψ.IsPrimitive) : RIPFails 8011 534 ψ := by
  refine cert_to_fail 8011 534 (by norm_num) (by norm_num)
    (fun j => RIPCert.v8011.getD j 0) ?_ ?_ ψ hψ
  · native_decide
  · have hm : RIPCert.mask8011 = RIPCert.sqMask 8011 :=
      (RIPCert.Cert_sound RIPCert.cert_8011).2.2.2.2.1
    rw [← hm]; unfold CertSum; native_decide

end RIP

-- sanity: run `#print axioms RIP.q1019_fails` (expected: propext, Classical.choice, Quot.sound)
