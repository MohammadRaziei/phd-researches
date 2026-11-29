import RIPProof.Std
import RIPProof.Trig
import RIPProof.Fejer

/-!
# Theorem 4 (runs) — tex item 18, `thm:runs`, formalised without Weil's bound

Let `q` be an odd prime, `ψ = ZMod.stdAddChar`, `1 ≤ k ≤ q`, `1 ≤ w`, `2w < q`, `c ∈ ZMod q`, and suppose
the Legendre symbol is constant `= ε` on the `2w+1` residues `c + d`, `|d| ≤ w`
(`hrun`, in terms of `t = d mod q`: `t ≤ w` or `q ≤ t + w`).  With `x_l = e(-c l / q)` for `l.val < k`:

    k - (4/π) cot(π w / q)  ≤  | ‖Φ x‖² - ‖x‖² |         (`run_bound`),   and  ‖x‖² = k.

Hence `RIPFails q k ψ` as soon as `(4/π) cot(π w / q) < k/2` (`run_fails`).
(The *existence* of such runs — Weil's bound, tex Lemma `lem:weil` — is not formalised.)

Not yet compiled when written (see `README.md`).
-/

open Finset Real

namespace RIP

section
variable (q : ℕ) [hq : Fact q.Prime]

/-- the standard additive character -/
noncomputable abbrev ψs : AddChar (ZMod q) ℂ := ZMod.stdAddChar

/-- test vector `x_l = e(-c l / q)` for `l.val < k`, else `0` -/
noncomputable def xrun (k : ℕ) (c : ZMod q) : ZMod q → ℂ :=
  fun l => if l.val < k then ψs q (-c * l) else 0

lemma sum_zmod_range {M : Type*} [AddCommMonoid M] (g : ZMod q → M) :
    ∑ s, g s = ∑ t ∈ range q, g (t : ZMod q) := by
  refine Finset.sum_nbij ZMod.val (fun s _ => Finset.mem_range.2 (ZMod.val_lt s))
    (fun a _ b _ h => ZMod.val_injective q h) ?_ (fun s _ => by rw [ZMod.natCast_zmod_val])
  intro t ht
  exact ⟨(t : ZMod q), Finset.mem_coe.2 (mem_univ _),
    ZMod.val_cast_of_lt (Finset.mem_range.1 (Finset.mem_coe.1 ht))⟩

lemma sum_val_range (f : ℕ → ℝ) : ∑ s : ZMod q, f s.val = ∑ t ∈ range q, f t := by
  rw [sum_zmod_range q (fun s => f s.val)]
  refine Finset.sum_congr rfl fun t ht => ?_
  rw [ZMod.val_cast_of_lt (Finset.mem_range.1 ht)]

lemma sum_val_shift (c : ZMod q) (f : ℕ → ℝ) :
    ∑ s : ZMod q, f (s - c).val = ∑ t ∈ range q, f t := by
  rw [← sum_val_range q f]
  exact Equiv.sum_comp (Equiv.subRight c) (fun u : ZMod q => f u.val)

lemma nrm_xrun (k : ℕ) (hk : k ≤ q) (c : ZMod q) : nrm q (xrun q k c) = k := by
  unfold nrm
  have h1 : ∀ l : ZMod q, Complex.normSq (xrun q k c l) = if l.val < k then 1 else 0 := by
    intro l
    unfold xrun
    split_ifs with h
    · rw [← Complex.sq_norm, (ψs q).norm_apply]; norm_num
    · simp
  simp_rw [h1]
  rw [sum_val_range q (fun t => if t < k then (1 : ℝ) else 0), Finset.sum_boole]
  have : (range q).filter (fun t => t < k) = range k := by
    ext t; simp only [mem_filter, mem_range]; constructor <;> intro h <;> omega
  rw [this]; simp

lemma y_xrun (k : ℕ) (hk : k ≤ q) (c s : ZMod q) :
    y q (ψs q) (xrun q k c) s = ∑ j ∈ range k, ψs q ((s - c) * (j : ZMod q)) := by
  unfold y
  rw [sum_zmod_range q]
  have h1 : ∀ t ∈ range q, xrun q k c (t : ZMod q) * ψs q (s * (t : ZMod q))
      = if t < k then ψs q ((s - c) * (t : ZMod q)) else 0 := by
    intro t ht
    have hv : ((t : ZMod q)).val = t := ZMod.val_cast_of_lt (mem_range.1 ht)
    unfold xrun
    rw [hv]
    split_ifs with h
    · rw [← AddChar.map_add_eq_mul]; congr 1; ring
    · simp
  rw [Finset.sum_congr rfl h1]
  have hsub := Finset.sum_subset
    (fun t ht => mem_range.2 (lt_of_lt_of_le (mem_range.1 ht) hk) :
      range k ⊆ range q)
    (f := fun t => if t < k then ψs q ((s - c) * (t : ZMod q)) else 0)
    (fun t _ ht => if_neg (fun h => ht (mem_range.2 h)))
  rw [← hsub]
  exact Finset.sum_congr rfl fun t ht => if_pos (mem_range.1 ht)

lemma F_xrun_le (k : ℕ) (hk : k ≤ q) (c s : ZMod q) (ht1 : 1 ≤ (s - c).val) :
    F q (ψs q) (xrun q k c) s * Real.sin (((s - c).val : ℝ) * (π / q)) ^ 2 ≤ 1 := by
  obtain ⟨t, ht⟩ : ∃ t : ℕ, t = (s - c).val := ⟨_, rfl⟩
  rw [← ht] at ht1 ⊢
  have htq : t < q := by rw [ht]; exact ZMod.val_lt _
  have hqpos : (0 : ℝ) < q := q_pos q
  have hst : s - c = ((t : ℕ) : ZMod q) := by rw [ht, ZMod.natCast_zmod_val]
  have hy : y q (ψs q) (xrun q k c) s
      = ∑ j ∈ range k, Complex.exp (((2 * π * t / q * j : ℝ) : ℂ) * Complex.I) := by
    rw [y_xrun q k hk]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hst, ← Nat.cast_mul]
    have h2 := std_apply q ((t * j : ℕ) : ℤ)
    rw [Int.cast_natCast] at h2
    show ZMod.stdAddChar ((t * j : ℕ) : ZMod q) = _
    rw [h2]
    congr 1
    push_cast; ring
  have e : (2 * π * t / q) / 2 = (t : ℝ) * (π / q) := by field_simp
  have h1t : (1 : ℝ) ≤ t := by exact_mod_cast ht1
  have hlt : (t : ℝ) < q := by exact_mod_cast htq
  have hpos : 0 < (t : ℝ) * (π / q) := mul_pos (by linarith) (div_pos pi_pos hqpos)
  have hltpi : (t : ℝ) * (π / q) < π := by
    rw [← mul_div_assoc, div_lt_iff₀ hqpos]; linarith [mul_pos (sub_pos.2 hlt) pi_pos]
  have hs : Real.sin ((2 * π * t / q) / 2) ≠ 0 := by
    rw [e]; exact (sin_pos_of_pos_of_lt_pi hpos hltpi).ne'
  have hfe := geom_sq_mul_sin_sq_le (2 * π * t / q) k hs
  rw [e] at hfe
  unfold F
  rw [hy, ← Complex.sq_norm]
  exact hfe

end

/-! ### the tail sum -/

lemma tail_t (q w : ℕ) [hq : Fact q.Prime] (hq2 : q ≠ 2) (hw1 : 1 ≤ w) (hw2 : 2 * w < q)
    (h : ℝ) (hh : h = π / q) :
    ∑ t ∈ (range q).filter (fun t => w < t ∧ t + w < q), 1 / Real.sin ((t : ℝ) * h) ^ 2
      ≤ 2 * ((q : ℝ) / π) * cotR ((w : ℝ) * h) := by
  have hqpos : (0 : ℝ) < q := q_pos q
  have hhpos : 0 < h := by rw [hh]; exact div_pos pi_pos hqpos
  have hodd : q % 2 = 1 := by
    rcases (Fact.out : q.Prime).eq_two_or_odd with h2 | h2
    · exact absurd h2 hq2
    · exact h2
  obtain ⟨M, hM⟩ : ∃ M : ℕ, q = 2 * M + 1 := ⟨(q - 1) / 2, by omega⟩
  have hMh : (M : ℝ) * h ≤ π / 2 := by
    rw [hh, ← mul_div_assoc, div_le_iff₀ hqpos]
    have hq' : (q : ℝ) = 2 * M + 1 := by exact_mod_cast hM
    rw [hq']
    linarith [pi_pos]
  have hwM : w ≤ M := by omega
  have hmain := csc_sq_tail_le hhpos w M hw1 hwM hMh
  have hqπ : ((q : ℝ) / π) * h = 1 := by rw [hh]; field_simp
  obtain ⟨f, hf⟩ : ∃ f : ℕ → ℝ, ∀ t, f t = 1 / Real.sin ((t : ℝ) * h) ^ 2 := ⟨_, fun _ => rfl⟩
  have hfq : ∀ m : ℕ, f m = ((q : ℝ) / π) * (h / Real.sin ((m : ℝ) * h) ^ 2) := by
    intro m; rw [hf m, ← mul_div_assoc, hqπ]
  have hfnn : ∀ t, 0 ≤ f t := fun t => by rw [hf t]; positivity
  have hIoc : ∑ m ∈ Ioc w M, f m ≤ ((q : ℝ) / π) * cotR ((w : ℝ) * h) := by
    simp_rw [hfq]; rw [← Finset.mul_sum]
    exact mul_le_mul_of_nonneg_left hmain (by positivity)
  simp_rw [← hf]
  have hsplit := Finset.sum_filter_add_sum_filter_not
    ((range q).filter (fun t => w < t ∧ t + w < q)) (fun t => t ≤ M) f
  have h1 : ∑ t ∈ ((range q).filter (fun t => w < t ∧ t + w < q)).filter (fun t => t ≤ M), f t
      ≤ ∑ m ∈ Ioc w M, f m := by
    refine Finset.sum_le_sum_of_subset_of_nonneg ?_ (fun t _ _ => hfnn t)
    intro t ht
    simp only [mem_filter, mem_range, mem_Ioc] at ht ⊢
    omega
  have hsym : ∀ t, t < q → f (q - t) = f t := by
    intro t htq
    rw [hf, hf]
    have : ((q - t : ℕ) : ℝ) * h = π - (t : ℝ) * h := by
      rw [Nat.cast_sub htq.le, hh]; field_simp
    rw [this, Real.sin_pi_sub]
  have hinj : Set.InjOn (fun t => q - t)
      ↑(((range q).filter (fun t => w < t ∧ t + w < q)).filter (fun t => ¬ t ≤ M)) := by
    intro a ha b hb hab
    simp only [coe_filter, mem_filter, mem_range, Set.mem_setOf_eq] at ha hb
    simp only at hab
    omega
  have h2 : ∑ t ∈ ((range q).filter (fun t => w < t ∧ t + w < q)).filter (fun t => ¬ t ≤ M), f t
      ≤ ∑ m ∈ Ioc w M, f m := by
    have e : ∑ t ∈ ((range q).filter (fun t => w < t ∧ t + w < q)).filter (fun t => ¬ t ≤ M), f t
        = ∑ t ∈ ((range q).filter (fun t => w < t ∧ t + w < q)).filter (fun t => ¬ t ≤ M),
            f (q - t) := by
      refine Finset.sum_congr rfl fun t ht => ?_
      simp only [mem_filter, mem_range] at ht
      exact (hsym t ht.1.1).symm
    rw [e, ← Finset.sum_image hinj]
    refine Finset.sum_le_sum_of_subset_of_nonneg ?_ (fun t _ _ => hfnn t)
    intro u hu
    simp only [mem_image, mem_filter, mem_range] at hu
    obtain ⟨t, ⟨⟨htq, hw, htw⟩, htM⟩, rfl⟩ := hu
    simp only [mem_Ioc]; omega
  linarith [hsplit, h1, h2, hIoc]

/-! ### Theorem 4 -/

section
variable (q : ℕ) [hq : Fact q.Prime]

theorem run_bound (k w : ℕ) (hk : k ≤ q) (hw1 : 1 ≤ w) (hw2 : 2 * w < q) (hq2 : q ≠ 2)
    (c : ZMod q) (ε : ℝ) (hε : ε = 1 ∨ ε = -1)
    (hrun : ∀ t : ℕ, t < q → (t ≤ w ∨ q ≤ t + w) → chi q (c + (t : ZMod q)) = ε) :
    (k : ℝ) - (4 / π) * cotR ((w : ℝ) * (π / q))
      ≤ |energy q (ψs q) (xrun q k c) - k| := by
  classical
  have hψ := ZMod.isPrimitive_stdAddChar q
  have hqpos : (0 : ℝ) < q := q_pos q
  have hnrm := nrm_xrun q k hk c
  set x := xrun q k c with hx
  obtain ⟨W, hWdef⟩ : ∃ W : Finset (ZMod q),
      W = univ.filter (fun s => (s - c).val ≤ w ∨ q ≤ (s - c).val + w) := ⟨_, rfl⟩
  have hW : ∀ s ∈ W, chi q s = ε := by
    intro s hs
    rw [hWdef, mem_filter] at hs
    have h1 : s = c + (((s - c).val : ℕ) : ZMod q) := by
      rw [ZMod.natCast_zmod_val]; ring
    rw [h1]
    exact hrun _ (ZMod.val_lt _) hs.2
  have hsum := sum_F q (ψs q) hψ x
  rw [hnrm] at hsum
  -- the tail
  have hsplit := Finset.sum_filter_add_sum_filter_not univ
    (fun s : ZMod q => (s - c).val ≤ w ∨ q ≤ (s - c).val + w) (F q (ψs q) x)
  rw [← hWdef] at hsplit
  have htail : ∑ s ∈ univ.filter (fun s : ZMod q => ¬ ((s - c).val ≤ w ∨ q ≤ (s - c).val + w)),
      F q (ψs q) x s ≤ 2 * ((q : ℝ) / π) * cotR ((w : ℝ) * (π / q)) := by
    have hpt : ∀ s ∈ univ.filter (fun s : ZMod q => ¬ ((s - c).val ≤ w ∨ q ≤ (s - c).val + w)),
        F q (ψs q) x s ≤ 1 / Real.sin (((s - c).val : ℝ) * (π / q)) ^ 2 := by
      intro s hs
      simp only [mem_filter, mem_univ, true_and, not_or, not_le] at hs
      have h1 : 1 ≤ (s - c).val := by omega
      have hsin : 0 < Real.sin (((s - c).val : ℝ) * (π / q)) := by
        have hlt : (((s - c).val : ℕ) : ℝ) < q := by exact_mod_cast ZMod.val_lt _
        have h1r : (1 : ℝ) ≤ ((s - c).val : ℝ) := by exact_mod_cast h1
        apply sin_pos_of_pos_of_lt_pi (mul_pos (by linarith) (div_pos pi_pos hqpos))
        rw [← mul_div_assoc, div_lt_iff₀ hqpos]; linarith [mul_pos (sub_pos.2 hlt) pi_pos]
      have := F_xrun_le q k hk c s h1
      rw [le_div_iff₀ (pow_pos hsin 2)]
      exact this
    refine le_trans (Finset.sum_le_sum hpt) ?_
    have e : ∑ s ∈ univ.filter (fun s : ZMod q => ¬ ((s - c).val ≤ w ∨ q ≤ (s - c).val + w)),
        1 / Real.sin (((s - c).val : ℝ) * (π / q)) ^ 2
        = ∑ s : ZMod q, (fun t : ℕ => if (w < t ∧ t + w < q)
            then 1 / Real.sin ((t : ℝ) * (π / q)) ^ 2 else 0) (s - c).val := by
      rw [Finset.sum_filter]
      refine Finset.sum_congr rfl fun s _ => ?_
      by_cases h : (s - c).val ≤ w ∨ q ≤ (s - c).val + w
      · have : ¬ (w < (s - c).val ∧ (s - c).val + w < q) := by omega
        simp [h, this]
      · have h' : w < (s - c).val ∧ (s - c).val + w < q := by omega
        simp [h, h']
    have hT := tail_t q w hq2 hw1 hw2 (π / q) rfl
    rw [Finset.sum_filter] at hT
    rw [e, sum_val_shift q c (fun t : ℕ => if (w < t ∧ t + w < q)
      then 1 / Real.sin ((t : ℝ) * (π / q)) ^ 2 else 0)]
    exact hT
  have hPW : (q : ℝ) * k - 2 * ((q : ℝ) / π) * cotR ((w : ℝ) * (π / q)) ≤ ∑ s ∈ W, F q (ψs q) x s := by
    linarith [hsplit, hsum, htail]
  have hkey : (q : ℝ) * ((k : ℝ) - (4 / π) * cotR ((w : ℝ) * (π / q)))
      = (q : ℝ) * k - 2 * (2 * ((q : ℝ) / π) * cotR ((w : ℝ) * (π / q))) := by ring
  rcases hε with h1 | h1
  · -- residues: energy ≥ 2k - ...
    have hW1 : ∀ s ∈ W, chi q s = 1 := fun s hs => by rw [hW s hs, h1]
    have hb := bias_pos q (ψs q) x W hW1
    have : (k : ℝ) - (4 / π) * cotR ((w : ℝ) * (π / q)) ≤ energy q (ψs q) x - k := by
      refine le_of_mul_le_mul_left ?_ hqpos
      rw [hkey]
      linarith [hb, hPW]
    exact this.trans (le_abs_self _)
  · have hW1 : ∀ s ∈ W, chi q s = -1 := fun s hs => by rw [hW s hs, h1]
    have hb := bias_neg q (ψs q) hψ x W hW1
    rw [hnrm] at hb
    have : (k : ℝ) - (4 / π) * cotR ((w : ℝ) * (π / q)) ≤ -(energy q (ψs q) x - k) := by
      refine le_of_mul_le_mul_left ?_ hqpos
      rw [hkey]
      linarith [hb, hPW]
    exact this.trans (neg_le_abs _)

theorem run_fails (k w : ℕ) (hk : k ≤ q) (hk1 : 1 ≤ k) (hw1 : 1 ≤ w) (hw2 : 2 * w < q)
    (hq2 : q ≠ 2) (c : ZMod q) (ε : ℝ) (hε : ε = 1 ∨ ε = -1)
    (hrun : ∀ t : ℕ, t < q → (t ≤ w ∨ q ≤ t + w) → chi q (c + (t : ZMod q)) = ε)
    (hsmall : (4 / π) * cotR ((w : ℝ) * (π / q)) < (k : ℝ) / 2) :
    RIPFails q k (ψs q) := by
  classical
  have hnrm := nrm_xrun q k hk c
  have hb := run_bound q k w hk hw1 hw2 hq2 c ε hε hrun
  have hinj : Set.InjOn (fun j : ℕ => (j : ZMod q)) (range k : Set ℕ) := by
    intro a ha b hb' h
    have ha' : a < k := Finset.mem_range.1 (Finset.mem_coe.1 ha)
    have hb'' : b < k := Finset.mem_range.1 (Finset.mem_coe.1 hb')
    have := congrArg ZMod.val h
    rw [ZMod.val_cast_of_lt (lt_of_lt_of_le ha' hk),
      ZMod.val_cast_of_lt (lt_of_lt_of_le hb'' hk)] at this
    exact this
  refine ⟨(range k).image (fun j : ℕ => (j : ZMod q)), ?_, xrun q k c, ?_, ?_, ?_⟩
  · rw [Finset.card_image_of_injOn hinj, Finset.card_range]
  · intro l hl
    by_contra hne
    have hlt : l.val < k := by
      by_contra h; exact hne (by simp [xrun, h])
    exact hl (Finset.mem_image.2 ⟨l.val, Finset.mem_range.2 hlt, ZMod.natCast_zmod_val l⟩)
  · rw [hnrm]; exact_mod_cast hk1
  · rw [hnrm]; linarith

end

end RIP
