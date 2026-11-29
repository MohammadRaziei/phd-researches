import Mathlib

/-!
# Theorem 1, Corollary 1 and Proposition 3 (stationary points of the residual-scaled threshold)

Everything is stated in coordinates.  `A : m → ι → ℝ` is the sampling operator in the
coefficient domain, `(A x)_i = ∑_j A i j * x j` and `(Aᵀ r)_j = ∑_i A i j * r i`.

* `FrameLower A Sg a` says `a ≤ λ_min (F_Sg)`, i.e. `a ‖ε‖² ≤ ‖A ε‖²` for every `ε`
  supported in `Sg`.
* A coefficient vector `c` with support `S` is *stationary* when
  `(Aᵀ r)_j = 0` for `j ∈ S` and `|(Aᵀ r)_j| ≤ κ ‖r‖` for `j ∉ S`, where `r = y - A c`.
  Here `y = A c⋆` (noise free), so `r = A (c⋆ - c)`; this is the hypothesis `hr`.
* `κ` stands for `κ_ν = ν sqrt(2 (1 - p) ln N / N)`.  The theorems hold for every `κ`.
-/

open Finset

namespace Rescue

section
variable {m ι : Type*} [Fintype m] [Fintype ι] [DecidableEq ι]

/-- `(A x)_i`. -/
def mulVec' (A : m → ι → ℝ) (x : ι → ℝ) (i : m) : ℝ := ∑ j, A i j * x j

/-- `(Aᵀ r)_j`. -/
def tmulVec (A : m → ι → ℝ) (r : m → ℝ) (j : ι) : ℝ := ∑ i, A i j * r i

/-- Lower frame bound `a ≤ λ_min(F_Sg)` on the support `Sg`. -/
def FrameLower (A : m → ι → ℝ) (Sg : Finset ι) (a : ℝ) : Prop :=
  ∀ ε : ι → ℝ, (∀ j, j ∉ Sg → ε j = 0) → a * ∑ j, ε j ^ 2 ≤ ∑ i, (mulVec' A ε i) ^ 2

omit [DecidableEq ι] in
/-- `‖r‖² = ⟨Aᵀ r, ε⟩` when `r = A ε`. -/
theorem sum_sq_eq_inner (A : m → ι → ℝ) (ε : ι → ℝ) (r : m → ℝ)
    (hr : ∀ i, r i = mulVec' A ε i) :
    ∑ i, r i ^ 2 = ∑ j, tmulVec A r j * ε j := by
  unfold tmulVec
  calc ∑ i, r i ^ 2 = ∑ i, r i * mulVec' A ε i := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [← hr i]; ring
    _ = ∑ i, ∑ j, A i j * r i * ε j := by
        refine Finset.sum_congr rfl fun i _ => ?_
        unfold mulVec'
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun j _ => ?_
        ring
    _ = ∑ j, ∑ i, A i j * r i * ε j := Finset.sum_comm
    _ = ∑ j, (∑ i, A i j * r i) * ε j := by
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [Finset.sum_mul]

/-- **Theorem 1.**  A stationary point whose support `S` lies inside `Sg = supp c⋆` and
which misses the nonempty set `T = Sg \ S` satisfies the three bounds below. -/
theorem stationary_bound
    (A : m → ι → ℝ) (cs c : ι → ℝ) (Sg S : Finset ι) (κ a : ℝ) (ha : 0 < a)
    (hframe : FrameLower A Sg a)
    (hSg : ∀ j, j ∈ Sg ↔ cs j ≠ 0) (hSsub : S ⊆ Sg) (hcS : ∀ j, j ∉ S → c j = 0)
    (r : m → ℝ) (hr : ∀ i, r i = mulVec' A (fun j => cs j - c j) i)
    (hstat1 : ∀ j ∈ S, tmulVec A r j = 0)
    (hstat2 : ∀ j, j ∉ S → |tmulVec A r j| ≤ κ * Real.sqrt (∑ i, r i ^ 2))
    (hT : (Sg \ S).Nonempty) :
    a * ∑ j ∈ Sg \ S, cs j ^ 2 ≤ κ ^ 2 * (∑ j ∈ Sg \ S, |cs j|) ^ 2 ∧
    (∑ j ∈ Sg \ S, |cs j|) ^ 2 ≤ ((Sg \ S).card : ℝ) * ∑ j ∈ Sg \ S, cs j ^ 2 ∧
    a ≤ κ ^ 2 * ((Sg \ S).card : ℝ) := by
  obtain ⟨ε, hε⟩ : ∃ ε : ι → ℝ, ε = fun j => cs j - c j := ⟨_, rfl⟩
  have hr' : ∀ i, r i = mulVec' A ε i := by
    intro i
    rw [hε]
    exact hr i
  have hε0 : ∀ j, j ∉ Sg → ε j = 0 := by
    intro j hj
    have h1 : cs j = 0 := by
      by_contra h
      exact hj ((hSg j).2 h)
    have h2 : c j = 0 := hcS j (fun hjS => hj (hSsub hjS))
    rw [hε]
    simp [h1, h2]
  have hεS : ∀ j, j ∉ S → ε j = cs j := by
    intro j hjS
    rw [hε]
    simp [hcS j hjS]
  generalize hTdef : Sg \ S = T at hT ⊢
  generalize hRdef : Real.sqrt (∑ i, r i ^ 2) = R at hstat2
  have hmemT : ∀ j, j ∈ T ↔ j ∈ Sg ∧ j ∉ S := by
    intro j
    rw [← hTdef]
    exact Finset.mem_sdiff
  have hR2 : R ^ 2 = ∑ i, r i ^ 2 := by
    rw [← hRdef]
    exact Real.sq_sqrt (Finset.sum_nonneg fun i _ => sq_nonneg _)
  have hR0 : 0 ≤ R := by
    rw [← hRdef]
    exact Real.sqrt_nonneg _
  -- ‖r‖² = ⟨Aᵀ r, ε⟩ = ∑_{j ∈ T} (Aᵀ r)_j c⋆_j
  have hinner : ∑ i, r i ^ 2 = ∑ j, tmulVec A r j * ε j := sum_sq_eq_inner A ε r hr'
  have hsumT : ∑ j, tmulVec A r j * ε j = ∑ j ∈ T, tmulVec A r j * cs j := by
    have h1 : ∑ j ∈ T, tmulVec A r j * ε j = ∑ j, tmulVec A r j * ε j := by
      refine Finset.sum_subset (Finset.subset_univ T) ?_
      intro j _ hjT
      by_cases hjS : j ∈ S
      · rw [hstat1 j hjS, zero_mul]
      · have hjSg : j ∉ Sg := fun hSgj => hjT ((hmemT j).2 ⟨hSgj, hjS⟩)
        rw [hε0 j hjSg, mul_zero]
    have h2 : ∑ j ∈ T, tmulVec A r j * ε j = ∑ j ∈ T, tmulVec A r j * cs j := by
      refine Finset.sum_congr rfl fun j hj => ?_
      rw [hεS j ((hmemT j).1 hj).2]
    exact h1.symm.trans h2
  have hbound : ∑ j ∈ T, tmulVec A r j * cs j ≤ κ * R * ∑ j ∈ T, |cs j| := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun j hj => ?_
    have hjS : j ∉ S := ((hmemT j).1 hj).2
    calc tmulVec A r j * cs j ≤ |tmulVec A r j * cs j| := le_abs_self _
      _ = |tmulVec A r j| * |cs j| := abs_mul _ _
      _ ≤ (κ * R) * |cs j| :=
          mul_le_mul_of_nonneg_right (hstat2 j hjS) (abs_nonneg _)
  have hRsq : R ^ 2 ≤ κ * R * ∑ j ∈ T, |cs j| := by
    calc R ^ 2 = ∑ i, r i ^ 2 := hR2
      _ = ∑ j, tmulVec A r j * ε j := hinner
      _ = ∑ j ∈ T, tmulVec A r j * cs j := hsumT
      _ ≤ κ * R * ∑ j ∈ T, |cs j| := hbound
  -- lower frame bound
  have hfr : a * ∑ j, ε j ^ 2 ≤ ∑ i, r i ^ 2 := by
    calc a * ∑ j, ε j ^ 2 ≤ ∑ i, (mulVec' A ε i) ^ 2 := hframe ε hε0
      _ = ∑ i, r i ^ 2 := Finset.sum_congr rfl fun i _ => by rw [hr' i]
  have hεT : ∑ j ∈ T, cs j ^ 2 ≤ ∑ j, ε j ^ 2 := by
    calc ∑ j ∈ T, cs j ^ 2 = ∑ j ∈ T, ε j ^ 2 := by
          refine Finset.sum_congr rfl fun j hj => ?_
          rw [hεS j ((hmemT j).1 hj).2]
      _ ≤ ∑ j, ε j ^ 2 :=
          Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ T)
            (fun j _ _ => sq_nonneg _)
  have hlow : a * ∑ j ∈ T, cs j ^ 2 ≤ R ^ 2 := by
    calc a * ∑ j ∈ T, cs j ^ 2 ≤ a * ∑ j, ε j ^ 2 := mul_le_mul_of_nonneg_left hεT ha.le
      _ ≤ ∑ i, r i ^ 2 := hfr
      _ = R ^ 2 := hR2.symm
  have hpos : 0 < ∑ j ∈ T, cs j ^ 2 := by
    refine Finset.sum_pos (fun j hj => ?_) hT
    have h := (hSg j).1 ((hmemT j).1 hj).1
    positivity
  have hRpos : 0 < R := by
    by_contra h
    have h0 : R = 0 := le_antisymm (not_lt.1 h) hR0
    rw [h0] at hlow
    have := mul_pos ha hpos
    nlinarith
  have hRB : R ≤ κ * ∑ j ∈ T, |cs j| := by
    have h : R * R ≤ (κ * ∑ j ∈ T, |cs j|) * R := by nlinarith [hRsq]
    exact le_of_mul_le_mul_right h hRpos
  have h1 : a * ∑ j ∈ T, cs j ^ 2 ≤ κ ^ 2 * (∑ j ∈ T, |cs j|) ^ 2 := by
    calc a * ∑ j ∈ T, cs j ^ 2 ≤ R ^ 2 := hlow
      _ ≤ (κ * ∑ j ∈ T, |cs j|) ^ 2 := by
          nlinarith [mul_self_le_mul_self hR0 hRB]
      _ = κ ^ 2 * (∑ j ∈ T, |cs j|) ^ 2 := by ring
  have hcs : (∑ j ∈ T, |cs j|) ^ 2 ≤ (T.card : ℝ) * ∑ j ∈ T, cs j ^ 2 := by
    have := Finset.sum_mul_sq_le_sq_mul_sq T (fun _ => (1 : ℝ)) (fun j => |cs j|)
    simpa [sq_abs] using this
  refine ⟨h1, hcs, ?_⟩
  have h3 : a * ∑ j ∈ T, cs j ^ 2 ≤ (κ ^ 2 * (T.card : ℝ)) * ∑ j ∈ T, cs j ^ 2 := by
    calc a * ∑ j ∈ T, cs j ^ 2 ≤ κ ^ 2 * (∑ j ∈ T, |cs j|) ^ 2 := h1
      _ ≤ κ ^ 2 * ((T.card : ℝ) * ∑ j ∈ T, cs j ^ 2) :=
          mul_le_mul_of_nonneg_left hcs (sq_nonneg κ)
      _ = (κ ^ 2 * (T.card : ℝ)) * ∑ j ∈ T, cs j ^ 2 := by ring
  exact le_of_mul_le_mul_right h3 hpos

/-- **Theorem 1, case `T = ∅`.**  A stationary point with `Sg ⊆ S` equals `c⋆`. -/
theorem stationary_exact
    (A : m → ι → ℝ) (cs c : ι → ℝ) (Sg S : Finset ι) (a : ℝ) (ha : 0 < a)
    (hframe : FrameLower A Sg a)
    (hSg : ∀ j, j ∈ Sg ↔ cs j ≠ 0) (hSsub : S ⊆ Sg) (hcS : ∀ j, j ∉ S → c j = 0)
    (r : m → ℝ) (hr : ∀ i, r i = mulVec' A (fun j => cs j - c j) i)
    (hstat1 : ∀ j ∈ S, tmulVec A r j = 0)
    (hT : Sg \ S = ∅) :
    ∀ j, c j = cs j := by
  obtain ⟨ε, hε⟩ : ∃ ε : ι → ℝ, ε = fun j => cs j - c j := ⟨_, rfl⟩
  have hr' : ∀ i, r i = mulVec' A ε i := by
    intro i
    rw [hε]
    exact hr i
  have hε0 : ∀ j, j ∉ Sg → ε j = 0 := by
    intro j hj
    have h1 : cs j = 0 := by
      by_contra h
      exact hj ((hSg j).2 h)
    have h2 : c j = 0 := hcS j (fun hjS => hj (hSsub hjS))
    rw [hε]
    simp [h1, h2]
  have hinner : ∑ i, r i ^ 2 = ∑ j, tmulVec A r j * ε j := sum_sq_eq_inner A ε r hr'
  have hzero : ∑ j, tmulVec A r j * ε j = 0 := by
    refine Finset.sum_eq_zero fun j _ => ?_
    by_cases hjS : j ∈ S
    · rw [hstat1 j hjS, zero_mul]
    · have hjSg : j ∉ Sg := by
        intro hSgj
        have : j ∈ Sg \ S := Finset.mem_sdiff.2 ⟨hSgj, hjS⟩
        rw [hT] at this
        exact absurd this (Finset.notMem_empty j)
      rw [hε0 j hjSg, mul_zero]
  have hfr : a * ∑ j, ε j ^ 2 ≤ ∑ i, r i ^ 2 := by
    calc a * ∑ j, ε j ^ 2 ≤ ∑ i, (mulVec' A ε i) ^ 2 := hframe ε hε0
      _ = ∑ i, r i ^ 2 := Finset.sum_congr rfl fun i _ => by rw [hr' i]
  have hnn : 0 ≤ ∑ j, ε j ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
  have h0 : a * ∑ j, ε j ^ 2 = 0 := by
    apply le_antisymm
    · rw [hinner, hzero] at hfr
      exact hfr
    · exact mul_nonneg ha.le hnn
  have hz : ∑ j, ε j ^ 2 = 0 := (mul_eq_zero.1 h0).resolve_left ha.ne'
  intro j
  have hj : ε j ^ 2 = 0 :=
    (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg (ε j))).1 hz j (Finset.mem_univ j)
  have hj' : ε j = 0 := by simpa using hj
  rw [hε] at hj'
  simp only at hj'
  linarith

/-- **Corollary 1.**  If `κ² |Sg| < a`, a stationary point with support inside `Sg` has no
missing coefficient: `Sg \ S = ∅`. -/
theorem no_stall
    (A : m → ι → ℝ) (cs c : ι → ℝ) (Sg S : Finset ι) (κ a : ℝ) (ha : 0 < a)
    (hframe : FrameLower A Sg a)
    (hSg : ∀ j, j ∈ Sg ↔ cs j ≠ 0) (hSsub : S ⊆ Sg) (hcS : ∀ j, j ∉ S → c j = 0)
    (r : m → ℝ) (hr : ∀ i, r i = mulVec' A (fun j => cs j - c j) i)
    (hstat1 : ∀ j ∈ S, tmulVec A r j = 0)
    (hstat2 : ∀ j, j ∉ S → |tmulVec A r j| ≤ κ * Real.sqrt (∑ i, r i ^ 2))
    (hsmall : κ ^ 2 * (Sg.card : ℝ) < a) :
    Sg \ S = ∅ := by
  by_contra h
  have hne : (Sg \ S).Nonempty := Finset.nonempty_iff_ne_empty.2 h
  obtain ⟨-, -, h3⟩ := stationary_bound A cs c Sg S κ a ha hframe hSg hSsub hcS r hr
    hstat1 hstat2 hne
  have hcard : (Sg \ S).card ≤ Sg.card :=
    Finset.card_le_card (fun x hx => (Finset.mem_sdiff.1 hx).1)
  have hcard' : ((Sg \ S).card : ℝ) ≤ (Sg.card : ℝ) := by exact_mod_cast hcard
  have : κ ^ 2 * ((Sg \ S).card : ℝ) ≤ κ ^ 2 * (Sg.card : ℝ) :=
    mul_le_mul_of_nonneg_left hcard' (sq_nonneg κ)
  linarith

end

section
variable {m ι : Type*} [Fintype m] [Fintype ι] [Nonempty ι]

/-- **Proposition 3.**  The zero vector (`S = ∅`, `r = y`) is stationary if and only if
`ν ≥ ν₀(y) = max_j |(Aᵀ y)_j| / (κ₁ ‖y‖)`.  Here `R = ‖y‖ > 0`, `κ₁ > 0`, and `κ_ν = ν κ₁`. -/
theorem zero_stationary_iff (A : m → ι → ℝ) (y : m → ℝ) (κ₁ R ν : ℝ)
    (hκ : 0 < κ₁) (hR : 0 < R) :
    (∀ j, |tmulVec A y j| ≤ ν * κ₁ * R) ↔
      (Finset.univ.sup' Finset.univ_nonempty (fun j => |tmulVec A y j|)) / (κ₁ * R) ≤ ν := by
  rw [div_le_iff₀ (mul_pos hκ hR), Finset.sup'_le_iff]
  constructor
  · intro h j _
    calc |tmulVec A y j| ≤ ν * κ₁ * R := h j
      _ = ν * (κ₁ * R) := by ring
  · intro h j
    calc |tmulVec A y j| ≤ ν * (κ₁ * R) := h j (Finset.mem_univ j)
      _ = ν * κ₁ * R := by ring

end

end Rescue
