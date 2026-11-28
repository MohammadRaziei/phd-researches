import RIPProof.Bridge
import Mathlib.Analysis.Fourier.ZMod

/-!
# The standard character `ψ(s) = exp(2πi s / q)`

`Bridge.lean` proves `RIPFails q k ψ` for *every* primitive additive character `ψ`.
Here the standard character `ZMod.stdAddChar` of Mathlib is plugged in, so that the four statements
are about the matrix `Φ` of tex Construction 1 (entries `exp(2πi s l / q)`).

Not yet compiled when this file was written (see `README.md`).
-/

namespace RIP

/-- `ZMod.stdAddChar` is `j ↦ exp(2πi j / q)` on integers (Mathlib: `ZMod.stdAddChar_coe`). -/
theorem std_apply (q : ℕ) [NeZero q] (j : ℤ) :
    (ZMod.stdAddChar : AddChar (ZMod q) ℂ) (j : ZMod q)
      = Complex.exp (2 * Real.pi * Complex.I * j / q) :=
  ZMod.stdAddChar_coe j

theorem q1019_fails_std : RIPFails 1019 67 (ZMod.stdAddChar : AddChar (ZMod 1019) ℂ) :=
  q1019_fails _ (ZMod.isPrimitive_stdAddChar 1019)

theorem q2003_fails_std : RIPFails 2003 133 (ZMod.stdAddChar : AddChar (ZMod 2003) ℂ) :=
  q2003_fails _ (ZMod.isPrimitive_stdAddChar 2003)

theorem q4003_fails_std : RIPFails 4003 266 (ZMod.stdAddChar : AddChar (ZMod 4003) ℂ) :=
  q4003_fails _ (ZMod.isPrimitive_stdAddChar 4003)

theorem q8011_fails_std : RIPFails 8011 534 (ZMod.stdAddChar : AddChar (ZMod 8011) ℂ) :=
  q8011_fails _ (ZMod.isPrimitive_stdAddChar 8011)

end RIP

-- #print axioms RIP.q1019_fails_std   -- expected: same as RIP.q1019_fails
