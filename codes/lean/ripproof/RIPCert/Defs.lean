/-!
# RIPCert.Defs — exact integer certificates that `δ_S > 1/2` (core Lean 4, no Mathlib)

For `S = {0,…,k-1} ⊂ Z_q` and `X_S = [χ(l-i)]_{i,l ∈ S}` (Legendre symbol `χ`), a certificate is an
integer vector `v` with `4 ‖X_S v‖² > q ‖v‖²`.  Over `ℝ` this gives `‖X_S‖ ≥ ‖X_S v‖/‖v‖ > √q/2`, i.e.
`δ_S = ‖X_S‖/√q > 1/2` (with the Gram formula `Φᴴ Φ = I + (j/√q) X`, which is **not** formalised here).

Representation (everything is a computable function on `Nat`/`Int`/`List`):
* `sqMask q`  : bitmask of the squares `{t² mod q}`; bit `r` is set iff `r` is a square mod `q`;
* `chi q mask n` : `0` if `q ∣ n`, `1` if `n mod q` is a square, `-1` otherwise;
* `tab q k mask` : Toeplitz table `m ↦ χ(m-(k-1) mod q)`, `0 ≤ m < 2k-1`; row `i` of `X_S` is the
  slice of length `k` starting at index `k-1-i`.
-/
namespace RIPCert

def sqMask (q : Nat) : Nat := (List.range q).foldl (fun m t => m ||| (1 <<< (t * t % q))) 0

/-- `χ(n)` for `n ∈ Z_q`: `0` if `n ≡ 0`, `1` if `n` is a nonzero square mod `q`, `-1` otherwise. -/
def chi (q mask n : Nat) : Int :=
  if n % q = 0 then 0 else if (mask >>> (n % q)) % 2 == 1 then 1 else -1

def isPrime (q : Nat) : Bool := 2 ≤ q && (List.range q).all (fun d => d < 2 || q % d != 0)

def tab (q k mask : Nat) : List Int :=
  (List.range (2 * k - 1)).map (fun m => chi q mask ((m + q - (k - 1)) % q))

def row (t : List Int) (k i : Nat) : List Int := (t.drop (k - 1 - i)).take k

def dot (a b : List Int) : Int := (List.zipWith (· * ·) a b).foldl (· + ·) 0

/-- `X_S v` for the Toeplitz table `t`. -/
def Xv (t : List Int) (k : Nat) (v : List Int) : List Int :=
  (List.range k).map (fun i => dot (row t k i) v)

def sq (v : List Int) : Int := (v.map (fun a => a * a)).foldl (· + ·) 0

/-- The certificate predicate. -/
def Cert (q k mask : Nat) (t v : List Int) : Bool :=
  isPrime q && q % 4 == 3 && k ≤ q && v.length == k && (mask == sqMask q) && (t == tab q k mask) &&
    decide (q * sq v < 4 * sq (Xv t k v))

/-- Soundness: `Cert = true` unpacks into the individual facts, in particular `q‖v‖² < 4‖X_S v‖²`. -/
theorem Cert_sound {q k mask : Nat} {t v : List Int} (h : Cert q k mask t v = true) :
    isPrime q = true ∧ q % 4 = 3 ∧ k ≤ q ∧ v.length = k ∧ mask = sqMask q ∧ t = tab q k mask ∧
    (q : Int) * sq v < 4 * sq (Xv t k v) := by
  simp only [Cert, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩ := h
  exact ⟨h1, h2, by simpa using h3, h4, h5, h6, h7⟩

end RIPCert
