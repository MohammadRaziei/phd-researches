# ripproof (Lean 4.24.0)

* `RIPProof/` (needs Mathlib v4.24.0): `Skew.lean`, `Coherence.lean` — three generic facts (see tex, "Independent check and Lean formalization").
  The build was reported by an earlier session and **not re-run** in the later sessions.
* `RIPCert/` (**core Lean only, no Mathlib**; built and checked with Lean 4.24.0): exact integer certificates that
  `4‖X_S v‖² > q‖v‖²` for `S = {0,…,⌊q/15⌋-1}`, hence `δ_S > 1/2` (given the Gram formula, *not* formalised).
  `lake build RIPCert` (≈40 s).  Regenerate with `python codes/gen_lean_certs.py`.

| theorem | q | k | method | axioms |
|---|---|---|---|---|
| `RIPCert.cert_1019` | 1019 | 67  | `decide +kernel` | propext |
| `RIPCert.cert_2003` | 2003 | 133 | `decide +kernel` | propext |
| `RIPCert.cert_4003` | 4003 | 266 | `native_decide`  | propext, Lean.ofReduceBool, Lean.trustCompiler |
| `RIPCert.cert_8011` | 8011 | 534 | `native_decide`  | propext, Lean.ofReduceBool, Lean.trustCompiler |

`RIPCert.Cert_sound` (axioms: propext, Quot.sound) unpacks `Cert … = true` into: q prime, q ≡ 3 (mod 4), k ≤ q, |v| = k,
mask = squares mod q, table = Toeplitz table of χ, and `q‖v‖² < 4‖X_S v‖²`.

## Not formalised (needs a Mathlib build, which the sandbox could not do)
Gram formula (Gauss sum); Theorem 5 (‖X_S‖ ≤ 2k/π, Fourier series of |sin|); Lemma 2/Theorem 4 (Fejér tail, runs obstruction); Lemma 3 (Weil bound).
Suggested order: (1) `‖M‖ ≥ ‖Mv‖/‖v‖` and RIP monotonicity; (2) Gram formula; (3) Fejér tail via `csc²` integral comparison;
(4) the Fourier-series step of Theorem 5 (or the zonogon/isoperimetric route); (5) Weil is the hard external input.


## NEW (27 Nov 2026) — `Spec.lean`, `Gram.lean`: written, **NOT compiled, contain `sorry`** (no result below is verified)
Run (needs Mathlib v4.24.0; with internet: `lake update && lake exe cache get`, then):

    lake build RIPProof.Spec        # spectral identity, Parseval, bias bounds
    lake build RIPProof.Gram        # Gauss-sum link + rip_fails_of_cert

`RIPProof.lean` deliberately does *not* import them, so the old default build is unaffected.
Both files take an arbitrary primitive additive character `ψ : AddChar (ZMod q) ℂ` (hypothesis `hψ`), not the concrete `exp(2πi s/q)`;
the standard one is an instance via `ZMod.isPrimitive_stdAddChar` (`Mathlib.Analysis.Fourier.ZMod`), not imported here.

* `Spec.lean`: `F_expand`, `sum_F` (Parseval), `energy_eq`, `energy_sub` (tex Lemma `lem:spec`), `bias_pos`, `bias_neg` (tex Prop. `prop:bias`).
* `Gram.lean`: `g_sq` (`g² = -q`), `gauss_shift`, `sum_chi_F`, `skew_form_zero`, `B_decomp`, and `rip_fails_of_cert`:
  a real `v` supported on `S` with `q‖v‖² < 4‖X_S v‖²` gives `x` with `|‖Φx‖² − ‖x‖²| > ‖x‖²/2`.
  No `sorry` remain, but nothing has been compiled yet.
* Still missing: bridge `RIPCert.chi` (bitmask/Euler) ↔ `quadraticChar (ZMod q)`, to connect the certificates of `RIPCert` to `rip_fails_of_cert`.
