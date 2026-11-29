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


## NEW (27 Nov 2026) — `Spec.lean`, `Gram.lean`: **compile without errors or `sorry`** (checked by the author with `lake build`, Lean 4.24.0)
Run (needs Mathlib v4.24.0; with internet: `lake update && lake exe cache get`, then):

    lake build RIPProof.Spec        # spectral identity, Parseval, bias bounds
    lake build RIPProof.Gram        # Gauss-sum link + rip_fails_of_cert

`RIPProof.lean` deliberately does *not* import them, so the old default build is unaffected.
Both files take an arbitrary primitive additive character `ψ : AddChar (ZMod q) ℂ` (hypothesis `hψ`), not the concrete `exp(2πi s/q)`;
the standard one is an instance via `ZMod.isPrimitive_stdAddChar` (`Mathlib.Analysis.Fourier.ZMod`), not imported here.

* `Spec.lean`: `F_expand`, `sum_F` (Parseval), `energy_eq`, `energy_sub` (tex Lemma `lem:spec`), `bias_pos`, `bias_neg` (tex Prop. `prop:bias`).
* `Gram.lean`: `g_sq` (`g² = -q`), `gauss_shift`, `sum_chi_F`, `skew_form_zero`, `B_decomp`, and `rip_fails_of_cert`:
  a real `v` supported on `S` with `q‖v‖² < 4‖X_S v‖²` gives `x` with `|‖Φx‖² − ‖x‖²| > ‖x‖²/2`.
  No `sorry` remain; `lake build RIPProof.Gram` succeeds.

## NEW (27 Nov 2026) — `Bridge.lean`: `lake build RIPProof.Bridge` **succeeded** (author's machine)

    lake build RIPProof.Bridge     # the 4 big kernel computations may take several minutes

* `testBit_sqMask`, `chi_bridge`: `RIPCert.chi q (sqMask q) n` equals the Legendre symbol of `ZMod q`.
* `CertSum`, `cert_to_fail`: from a finite-sum integer certificate (hypothesis of the same shape as `RIPCert.Cert`) to `RIPFails q k ψ`.
* `q1019_fails`, `q2003_fails`, `q4003_fails`, `q8011_fails` : `RIPFails q ⌊q/15⌋ ψ` for every primitive additive character `ψ`.
  `q4003`, `q8011` use `native_decide` (axiom `Lean.ofReduceBool`); check with `#print axioms RIP.q1019_fails`.
* Not formalised: Theorem 4 (runs / Weil), Theorem 5, the standard `ψ = exp(2πi s/q)` (only `ψ` primitive is assumed).

`#print axioms` (run by the author, 27 Nov 2026):

    RIP.q1019_fails, RIP.q2003_fails : [propext, Classical.choice, Quot.sound]
    RIP.q4003_fails, RIP.q8011_fails : [propext, Classical.choice, Lean.ofReduceBool, Lean.trustCompiler, Quot.sound]

(no `sorryAx`; the last two use `native_decide`.)

## NEW (27 Nov 2026) — `Std.lean`: `lake build RIPProof.Std` **succeeded** (author's machine); axioms printed for `q1019_fails_std` (propext, Classical.choice, Quot.sound) and `q8011_fails_std` (+ Lean.ofReduceBool, Lean.trustCompiler)
`lake build RIPProof.Std`. Plugs Mathlib's `ZMod.stdAddChar` (`j ↦ exp(2πi j/q)`, `ZMod.stdAddChar_coe`) into `Bridge.lean`:
`q1019_fails_std … q8011_fails_std : RIPFails q ⌊q/15⌋ ZMod.stdAddChar`. Needs `import Mathlib.Analysis.Fourier.ZMod` (in the Mathlib cache).

## NEW (28 Nov 2026) — `Trig.lean`: written, **NOT yet compiled**
`lake build RIPProof.Trig`. Step 1 of formalising Theorem 4: `csc_sq_step`, `csc_sq_tail`, `csc_sq_tail_le`
(`∑_{m=w+1}^{M} h/sin²(m h) ≤ cot(w h)` for `1 ≤ w ≤ M`, `M h ≤ π/2`; elementary, from `h ≤ tan h` and telescoping; replaces the integral comparison of tex Lemma `lem:tail`).
Still to do for Theorem 4: Fejér identity `|∑_{l<k} e^{iθ l}|² = sin²(kθ/2)/sin²(θ/2)`, the `ZMod q` bookkeeping (`valMinAbs`), assembly with `Spec.bias_pos/bias_neg`.
Not formalisable now: Weil's bound (Lemma `lem:weil`, Corollary `cor:order`) — not in Mathlib as far as I know; hence also the explicit `q = 18191` (needs only Euler's criterion + Theorem 4) and the Dirichlet family (needs Theorem 4 + Dirichlet + reciprocity, all in Mathlib) must wait for Theorem 4.

## NEW (28 Nov 2026) — `Fejer.lean`: written, **NOT yet compiled**
`lake build RIPProof.Fejer`. Step 2 of Theorem 4: `geom_sq_mul_sin_sq_le`: `‖∑_{j<k} exp(iθ j)‖² · sin²(θ/2) ≤ 1` (so the Fejér kernel is `≤ 1/sin²(θ/2)`).
Remaining for Theorem 4: `ZMod q` bookkeeping (`valMinAbs`, reindexing sums over `ZMod q` / `range k`), assembly with `Spec.bias_pos/bias_neg` and `Trig.csc_sq_tail_le`.

## NEW (28 Nov 2026) — `Trig.lean`, `Fejer.lean`: `lake build` **succeeded** (author's machine). `Runs.lean`: written, **NOT yet compiled**
`lake build RIPProof.Runs`: Theorem 4 (runs) for `ψ = ZMod.stdAddChar`, without Weil: `run_bound`
(`k - (4/π)·cot(π w/q) ≤ |‖Φx‖² - ‖x‖²|` for the test vector `x_l = e(-c l/q)`, given `χ ≡ ε` on `c+d`, `|d| ≤ w`) and `run_fails`
(`RIPFails q k ψs` when `(4/π)·cot(π w/q) < k/2`).  Weil's bound (existence of runs) is *not* formalised.
