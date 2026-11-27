"""Generate the Lean certificate files codes/lean/ripproof/RIPCert/Q<q>.lean.

For S={0..k-1}, k=floor(q/15), take the real part of the top eigenvector of X_S, round it to an integer
vector v, and check 4*|X_S v|^2 > q*|v|^2 in exact integer arithmetic (Python) before emitting the file.
Lean then re-checks the same inequality (RIPCert/Defs.lean).   usage: python gen_lean_certs.py
"""
import math, os, numpy as np

def legendre(q):
    chi = np.zeros(q, dtype=np.int64)
    for t in range(1, q): chi[(t * t) % q] = 1
    chi = np.where(chi == 1, 1, -1); chi[0] = 0
    return chi

def make(q, k, scale=10**4):
    chi = legendre(q); S = np.arange(k)
    X = chi[(S[None, :] - S[:, None]) % q]
    w, V = np.linalg.eig(X.astype(float)); vec = V[:, np.argmax(abs(w))].real
    v = [int(t) for t in np.round(vec / np.max(abs(vec)) * scale)]
    Xv = X.astype(object).dot(np.array(v, dtype=object))
    lhs = 4 * sum(int(t) ** 2 for t in Xv); rhs = q * sum(t * t for t in v)
    assert lhs > rhs
    tab = [int(chi[(m + q - (k - 1)) % q]) for m in range(2 * k - 1)]
    mask = sum(1 << r for r in set((t * t) % q for t in range(q)))
    return v, tab, mask, math.sqrt(lhs / rhs) / 2

out = os.path.join(os.path.dirname(__file__), "lean", "ripproof", "RIPCert")
for q in (1019, 2003, 4003, 8011):
    k = q // 15
    v, tab, mask, d = make(q, k)
    kernel = q <= 2003                      # larger cases exceed memory of the kernel evaluator -> native_decide
    tac = "decide +kernel" if kernel else "native_decide"
    hdr = "" if kernel else "set_option maxHeartbeats 0\nset_option maxRecDepth 100000\n\n"
    with open(os.path.join(out, f"Q{q}.lean"), "w") as f:
        f.write(f"import RIPCert.Defs\n{hdr}namespace RIPCert\n\n")
        f.write(f"def mask{q} : Nat := {mask}\n\ndef tab{q} : List Int := {tab}\n\ndef v{q} : List Int := {v}\n\n")
        f.write(f"/-- q = {q}, k = {k}: `δ_S > 1/2` (numerically δ_S ≥ {d:.4f}); checked by `{tac}`. -/\n")
        f.write(f"theorem cert_{q} : Cert {q} {k} mask{q} tab{q} v{q} = true := by {tac}\n\nend RIPCert\n")
    print(q, k, round(d, 4), tac)
with open(os.path.join(out, "..", "RIPCert.lean"), "w") as f:
    f.write("import RIPCert.Defs\n" + "".join(f"import RIPCert.Q{q}\n" for q in (1019, 2003, 4003, 8011)))
