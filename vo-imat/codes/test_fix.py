"""Diagnostic: constant eta in {0.5, 0.7, 0.85, 0.95} against the adaptive safeguard (kappa = 0.14, needs test_pat)."""
import sys, numpy as np
import beta_mech as B
import test_pat as T
M = [("old sg", "o2", "f1", "old kap0.14")] + [(f"eta={e}", "o2", "f1", f"fix{e} kap0.14") for e in (0.5, 0.7, 0.85, 0.95)]
print("| scenario | " + " | ".join(m[0] for m in M) + " |"); print("|---|" + "---|" * len(M))
for scn in T.SCN:
    img = scn.startswith("IMG"); test = B.TEST_IMG if img else list(range(99000, 99040))
    print(f"| {scn} | " + " | ".join(T.cell(scn, m, 0.1, test) for m in M) + " |", flush=True)
