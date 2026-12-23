"""Figure from phase_results.json: success rate on the (p, rho = K/m) grid, and SA-IMAT minus the best of FISTA-C, AMP, SL0."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run_phase import P_GRID, RHO_GRID, OUT, HERE

res = json.load(open(OUT))
M = ["IMAT", "FISTA-C", "AMP", "SL0", "SA-IMAT"]
Z = {m: np.array([[res[f"{p}|{r}"][m]["succ"] for p in P_GRID] for r in RHO_GRID]) for m in M}   # rows rho, cols p
best_other = np.max([Z[m] for m in ("FISTA-C", "AMP", "SL0")], axis=0)
diff = Z["SA-IMAT"] - best_other

fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True, sharey=True)
ext = dict(origin="lower", aspect="auto", extent=(-0.5, len(P_GRID) - 0.5, -0.5, len(RHO_GRID) - 0.5))
for ax, (title, A, cm, vmin, vmax) in zip(axs.ravel(), [(m, Z[m], "viridis", 0, 100) for m in M] + [("SA-IMAT $-$ best of FISTA, AMP, SL0", diff, "RdBu", -100, 100)]):
    im = ax.imshow(A, cmap=cm, vmin=vmin, vmax=vmax, **ext)
    for i in range(len(RHO_GRID)):
        for j in range(len(P_GRID)):
            v = A[i, j]; txt = f"{v:+.0f}" if "best" in title else f"{v:.0f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=5.5, color="w" if (cm == "viridis" and v < 60) else "k")
    ax.set_title(title, fontsize=8); ax.set_xticks(range(len(P_GRID))); ax.set_xticklabels(P_GRID, fontsize=6)
    ax.set_yticks(range(len(RHO_GRID))); ax.set_yticklabels(RHO_GRID, fontsize=6)
for ax in axs[1]: ax.set_xlabel("$p$ (fraction of samples)", fontsize=7)
for ax in axs[:, 0]: ax.set_ylabel("$\\rho=K/m$", fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(HERE, "..", "article", "fig_phase.pdf"))

nz = (Z["SA-IMAT"] > 0) | (Z["IMAT"] > 0) | (best_other > 0)
open_ = nz & ~((Z["SA-IMAT"] == 100) & (Z["IMAT"] == 100) & (best_other == 100))     # cells where something is not saturated
print(f"cells: {Z['SA-IMAT'].size}; cells where not all of IMAT, SA-IMAT and the best other are at 100%, and not all zero: {int(open_.sum())}")
print(f"SA-IMAT > IMAT in {int(((Z['SA-IMAT'] > Z['IMAT'])).sum())} cells, < IMAT in {int(((Z['SA-IMAT'] < Z['IMAT'])).sum())}")
print(f"SA-IMAT > best other in {int((diff > 0).sum())} cells, < best other in {int((diff < 0).sum())}, equal in {int((diff == 0).sum())}")
for m in ("FISTA-C", "AMP", "SL0"): print(f"SA-IMAT > {m} in {int((Z['SA-IMAT'] > Z[m]).sum())}, < in {int((Z['SA-IMAT'] < Z[m]).sum())}")
print("largest SA-IMAT gain over IMAT:", int((Z['SA-IMAT'] - Z['IMAT']).max()), "% ; largest deficit to best other:", int(diff.min()), "%")
