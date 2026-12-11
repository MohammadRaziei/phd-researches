"""Table + figure for the stored layouts (data/*.npy).  python run.py            -> out/table.csv, out/layouts.png
                                                          python run.py --fresh 3  -> smoke test with new draws"""
import csv, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import arrays as ar

HERE = Path(__file__).parent
ORDER = ["disk__Poisson", "disk__Ginibre", "disk__hex_lattice", "disk__pair-force", "disk__electrons_L2",
         "disk__MC_beta1", "disk__learned_force", "disk__optimised_PSL_K1.9", "disk__optimised_PSL_K3",
         "square__Poisson", "square__square_grid_8x8", "square__pair-force"]
HEAD = "shape,layout,N,samples,PSL_dB,grating_dB,beamwidth_deg,directivity_dBi,min_spacing,MRT,MRT5,ZF,ZF5,ZF5_1.5f".split(",")

def fresh(n):
    rng = np.random.default_rng(21)
    gens = {"disk__Poisson": ar.poisson, "disk__Ginibre": ar.ginibre, "disk__hex_lattice": lambda _: ar.hex_lattice(),
            "disk__pair-force": ar.pair_force, "disk__optimised_PSL_K3": ar.optimised_psl,
            "square__Poisson": ar.poisson_square, "square__square_grid_8x8": lambda _: ar.square_grid(),
            "square__pair-force": lambda g: ar.pair_force(g, square=True)}
    return {k: np.array([ar.fit_aperture(f(rng), k.startswith("square")) for _ in range(n)]) for k, f in gens.items()}

def main():
    if len(sys.argv) == 1:
        sets = {k: np.load(HERE / "data" / f"{k}.npy") for k in ORDER}
    elif len(sys.argv) == 3 and sys.argv[1] == "--fresh" and sys.argv[2].isdigit() and int(sys.argv[2]) > 0:
        sets = fresh(int(sys.argv[2]))
    else:
        sys.exit(__doc__)
    rows = []
    for key, X in sets.items():
        shape, name = key.split("__")
        m = np.mean([ar.pattern(p, shape == "square") for p in X], 0)
        o, hi = ar.rates(X), ar.rates(X, radius=1.5 * ar.USER_R)
        vals = [*m, o["MRT"].mean(), np.percentile(o["MRT"], 5), o["ZF"].mean(),
                np.percentile(o["ZF"], 5), np.percentile(hi["ZF"], 5)]
        rows.append([shape, name.replace("_", " "), X.shape[1], len(X), *(round(float(x), 2) for x in vals)])
    if len(sys.argv) > 1:                                   # smoke test: print, keep the stored results
        print(*[",".join(map(str, r)) for r in [HEAD, *rows]], sep="\n")
        return
    (HERE / "out").mkdir(exist_ok=True)
    with open(HERE / "out/table.csv", "w", newline="") as f:
        csv.writer(f).writerows([HEAD, *rows])
    fig, axes = plt.subplots(3, 4, figsize=(14, 11))
    for ax, (key, X) in zip(axes.flat, sets.items()):
        ax.plot(*X[0].T, "k.", ms=8)
        edge = (plt.Rectangle((-ar.H, -ar.H), 2 * ar.H, 2 * ar.H) if key.startswith("square")
                else plt.Circle((0, 0), ar.A))
        edge.set(fill=False, lw=.6, ec=".6")
        ax.add_patch(edge)
        ax.set(title=key.replace("__", ": ").replace("_", " "), aspect="equal", xlim=(-2.8, 2.8), ylim=(-2.8, 2.8))
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(HERE / "out/layouts.png", dpi=150)

if __name__ == "__main__":
    main()
