"""Winners of families.py on fresh draws (seed 3) next to the stored layouts, same median metric.
python final.py   -> out/families_final.csv, out/families_final.png"""
import csv, time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import arrays as ar
import families as fm

CASES = {   # name: (generator, draws)
    "hard disk d=0.3": (fm.gibbs(np.zeros_like, .3), 60),
    "LJ-Gauss core 0.3 (eps=1, r0=0.45)": (fm.gibbs(fm.gauss(1., .45), .3), 60),
    "spectral BC K=1.9": (fm.spectral_bc(1.9, 8, 200), 60),
    "spectral BC K=3": (fm.spectral_bc(3.0, 16, 200), 60),
    "spectral BC K=3 + move 12": (fm.optimise(3.0, peak=True, movable=12, start=fm.spectral_bc(3.0, 16, 200)), 30),
    "hard disk + move 30, K=3": (fm.optimise(3.0, peak=True, movable=30, start=fm.hd), 30),
    "hard disk + move 45, K=3": (fm.optimise(3.0, peak=True, movable=45, start=fm.hd), 20),
}
STORED = ["disk__Poisson", "disk__electrons_L2", "disk__optimised_PSL_K1.9", "disk__optimised_PSL_K3"]

rows, show = [["layout", "PSL_1.9_dB", "PSL_3_dB", "min_spacing", "ZF_rate", "ZF_5pct", "sec_per_layout", "samples"]], {}
def add(name, X, sec):
    r = ar.rates(X)["ZF"]
    rows.append([name, *np.round(fm.score(X), 2).tolist(), round(float(r.mean()), 2),
                 round(float(np.percentile(r, 5)), 2), sec, len(X)])
    show[name] = X[0]
    print(*rows[-1], flush=True)
    with open(fm.HERE / "out/families_final.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)

for key in STORED:
    add("stored: " + key.split("__")[1], np.load(fm.HERE / f"data/{key}.npy"), "")
for name, (gen, n) in CASES.items():
    t = time.time()
    X = np.array(fm.draws(gen, 3, n))
    add(name, X, round((time.time() - t) / n, 2))

fig, axes = plt.subplots(3, 4, figsize=(14, 11))
for ax in axes.flat:
    ax.axis("off")
for ax, (name, p) in zip(axes.flat, show.items()):
    ax.plot(*p.T, "k.", ms=8)
    ax.add_patch(plt.Circle((0, 0), ar.A, fill=False, lw=.6, ec=".6"))
    ax.set(title=name, aspect="equal", xlim=(-2.8, 2.8), ylim=(-2.8, 2.8))
fig.tight_layout()
fig.savefig(fm.HERE / "out/families_final.png", dpi=130)
