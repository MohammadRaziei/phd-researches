"""Leave-one-out ablation of SA-IMAT on 200 seeds. python ablation.py -> ablation_table.tex. Run from codes/."""
import numpy as np
import sa_imat
from scenarios import SCENARIOS, TUNE_SEEDS, make

SEEDS = range(400000, 400200)
full_params = sa_imat.step_params


def patched(momentum=True, eta=0.85, spectral=True):
    def step_params(method, p, s, _=0.85):
        step, beta, rho = full_params("sa", p, s)
        gamma = step / (0.85 * (1 + beta)) if spectral else 1.0
        b = beta if momentum else 0.0
        return eta * (1 + b) * gamma, b, rho
    return step_params


def run(scn, seeds, cap=True, **kw):
    hits = [sa_imat.solve("sa", make(scn, sd)[0], None, 200, make(scn, sd)[1], min_it=0, cap=cap, **kw)["hit"] for sd in seeds]
    return 100 * np.mean([h is not None for h in hits]), np.mean([h or 200 for h in hits])


def fixed(a):  # threshold rate alpha instead of the automatic one
    return dict(kappa=1e9, alpha_max=a)


# one alpha for all scenarios, chosen on the tune seeds
ALPHA = min((0.05, 0.07, 0.1, 0.14, 0.2, 0.28, 0.4, 0.57, 0.8), key=lambda a: np.mean([run(s, TUNE_SEEDS, **fixed(a))[1] for s in SCENARIOS]))

VARIANTS = [("SA-IMAT (full)", {}, {}),
            ("unit step", dict(spectral=False), {}),
            ("no momentum", dict(momentum=False), {}),
            (r"$\eta=1$", dict(eta=1.0), {}),
            (rf"fixed $\alpha={ALPHA:g}$", {}, fixed(ALPHA)),
            ("no support cap", {}, dict(cap=False))]

table = {}
for name, step, solve_kw in VARIANTS:
    sa_imat.step_params = patched(**step) if step else full_params
    table[name] = [run(scn, SEEDS, **solve_kw) for scn in SCENARIOS]
    print(f"{name:24s}", " ".join(f"{s:.0f}/{i:.0f}" for s, i in table[name]), flush=True)

with open("ablation_table.tex", "w") as f:
    f.write("\\begin{tabular}{l" + "r" * len(SCENARIOS) + "}\n\\toprule\nvariant & " + " & ".join(SCENARIOS) + "\\\\\n\\midrule\n")
    for name, row in table.items():
        f.write(name + " & " + " & ".join(f"{s:.0f}/{i:.0f}" for s, i in row) + "\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
