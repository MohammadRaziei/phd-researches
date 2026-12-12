"""Soften the last hard switch of the ramp control: gate = clip((0.8 p - s) / (g p), 0, 1) instead of 1[s < 0.8 p].
python exp_gate.py <select|final>.  names: 'ramp w.1 k.5' is the hard gate (the paper's VO-IMAT); 'gate g' is the soft one with width g (units of p)."""
import sys, json, numpy as np
import exp_fade as F
import exp_soft as S
import exp_ramp as R

R.V.update({"gate .1": (0.1, 0.5, 0.1), "gate .2": (0.1, 0.5, 0.2), "gate .4": (0.1, 0.5, 0.4)})
NAMES = ["ramp w.1 k.5", "gate .1", "gate .2", "gate .4"]
SEEDS = list(range(98000, 98040))


def image(name, p):
    def psnr(al, seeds):
        v = []
        for sd in seeds:
            pr = F.Img(p, sd); h = S.run(pr, name, al, 60); v.append(-10 * np.log10(np.sum(pr.c_true ** 2) / pr.N) + h[-1])
        return float(np.mean(v))
    return psnr(max(F.A, key=lambda a: psnr(a, (100, 101, 102))), range(99000, 99005))


def select():
    for name in NAMES:
        per, one, a, _ = S.evaluate(name, S.TUNE); x = F.score(per); print(f"{name:14s} per-scen {x[0]:.3f} {x[1]:.2f} | image(tune seeds) {image(name, 0.5):.2f} {image(name, 0.3):.2f}", flush=True)


def final(*names):
    out = {}
    for name in names:
        per, one, a, _ = S.evaluate(name, SEEDS); x = F.score(per); im = [image(name, p) for p in (0.5, 0.3)]; out[name] = dict(per=per, image=im)
        print(f"{name:14s} per-scen {x[0]:.3f} {x[1]:.2f} | image {im[0]:.2f} {im[1]:.2f}")
        print("     " + " ".join(f"{k.split()[0]} {v[1]:.1f}({v[0]:.0%})" for k, v in per.items()), flush=True)
    json.dump(out, open("results/gate_final.json", "w"))


if __name__ == "__main__":
    {"select": select, "final": final}[sys.argv[1]](*sys.argv[2:])
