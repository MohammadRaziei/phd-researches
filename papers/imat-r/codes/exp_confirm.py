"""Clean confirmation on seeds never used before (96000-96039, image 97000-97004).  python exp_confirm.py <names...>   (names: VO, base, nl, and2, ...)"""
import sys, json, numpy as np
import exp_fade as F
import exp_soft as S
import exp_ramp2 as R2

SEEDS = list(range(96000, 96040))


def image(name, p):
    def psnr(al, seeds):
        v = []
        for sd in seeds:
            pr = F.Img(p, sd); h = S.run(pr, name, al, 60); v.append(-10 * np.log10(np.sum(pr.c_true ** 2) / pr.N) + h[-1])
        return float(np.mean(v))
    return psnr(max(F.A, key=lambda a: psnr(a, (100, 101, 102))), range(97000, 97005))


if __name__ == "__main__":
    out = {}
    for name in sys.argv[1:]:
        per, one, a, _ = S.evaluate(name, SEEDS); x = F.score(per); im = [image(name, p) for p in (0.5, 0.3)]
        out[name] = dict(per=per, image=im)
        print(f"{name:6s} per-scen success {x[0]:.3f} cost {x[1]:.2f} | image {im[0]:.2f} {im[1]:.2f}")
        print("     " + " ".join(f"{k.split()[0]} {v[1]:.1f}({v[0]:.0%})" for k, v in per.items()), flush=True)
    json.dump(out, open("results/confirm_" + "_".join(n.replace("+", "") for n in sys.argv[1:]) + ".json", "w"))
