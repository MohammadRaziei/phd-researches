"""2-D one-component plasma, P ~ exp(-beta H), H = -sum ln r_ij + N/(2a^2) sum |x|^2 (beta=2 is Ginibre).
PSL / grating / spacing of its samples vs beta.  python ocp.py"""
import numpy as np
import arrays as ar

def ocp(rng, beta, sweeps=300):
    N, a = ar.N_DISK, ar.A
    p = ar.poisson(rng); step = .3 * ar.DBAR
    c = N / (2 * a * a)
    for s in range(sweeps):
        acc = 0
        for i in rng.permutation(N):
            x = p[i] + step * rng.standard_normal(2)
            r_old = np.hypot(*(p - p[i]).T); r_old[i] = 1
            r_new = np.hypot(*(p - x).T); r_new[i] = 1
            dH = -(np.log(np.maximum(r_new, 1e-12)).sum() - np.log(np.maximum(r_old, 1e-12)).sum()) + c * (x @ x - p[i] @ p[i])
            if rng.random() < np.exp(min(0.0, -beta * dH)):
                p[i], acc = x, acc + 1
        if s < sweeps // 2:
            step *= 1.1 if acc > .4 * N else .9
    return p

if __name__ == "__main__":
    rng = np.random.default_rng(12)
    iu = np.triu_indices(ar.N_DISK, 1)
    print("beta   PSL(1.9)  grating(3)  median min spacing")
    for beta in (2, 4, 6, 10, 20):
        X = [ar.fit_aperture(ocp(rng, beta)) for _ in range(24)]
        m = np.array([ar.pattern(p, windows=(1.9, 3.0)) for p in X])
        print(f"{beta:4d} {np.median(m[:,0]):9.2f} {np.median(m[:,1]):10.2f} {np.median(m[:,4]):12.2f}", flush=True)
