"""Second pass for the spectral greedy: lift each element and re-place it by the same rule.
The current position is always a candidate, so sum_q |AF|^p never increases.
python sweeps.py K p {greedy|hd}   -> tune-free report on seed 3 (PSL median), appended to out/sweeps.csv"""
import csv, sys, time
import numpy as np
import arrays as ar
import families as fm

def resweep(K, p, start, d, sweeps, m=200):
    Q = fm.half_grid(K)
    def run(rng):
        x = start(rng)
        S = np.exp(1j * x @ Q.T).sum(0)
        for _ in range(sweeps):
            for i in rng.permutation(len(x)):
                S -= np.exp(1j * Q @ x[i])
                c = np.vstack([ar.poisson(rng, m // 2), x[i] + .1 * rng.standard_normal((m // 2, 2))])
                c = c[np.hypot(*c.T) <= ar.A]
                c = c[np.hypot(*(c[:, None] - np.delete(x, i, 0)[None]).transpose(2, 0, 1)).min(1) >= d]
                c = np.vstack([x[i], c])                      # keeping the old spot is always allowed
                E = np.exp(1j * c @ Q.T)
                k = np.argmin((abs(S + E)**p).sum(1))
                x[i], S = c[k], S + E[k]
        return x
    return run

if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) != 3 or a[2] not in ("greedy", "hd"):
        sys.exit(__doc__)
    K, p = float(a[0]), float(a[1])
    if not (0 < K <= 3 and p >= 1):
        sys.exit("need 0 < K <= 3 and p >= 1")
    start, d = (fm.spectral_bc(K, p, 200), .45) if a[2] == "greedy" else (fm.hd, ar.DMIN)
    for sweeps in (1, 5, 15):
        t = time.time()
        X = fm.draws(resweep(K, p, start, d, sweeps), 3, 12)
        row = [a[2], K, p, d, sweeps, *np.round(fm.score(X), 2).tolist(), round((time.time() - t) / 12, 2), 12]
        print(*row, flush=True)
        with open(fm.HERE / "out/sweeps.csv", "a", newline="") as f:
            csv.writer(f).writerow(row)
