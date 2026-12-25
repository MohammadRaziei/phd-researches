"""SA-IMAT, unchanged, on transforms other than the DCT: complex DFT and a random orthogonal matrix.
IMAT, FISTA-C, AMP and SL0 are tuned per case on 8 tune seeds; 40 test seeds. S4 (filtered DCT) is left out.
python transfer_test.py -> transfer_table.tex. Run from codes/.
"""
import numpy as np
import run_baselines as R
import scenarios
from scenarios import N, SCENARIOS

Q = np.linalg.qr(np.random.default_rng(1).standard_normal((N, N)))[0]


class Other(scenarios.Problem):
    basis = None

    def __init__(self, K, p, support="random", noise_snr_db=None, seed=0):
        rng = np.random.default_rng(seed)
        idx = rng.choice(N, K, replace=False) if support == "random" else np.arange(K)
        amp = rng.uniform(1, 2, K)
        phase = np.exp(2j * np.pi * rng.random(K)) if self.basis == "DFT" else rng.choice([-1, 1], K)
        c = np.zeros(N, complex if self.basis == "DFT" else float)
        c[idx] = amp * phase
        mask = rng.random(N) < p
        self.N, self.c_true, self.mask, self.calls = N, c, mask, 0
        self.m = int(mask.sum())
        self.p = self.m / N
        y = self.A(c)
        if noise_snr_db is not None:
            sigma = np.linalg.norm(y) / np.sqrt(self.m) * 10 ** (-noise_snr_db / 20)
            e = rng.normal(0, 1, N) if self.basis != "DFT" else (rng.normal(0, 1, N) + 1j * rng.normal(0, 1, N)) / np.sqrt(2)
            y = y + mask * sigma * e
        self.y, self.calls = y, 0

    def A(self, c):
        self.calls += 1
        return self.mask * (np.fft.ifft(c, norm="ortho") if self.basis == "DFT" else Q @ c)

    def AH(self, r):
        self.calls += 1
        return np.fft.fft(self.mask * r, norm="ortho") if self.basis == "DFT" else Q.T @ (self.mask * r)


# AMP and SL0 need |x|^2 and, for complex data, the complex Onsager term
def amp(prob, theta, max_pairs=200):
    s, m = 1 / np.sqrt(prob.p), prob.m
    yt = s * prob.y
    x, z = np.zeros(N), yt.copy()
    while True:
        u = x + s * prob.AH(z)
        tau = theta * np.linalg.norm(z) / np.sqrt(m)
        a = np.abs(u)
        on = a > tau
        x = np.where(on, u * (1 - tau / np.maximum(a, 1e-300)), 0)
        d = np.sum(1 - tau / (2 * a[on])) if np.iscomplexobj(u) else on.sum()
        z = yt - s * prob.A(x) + d / m * z
        yield x


def sl0(prob, c, sigma_min, L=3, mu=2.0, max_pairs=200):
    x = prob.AH(prob.y)
    sigma = 2 * np.abs(x).max()
    yield x
    while True:
        for _ in range(L):
            x = x - mu * x * np.exp(-np.abs(x) ** 2 / (2 * sigma * sigma))
            x = x - prob.AH(prob.A(x) - prob.y)
            yield x
        sigma = max(sigma_min, sigma * c)


R.amp, R.sl0, R.REPEATS = amp, sl0, 1
METHODS = ["IMAT", "FISTA-C", "AMP", "SL0", "SA-IMAT"]

if __name__ == "__main__":
    scns = [s for s in SCENARIOS if s != "S4"]
    rows = []
    for basis in ("DFT", "random"):
        Other.basis = basis

        def make(name, seed):
            kw, target = SCENARIOS[name]
            return Other(seed=seed, **kw), target

        R.make = make
        R.TEST_SEEDS = list(range(500000, 500040))
        for scn in scns:
            res = {m: R.evaluate(m, scn, R.tune(m, scn)) for m in METHODS}
            rows.append((basis, scn, res))
            print(basis, scn, "  ".join(f"{m}={res[m]['succ']:.0f}/{res[m]['pairs']:.0f}" for m in METHODS), flush=True)
    with open("transfer_table.tex", "w") as f:
        f.write("\\begin{tabular}{llrrrrr}\n\\toprule\ntransform & scenario & " + " & ".join(METHODS) + "\\\\\n\\midrule\n")
        for k, (basis, scn, res) in enumerate(rows):
            if k and scn == scns[0]:
                f.write("\\midrule\n")
            f.write(f"{basis if scn == scns[0] else ''} & {scn} & " + " & ".join(f"{res[m]['succ']:.0f}/{res[m]['pairs']:.0f}" for m in METHODS) + "\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
