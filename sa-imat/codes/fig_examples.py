"""Figure: one problem of every scenario (first test seed, no selection): observed samples (input), true signal, SA-IMAT output after 60 pairs.
The signal is x = Psi^T D c in the sample domain (D = transfer filter of S4, identity elsewhere); a window of 96 samples is shown."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.fft import idct
from scenarios import SCENARIOS, make, TEST_SEEDS
from sa_imat import solve

HERE = os.path.dirname(os.path.abspath(__file__))
SEED, W0, W1 = TEST_SEEDS[0], 0, 96

if __name__ == "__main__":
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.9))
    for ax, scn in zip(axs.ravel(), SCENARIOS):
        prob, tgt = make(scn, SEED)
        r = solve("sa", prob, None, 200, tgt, min_it=60)
        x_true = idct(prob.d * prob.c_true, norm="ortho")
        x_hat = idct(prob.d * r["c_min"], norm="ortho")
        n = np.arange(W0, W1); obs = prob.mask[W0:W1]
        ax.plot(n, x_true[W0:W1], color="0.55", lw=1.0, label="true signal")
        ax.plot(n[obs], prob.y[W0:W1][obs], ".", ms=3, color="tab:blue", label="observed (input)")
        ax.plot(n, x_hat[W0:W1], color="tab:red", lw=0.9, ls="--", label="SA-IMAT (output)")
        kw = SCENARIOS[scn][0]
        ax.set_title(f"{scn}: $K$={kw['K']}, $p$={kw['p']}\nSNR$_{{60}}$ = {r['snr'][59]:.0f} dB", fontsize=7)
        ax.tick_params(labelsize=6)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, frameon=False)
    for ax in axs[1]: ax.set_xlabel("sample $n$", fontsize=7)
    plt.tight_layout(rect=(0, 0.06, 1, 1)); plt.savefig(os.path.join(HERE, "..", "article", "fig_examples.pdf"))
    for scn in SCENARIOS:
        prob, tgt = make(scn, SEED); r = solve("sa", prob, None, 200, tgt, min_it=60)
        print(f"{scn}: SNR60 = {r['snr'][59]:.1f} dB, target hit = {r['hit']}")
