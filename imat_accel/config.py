"""Single source of truth for paths and for the protocol constants shared by all experiments.

* Every script runs from imat_accel/ and writes only to results/ (json, tex tables) and figures/ (png).
* sync_report.py copies exactly the files that report/proposal.tex uses into report/results and report/figures.
* Protocol of Sec. 10: parameters are tuned on the TUNE seeds and evaluated on the 20 held-out TEST seeds.
Change a grid or a scenario here, then run `python run_all.py` (it re-runs what became stale)."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = "results", "figures"
REPORT = os.path.join("..", "report")

TUNE, TEST = list(range(100, 108)), list(range(20))
MAXIT = 300
ALPHAS = [0.05, 0.07, 0.1, 0.14, 0.2, 0.28, 0.4, 0.57, 0.8]   # sqrt(2) spacing (was factor 2)
NU_GRID = (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6)               # safety factor of T2 (was 0.5, 1, 2, 4)
DELTA_GRID = (1, 2, 3, 4, 6)                                      # growth of T3 in coefficients per iteration (was 1, 2, 4)

# name: (make_problem kwargs, target dB)
SCEN = {
    "S1a sparse K=30":          (dict(K=30, p=0.3, amp="flat"), 40),
    "S1b sparse K=60":          (dict(K=60, p=0.3, amp="flat"), 40),
    "S1c separated mags K=40":  (dict(K=40, p=0.3, amp="geom"), 40),
    "S1d compressible q=1.2":   (dict(p=0.4, amp="powerlaw", q=1.2), 20),
    "S3a low-pass support K=40": (dict(K=40, p=0.3, amp="flat", support="lowpass"), 40),
    "S3b burst loss K=30":      (dict(K=30, p=0.4, amp="flat", mask_kind="burst"), 40),
    "S4 filtered (fc=0.35N)":   (dict(K=30, p=0.4, amp="flat", cutoff=0.35), 40),
}
