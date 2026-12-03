"""Scenario definitions and protocol constants (N = 1024, DCT-II).  name: (make_problem kwargs, target SNR in dB for noise-free runs)."""
SCEN = {
    "S1a sparse K=30":           (dict(K=30, p=0.3, amp="flat"), 40),
    "S1b sparse K=60":           (dict(K=60, p=0.3, amp="flat"), 40),
    "S1c separated mags K=40":   (dict(K=40, p=0.3, amp="geom"), 40),
    "S1d compressible q=1.2":    (dict(p=0.4, amp="powerlaw", q=1.2), 20),
    "S3a low-pass support K=40": (dict(K=40, p=0.3, amp="flat", support="lowpass"), 40),
    "S3b burst loss K=30":       (dict(K=30, p=0.4, amp="flat", mask_kind="burst"), 40),
    "S4 filtered (fc=0.35N)":    (dict(K=30, p=0.4, amp="flat", cutoff=0.35), 40),
}
TUNE, TEST = list(range(100, 108)), list(range(20))      # tuning seeds, held-out test seeds
NOISE_LEVELS = [40, 30, 20, 10]                           # input SNR in dB
GAP_OK = 3.0                                              # success: stopped and within 3 dB of least squares on the true support
