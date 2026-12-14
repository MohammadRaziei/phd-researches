"""Simulation scenarios (all with N = 1024 and the DCT-II unless stated otherwise).

Six main scenarios S1-S6 vary the sparsity, the amplitude range, the support, the mask and the operator; three harder
ones H1-H3 have few measurements per nonzero or dense sampling.  ``legacy`` is the name used in the earlier draft
(papers/rescue/) so that numbers can be compared.
"""
from __future__ import annotations

from dataclasses import dataclass

from .problem import Problem, make_problem


@dataclass(frozen=True)
class Scenario:
    key: str
    legacy: str
    title: str
    K: int
    p: float
    amplitude: str = "flat"
    support: str = "random"
    mask_kind: str = "bernoulli"
    cutoff: float | None = None
    N: int = 1024

    def make(self, seed: int, noise_snr_db=None, basis: str = "dct") -> Problem:
        return make_problem(N=self.N, K=self.K, p=self.p, amplitude=self.amplitude, support=self.support,
                            mask_kind=self.mask_kind, cutoff=self.cutoff, noise_snr_db=noise_snr_db, seed=seed,
                            basis=basis)


SCENARIOS = {s.key: s for s in (
    Scenario("S1", "S1a", "Sparse reference", K=30, p=0.3),
    Scenario("S2", "S1b", "More nonzeros", K=60, p=0.3),
    Scenario("S3", "S1c", "Wide dynamic range", K=40, p=0.3, amplitude="geometric"),
    Scenario("S4", "S3a", "Low-pass support", K=40, p=0.3, support="lowpass"),
    Scenario("S5", "S3b", "Burst loss", K=30, p=0.4, mask_kind="burst"),
    Scenario("S6", "S4", "Filtered", K=30, p=0.4, cutoff=0.35),
    Scenario("H1", "p.15 K30", "Few measurements", K=30, p=0.15),
    Scenario("H2", "p.3 K70", "Many nonzeros", K=70, p=0.3),
    Scenario("H3", "p.7 K30", "Dense sampling", K=30, p=0.7),
)}
MAIN = tuple(k for k in SCENARIOS if k.startswith("S"))
HARD = tuple(k for k in SCENARIOS if k.startswith("H"))
