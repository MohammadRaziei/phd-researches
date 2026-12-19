"""sparse_doa: K-free / sigma-free sparse DOA with off-grid refinement (array and compressive RIS).

Pipeline:  candidates (IMAT or OMP)  ->  Gauss-Newton angle refinement for k = 1..kmax
           ->  model-order selection on the refined residual energy (V2 rule).
"""
from .array import steer, steer_deriv
from .models import FullArray, CompressiveRIS
from .recovery import imat, peaks_all
from .refine import energy, gauss_newton
from .order import lnC, scores, pick_disc
from .pipeline import imat_path, omp_path, estimate_doa
from .sim import draw_angles

__all__ = ["steer", "steer_deriv", "FullArray", "CompressiveRIS", "imat", "peaks_all", "energy",
           "gauss_newton", "lnC", "scores", "pick_disc", "imat_path", "omp_path", "estimate_doa",
           "draw_angles"]
