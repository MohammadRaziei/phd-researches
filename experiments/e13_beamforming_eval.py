"""E13  Beamforming-level evaluation of the K-free / sigma-free pipeline (V2, gamma = 1.5).

PART A  RIS phase configuration (compressive measurements, N = 64, T < N, model of E11).
  c = sum_k s_k a(theta_k);  pipeline -> theta_hat;  amplitudes by LS on the T measurements;
  c_hat = a(theta_hat) x_hat;  phases phi_n = -angle(c_hat_n);  G = |sum e^{j phi} c|^2 / (sum |c|)^2 (1 = 0 dB).
  References: genie angles (true theta, LS amplitudes), 2-bit phase quantisation, snap to the 1-deg grid,
  random phases (G = ||c||^2 / (sum|c|)^2).
PART B  Array multi-target beamformer (M = 25, full array): LCMV with identity covariance,
  w = C (C^H C)^-1 1, C = [a(theta_hat_k)].  Reported: output-SNR ratio |w^H a|^2/||w||^2 versus the genie
  beamformer built from the true angles.  CAUTION: for the 4-deg pair the true angles lie ON the 2-deg grid
  (snap-to-grid is then a genie) and the ratio can exceed 100 % (the genie LCMV is ill conditioned), so that
  case is not a meaningful loss measure.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sparse_doa import (CompressiveRIS, FullArray, steer, imat_path, omp_path, energy, scores, draw_angles)

N, GAMMA = 64, 1.5


# ------------------------------------------------------------------ PART A
def gain(c_hat, c, bits=None):
    ph = -np.angle(c_hat)
    if bits:
        q = 2 * np.pi / 2 ** bits
        ph = np.round(ph / q) * q
    return abs(np.sum(np.exp(1j * ph) * c)) ** 2 / np.sum(np.abs(c)) ** 2


def chat_from(model, th, y):
    a = steer(th, model.m)
    x, *_ = np.linalg.lstsq(model.apply(a), y, rcond=None)
    return a @ x


def snap(model, th, step):
    i = np.clip(np.round((np.rad2deg(th) + 90) / step), 0, model.G - 1).astype(int)
    return model.thg[i]


def part_a(T, K, snr, runs=60, seed=81):
    model = CompressiveRIS(N=N, T=T)
    rng = np.random.default_rng(seed)
    sig2 = K * N / 10 ** (snr / 10)
    rows = ["genie angles", "genie, 2-bit", "IMAT V2", "IMAT V2, 2-bit", "IMAT V2, snap-to-grid",
            "OMP V2", "OMP V2, 2-bit", "random phase"]
    G = {r: [] for r in rows}
    for _ in range(runs):
        truth = draw_angles(K, rng)
        s = np.exp(2j * np.pi * rng.random(K))
        c = steer(np.deg2rad(truth), model.m) @ s
        y = model.Phi @ c + np.sqrt(sig2 / 2) * (rng.standard_normal(T) + 1j * rng.standard_normal(T))
        ch = chat_from(model, np.deg2rad(truth), y)
        G["genie angles"].append(gain(ch, c))
        G["genie, 2-bit"].append(gain(ch, c, 2))
        G["random phase"].append(np.sum(np.abs(c) ** 2) / np.sum(np.abs(c)) ** 2)
        for g, fn in (("IMAT", imat_path), ("OMP", omp_path)):
            path = fn(model, y, K + 5)
            e = np.array([energy(model, th, y) for th in path])
            ks = np.arange(1, len(path) + 1)
            th = path[int(np.argmin(scores(e, ks, T, model.G, GAMMA)["v2"]))]
            ch = chat_from(model, th, y)
            G[f"{g} V2"].append(gain(ch, c))
            G[f"{g} V2, 2-bit"].append(gain(ch, c, 2))
            if g == "IMAT":
                G["IMAT V2, snap-to-grid"].append(gain(chat_from(model, snap(model, th, 1.0), y), c))
    print(f"\n--- RIS phase alignment: T={T}, K={K}, SNR={snr} dB ({runs} runs) ---")
    print(f"{'':24s} {'mean G':>8s} {'median dB':>10s} {'p10 dB':>8s}")
    for r in rows:
        g = np.array(G[r])
        print(f"{r:24s} {100*np.mean(g):7.1f}% {10*np.log10(np.median(g)):10.2f} "
              f"{10*np.log10(np.percentile(g, 10)):8.2f}")


# ------------------------------------------------------------------ PART B
def lcmv(C):
    k = C.shape[1]
    return C @ np.linalg.solve(C.conj().T @ C + 1e-9 * np.eye(k), np.ones(k))


def ratios(w, A_true, w0):
    g = np.abs(w.conj() @ A_true) ** 2 / np.vdot(w, w).real
    g0 = np.abs(w0.conj() @ A_true) ** 2 / np.vdot(w0, w0).real
    return g / g0


def part_b(name, ang, snr, runs=100, seed=91, gamma=GAMMA):
    M, step = 25, 2.0
    truth, K = np.array(ang), len(ang)
    model = FullArray(M, step_deg=step)
    At = model.eff(np.deg2rad(truth))
    w0 = lcmv(At)
    rng = np.random.default_rng(seed)
    sig2 = K / 10 ** (snr / 10)
    rows = ["genie angles", "IMAT V2", "IMAT V2, on-grid", "OMP V2", "OMP V2, on-grid"]
    mean_r = {r: [] for r in rows}
    worst_r = {r: [] for r in rows}
    for _ in range(runs):
        s = np.exp(2j * np.pi * rng.random(K))
        y = At @ s + np.sqrt(sig2 / 2) * (rng.standard_normal(M) + 1j * rng.standard_normal(M))
        cand = {"genie angles": np.deg2rad(truth)}
        for g, fn in (("IMAT", imat_path), ("OMP", omp_path)):
            path = fn(model, y, K + 5)
            e = np.array([energy(model, th, y) for th in path])
            ks = np.arange(1, len(path) + 1)
            th = path[int(np.argmin(scores(e, ks, M, model.G, gamma)["v2"]))]
            cand[f"{g} V2"] = th
            cand[f"{g} V2, on-grid"] = snap(model, th, step)
        for r in rows:
            rr = ratios(lcmv(steer(cand[r], model.m)), At, w0)
            mean_r[r].append(np.mean(rr))
            worst_r[r].append(np.min(rr))
    print(f"\n--- array LCMV, {name}, SNR={snr} dB ({runs} runs) ---")
    print(f"{'':20s} {'mean ratio':>11s} {'median dB':>10s} {'p10 worst-target dB':>20s}")
    for r in rows:
        a, b = np.array(mean_r[r]), np.array(worst_r[r])
        print(f"{r:20s} {100*np.mean(a):10.1f}% {10*np.log10(np.median(a)):10.2f} "
              f"{10*np.log10(max(np.percentile(b, 10), 1e-12)):20.2f}")


if __name__ == "__main__":
    for T, K, snr in ((48, 4, 15), (48, 7, 15), (48, 10, 15), (32, 7, 15)):
        part_a(T, K, snr)
    for name, ang in (("far targets", [-12.5, 43.85, 76.8]), ("pair 4 deg", [-12.5, 40.0, 44.0])):
        for snr in (10, 15):
            part_b(name, ang, snr)
