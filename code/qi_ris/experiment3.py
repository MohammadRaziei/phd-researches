"""
Corrected comparison.
 * Coherent-state radar: its exponent is linear in energy, so it can put all energy on the centre tone (CW).
   Hence E_CS = energy needed with the ideal centre-frequency gain kappa0 -- independent of RIS bandwidth.
 * QI needs many modes (time-bandwidth product M = B_used * T); it can choose how much of the RIS band to use.
   E_QI = min over B_used <= B_avail of the uniform-allocation energy.
 * Practical receiver: heuristic -- exponent = 0.5 * optimum (valid only for Ns<<1, N_B>>1). ASSUMPTION.
"""
import json, sys, time
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from qcb import xi_qi, xi_cs

KAPPA0, XI_T, F0 = 0.05, 7.0, 10e9
N_EL, DS = 64, 0.985
NS_G = np.logspace(-6, 1.7, 46)
K_G = np.logspace(-5, np.log10(KAPPA0 * 1.0001), 14)


def ris_gain(f, kind, bits=None, group=8):
    n = np.arange(N_EL) - (N_EL - 1) / 2
    psi = np.pi * (f - F0) / F0 * DS
    err = np.zeros(N_EL)
    if bits is not None:
        ph = np.random.default_rng(0).uniform(0, 2 * np.pi, N_EL)
        st = 2 * np.pi / 2 ** bits
        err = np.round(ph / st) * st - ph
    out = np.zeros_like(f)
    g = np.arange(N_EL) // group
    nl = n - (g * group + (group - 1) / 2 - (N_EL - 1) / 2)
    for i, p in enumerate(psi):
        ph = err + (p * n if kind == "narrowband" else p * nl if kind == "ttd_sub" else 0.0)
        out[i] = np.abs(np.mean(np.exp(1j * ph))) ** 2
    return out


def tables(NB, etaI):
    tq = np.zeros((len(NS_G), len(K_G))); tc = np.zeros_like(tq)
    for i, ns in enumerate(NS_G):
        for j, k in enumerate(K_G):
            tq[i, j] = max(xi_qi(k, ns, NB, etaI), 1e-300)
            tc[i, j] = max(xi_cs(k, ns, NB), 1e-300)
    mk = lambda t: RegularGridInterpolator((np.log(NS_G), np.log(K_G)), np.log(t), bounds_error=False, fill_value=None)
    return mk(tq), mk(tc)


def E_unif(interp, kappas, M, scale=1.0):
    kl = np.log(np.maximum(kappas, 1e-5))
    # infeasible if even N = 50 photons/mode cannot reach the target exponent
    pts = np.stack([np.full_like(kl, np.log(50.0)), kl], axis=1)
    if scale * M * np.mean(np.exp(interp(pts))) < XI_T:
        return np.inf
    lo, hi = np.log(1.0), np.log(50.0 * M)
    for _ in range(60):
        mid = 0.5 * (lo + hi); N = np.exp(mid) / M
        if N > 50:
            val = np.inf
        else:
            pts = np.stack([np.full_like(kl, np.log(max(N, 1e-6))), kl], axis=1)
            val = scale * M * np.mean(np.exp(interp(pts)))
        lo, hi = (lo, mid) if val >= XI_T else (mid, hi)
    return np.exp(0.5 * (lo + hi))


def best_qi(iq, kind, bits, T, Bav, scale=1.0):
    best = (np.inf, None)
    for Bu in np.logspace(6, np.log10(Bav), 16):
        f = F0 + np.linspace(-Bu / 2, Bu / 2, 21)
        kap = KAPPA0 * ris_gain(f, kind, bits) ** 2
        E = E_unif(iq, kap, Bu * T, scale)
        if E < best[0]:
            best = (E, Bu)
    return best


def run(NB, etaI, Ts, Bav, cases):
    iq, ic = tables(NB, etaI)
    # CS reference: all energy on the (ideal-gain) centre tone; use M=1e6 modes to stay inside the table
    Ecs = {}
    for bits in {c[1] for c in cases}:
        g0 = ris_gain(np.array([F0]), "ttd", bits)[0]
        Ecs[bits] = E_unif(ic, np.array([KAPPA0 * g0 ** 2]), 1e6)
    rows = []
    for T in Ts:
        for kind, bits in cases:
            Eq, Bu = best_qi(iq, kind, bits, T, Bav)
            Ep, Bp = best_qi(iq, kind, bits, T, Bav, scale=0.5)
            rows.append({"NB": NB, "etaI": etaI, "T_s": T, "ris": kind, "bits": bits, "B_avail": Bav,
                         "E_CS": Ecs[bits], "E_QI": Eq, "B_used_MHz": Bu / 1e6,
                         "adv_dB": 10 * np.log10(Ecs[bits] / Eq),
                         "E_QI_practical": Ep, "adv_practical_dB": 10 * np.log10(Ecs[bits] / Ep)})
            r = rows[-1]
            print(f"NB={NB:g} eta={etaI} T={T:g}s {kind:10s} bits={bits} E_CS={r['E_CS']:.3e} E_QI={Eq:.3e} "
                  f"Bused={r['B_used_MHz']:7.0f}MHz adv={r['adv_dB']:5.2f}dB  practical={r['adv_practical_dB']:5.2f}dB", flush=True)
    return rows


if __name__ == "__main__":
    t0 = time.time()
    cases = [("ttd", None), ("ttd_sub", None), ("narrowband", None), ("ttd", 2), ("ttd", 1)]
    rows = []
    rows += run(30.0, 1.0, (1e-3,), 2e9, cases)
    rows += run(625.0, 1.0, (1e-3, 1e-1, 1.0), 2e9, cases)
    rows += run(625.0, 0.7, (1e-1, 1.0), 2e9, cases[:3])
    json.dump(rows, open("exp3_results.json", "w"), indent=1)
    print("total", round(time.time() - t0, 1))
