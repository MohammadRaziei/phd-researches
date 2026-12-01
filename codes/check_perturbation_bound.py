"""Numerical check of the one-step inequality behind the perturbation bound (reports/draft.tex).

For IHT with an inexact sweep,
    x_{k+1} = H_s( x_k + Phi^T (y - Phi x_k) + g_k ),   y = Phi x* + e,
the proof gives, with instance-specific constants,
    ||x* - x_{k+1}|| <= 2 d_W ||x* - x_k|| + 2 ||Phi_T|| ||e|| + 2 sqrt(|T|) ||g_k||_inf,
where T = supp(x*) U supp(x_{k+1}), W = T U supp(x_k), d_W = ||Phi_W^T Phi_W - I||_2
(d_W <= delta_{3s} and ||Phi_T|| <= sqrt(1 + delta_{2s}) under RIP).

Usage:  python codes/check_perturbation_bound.py
"""
import numpy as np


def hard_threshold(u, s):
    out = np.zeros_like(u)
    keep = np.argpartition(-np.abs(u), s - 1)[:s]
    out[keep] = u[keep]
    return out


def check(trials=300, steps=15, n=80, m=160, s=4, seed=0):
    """Return (steps checked, violations, max lhs/rhs)."""
    rng = np.random.default_rng(seed)
    total = viol = 0
    worst = 0.0
    for _ in range(trials):
        Phi = rng.standard_normal((n, m)) / np.sqrt(n)
        x = np.zeros(m)
        x[rng.choice(m, s, replace=False)] = rng.standard_normal(s)
        e = 0.01 * rng.standard_normal(n)
        y = Phi @ x + e
        xk = np.zeros(m)
        for _ in range(steps):
            g = rng.uniform(-1, 1, m) * 10 ** rng.uniform(-4, -1)
            xn = hard_threshold(xk + Phi.T @ (y - Phi @ xk) + g, s)
            T = np.union1d(np.flatnonzero(x), np.flatnonzero(xn))
            W = np.union1d(T, np.flatnonzero(xk))
            PW = Phi[:, W]
            dW = np.linalg.norm(PW.T @ PW - np.eye(len(W)), 2)
            lhs = np.linalg.norm(x - xn)
            rhs = (2 * dW * np.linalg.norm(x - xk) + 2 * np.linalg.norm(Phi[:, T], 2) * np.linalg.norm(e)
                   + 2 * np.sqrt(len(T)) * np.max(np.abs(g)))
            total += 1
            viol += lhs > rhs * (1 + 1e-12)
            worst = max(worst, lhs / rhs)
            xk = xn
    return total, viol, worst


if __name__ == "__main__":
    total, viol, worst = check()
    print(f"steps checked: {total}  violations: {viol}  max lhs/rhs: {worst:.3f}")
