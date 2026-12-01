"""Small Qiskit demonstrators for the two primitives QNIHT leans on.

1. swap_test_overlap_sq : estimate |<a|b>|^2 by sampling (stand-in for inner
   product estimation). Sampling needs ~1/eps^2 shots; amplitude estimation
   would need ~1/eps but is not implemented here.
2. grover_threshold     : Grover search that marks indices j with |u_j| >= tau
   (stand-in for selecting the entries above a threshold / for top-s selection).
   The phase oracle is built directly from the classical array u as a diagonal
   gate. That is a demonstrator only: it is not an efficient circuit for
   computing u_j.

Tested with qiskit 2.6.x and qiskit-aer 0.18.x.
"""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import DiagonalGate, StatePreparation
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator


def _n_qubits(vec) -> int:
    n = int(np.log2(len(vec)))
    if 2 ** n != len(vec):
        raise ValueError("vector length must be a power of two")
    return n


def swap_test_circuit(a: np.ndarray, b: np.ndarray) -> QuantumCircuit:
    n = _n_qubits(a)
    qc = QuantumCircuit(1 + 2 * n, 1)
    qc.append(StatePreparation(a / np.linalg.norm(a)), range(1, 1 + n))
    qc.append(StatePreparation(b / np.linalg.norm(b)), range(1 + n, 1 + 2 * n))
    qc.h(0)
    for i in range(n):
        qc.cswap(0, 1 + i, 1 + n + i)
    qc.h(0)
    qc.measure(0, 0)
    return qc


def swap_test_overlap_sq(a, b, shots: int = 20000, seed: int = 0) -> float:
    """Estimate |<a_hat|b_hat>|^2 = 1 - 2 P(ancilla = 1)."""
    sim = AerSimulator(seed_simulator=seed)
    qc = transpile(swap_test_circuit(np.asarray(a, float), np.asarray(b, float)), sim)
    counts = sim.run(qc, shots=shots).result().get_counts()
    p1 = counts.get("1", 0) / shots
    return float(max(0.0, 1.0 - 2.0 * p1))


def grover_threshold(u: np.ndarray, tau: float, iterations=None) -> dict:
    """Grover search for indices with |u_j| >= tau on log2(len(u)) qubits.

    Returns the number of marked items M, the iteration count used, the exact
    success probability from the statevector, and the classical-scan count N.
    """
    u = np.asarray(u, float)
    n = _n_qubits(u)
    N = len(u)
    marked = np.abs(u) >= tau
    M = int(marked.sum())
    if M == 0:
        raise ValueError("no entry reaches the threshold")
    if iterations is None:
        iterations = int(np.floor(np.pi / 4 * np.sqrt(N / M)))

    oracle = DiagonalGate([-1.0 if m else 1.0 for m in marked])
    zero_phase = DiagonalGate([1.0] + [-1.0] * (N - 1))      # 2|0><0| - I

    qc = QuantumCircuit(n)
    qc.h(range(n))
    for _ in range(iterations):
        qc.append(oracle, range(n))
        qc.h(range(n))
        qc.append(zero_phase, range(n))
        qc.h(range(n))

    probs = Statevector(qc).probabilities()
    return {"N": N, "M": M, "iterations": iterations,
            "p_success": float(probs[marked].sum()),
            "classical_checks": N}
