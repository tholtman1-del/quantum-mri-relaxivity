"""Trotterised quantum evolution compiler (goal G2). Requires the ``quantum`` extra (qiskit)."""

from .benchmark import (
    TrotterPoint,
    cheapest_within,
    exact_fid,
    pareto_front,
    trotter_curve,
    trotter_fid,
    trotter_sweep,
    unitary_version,
)
from .hardware import BASIS_GATES, heavy_hex, route
from .pauli_map import PairTerm, PauliHamiltonian, coupling_scale_hz, pauli_hamiltonian, reverse_qubit_order
from .trotter import TrotterCompiler, append_pair_evolution, edge_coloring, initial_branches

__all__ = [
    "BASIS_GATES",
    "PairTerm",
    "PauliHamiltonian",
    "TrotterCompiler",
    "TrotterPoint",
    "append_pair_evolution",
    "cheapest_within",
    "coupling_scale_hz",
    "edge_coloring",
    "exact_fid",
    "heavy_hex",
    "initial_branches",
    "pareto_front",
    "pauli_hamiltonian",
    "reverse_qubit_order",
    "route",
    "trotter_curve",
    "trotter_fid",
    "trotter_sweep",
    "unitary_version",
]
