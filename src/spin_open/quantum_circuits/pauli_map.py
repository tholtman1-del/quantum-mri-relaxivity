"""Map a :class:`SpinSystem` Hamiltonian onto qubit Pauli terms.

With ``I = sigma/2`` (and spin ``i`` -> qubit ``i``)::

    w_i Iz_i                         -> (w_i / 2) Z_i
    2 pi J (I_i . I_j)               -> (pi J / 2)(XX + YY + ZZ)
    D (3 Iz Iz - I . I)              -> (D / 4)(2 ZZ - XX - YY)
    heteronuclear (2 pi J + 2 D) IzIz-> ((2 pi J + 2 D) / 4) ZZ

so every pair contributes ``xx XX + yy YY + zz ZZ`` with three mutually
commuting terms. One pair term is therefore implemented *exactly* by a single
two-qubit gate: 3 CNOTs in general, 2 when only ``ZZ`` remains.

Qubit ordering: spin ``i`` is Qiskit qubit ``i``. Qiskit is little-endian, so
the dense matrix of :meth:`PauliHamiltonian.to_sparse_pauli_op` equals the
classical ``SpinSystem.hamiltonian()`` only after :func:`reverse_qubit_order`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..classical_solver.hamiltonian import SpinSystem


@dataclass(frozen=True)
class PairTerm:
    """``exp(-i t (xx XX + yy YY + zz ZZ))`` on qubits ``(i, j)``; coefficients in rad/s."""

    i: int
    j: int
    xx: float
    yy: float
    zz: float

    @property
    def zz_only(self) -> bool:
        return self.xx == 0.0 and self.yy == 0.0

    @property
    def strength(self) -> float:
        return max(abs(self.xx), abs(self.yy), abs(self.zz))

    @property
    def cx_cost(self) -> int:
        return 2 if self.zz_only else 3


@dataclass
class PauliHamiltonian:
    n: int
    z: np.ndarray  # coefficient of Z_i (rad/s)
    pairs: list[PairTerm]
    dropped: list[PairTerm] = field(default_factory=list)
    truncated: list[tuple[int, int]] = field(default_factory=list)  # pairs reduced to ZZ (secular)

    def to_sparse_pauli_op(self, include_dropped: bool = False):
        from qiskit.quantum_info import SparsePauliOp

        terms = [("Z", [i], float(c)) for i, c in enumerate(self.z) if c != 0.0]
        for p in self.pairs + (self.dropped if include_dropped else []):
            for lab, c in (("XX", p.xx), ("YY", p.yy), ("ZZ", p.zz)):
                if c != 0.0:
                    terms.append((lab, [p.i, p.j], float(c)))
        if not terms:
            terms = [("I", [0], 0.0)]
        return SparsePauliOp.from_sparse_list(terms, num_qubits=self.n).simplify()

    @property
    def dropped_norm(self) -> float:
        """Upper bound on ``||H_exact - H_kept||`` from pruned/truncated terms (rad/s)."""
        return float(sum(abs(p.xx) + abs(p.yy) + abs(p.zz) for p in self.dropped))


def pauli_hamiltonian(system: SpinSystem, cutoff: float = 0.0, secular_ratio: float | None = None) -> PauliHamiltonian:
    """Pauli decomposition of ``system.hamiltonian()``.

    Parameters
    ----------
    cutoff : drop pair terms whose largest coefficient is below ``cutoff``
        (rad/s). This prunes weak long-range dipolar couplings to save gates.
    secular_ratio : if given, homonuclear pairs with
        ``|w_i - w_j| > secular_ratio * |coupling|`` keep only their ``ZZ``
        part (weak-coupling approximation, error ~ coupling^2 / |dw|). This
        saves one CNOT per pair and removes the dominant Trotter error.
    """
    n = system.n
    z = system.offsets / 2
    pairs, dropped, truncated = [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            jw, d = 2 * np.pi * system.J[i, j], system.D[i, j]
            if jw == 0.0 and d == 0.0:
                continue
            zz = (jw + 2 * d) / 4
            hetero = system.secular_heteronuclear and system.species[i] != system.species[j]
            xx = yy = 0.0 if hetero else (jw - d) / 4
            term = PairTerm(i, j, xx, yy, zz)
            if not hetero and secular_ratio is not None:
                scale = max(abs(jw), abs(d))
                if abs(system.offsets[i] - system.offsets[j]) > secular_ratio * scale:
                    truncated.append((i, j))
                    term = PairTerm(i, j, 0.0, 0.0, zz)
            if term.strength < cutoff:
                dropped.append(term)
                continue
            pairs.append(term)
    return PauliHamiltonian(n, z, pairs, dropped, truncated)


def reverse_qubit_order(matrix: np.ndarray) -> np.ndarray:
    """Convert a dense operator between big-endian (classical solver) and little-endian (Qiskit)."""
    d = matrix.shape[0]
    n = int(round(np.log2(d)))
    t = np.asarray(matrix).reshape([2] * (2 * n))
    perm = list(range(n - 1, -1, -1)) + list(range(2 * n - 1, n - 1, -1))
    return t.transpose(perm).reshape(d, d)


def coupling_scale_hz(system: SpinSystem) -> float:
    """Largest pair coupling in Hz, ``max(|J_ij|, |D_ij| / 2 pi)``: the unit for ``t_max * J``."""
    return float(max(np.max(np.abs(system.J)), np.max(np.abs(system.D)) / (2 * np.pi)))
