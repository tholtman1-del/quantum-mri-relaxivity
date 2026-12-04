"""Suzuki-Trotter circuit compiler for coupled spin-1/2 Hamiltonians (goal G2).

Structure of one step
---------------------
* The Hamiltonian is split into *blocks*: one block of single-qubit ``Z``
  fields, plus pair terms edge-coloured into layers of disjoint pairs. Every
  term in a block commutes with the others, so each block is applied exactly
  and in parallel; Trotter error only comes from non-commuting blocks.
* Each pair term ``exp(-i dt (xx XX + yy YY + zz ZZ))`` is one exact two-qubit
  gate: 3 CNOTs (2 CNOTs if only ``ZZ``), i.e. the KAK-optimal count.
* 1st order: ``B_0(dt) B_1(dt) ... B_m(dt)``.
* 2nd order (Strang): ``B_0(dt/2) ... B_{m-1}(dt/2) B_m(dt) B_{m-1}(dt/2) ... B_0(dt/2)``.
  The block order is chosen so the most expensive pair layer is outermost
  (merged across consecutive steps, ``B_0(dt/2) B_0(dt/2) = B_0(dt)`` exactly)
  and the second most expensive is in the middle (applied once per step).

Pulses use Qiskit's ``RGate(theta, phi) = exp(-i theta/2 (cos phi X + sin phi Y))``,
identical to the classical solver's pulse convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from qiskit import QuantumCircuit

from ..classical_solver.hamiltonian import SpinSystem
from .pauli_map import PairTerm, PauliHamiltonian, pauli_hamiltonian

HALF_PI = np.pi / 2


def append_pair_evolution(qc: QuantumCircuit, term: PairTerm, dt: float) -> None:
    """Append ``exp(-i dt (xx XX + yy YY + zz ZZ))`` on ``(term.i, term.j)``.

    3-CNOT template (Vatan & Williams, PRA 69, 032315 (2004)), verified
    numerically in the test suite; 2 CNOTs for a pure ``ZZ`` term.
    """
    a, b, c = term.xx * dt, term.yy * dt, term.zz * dt
    q0, q1 = term.i, term.j
    if term.zz_only:
        if term.zz != 0.0:
            qc.cx(q0, q1)
            qc.rz(2 * c, q1)
            qc.cx(q0, q1)
        return
    qc.rz(HALF_PI, q1)
    qc.cx(q1, q0)
    qc.rz(2 * c + HALF_PI, q0)
    qc.ry(2 * a + HALF_PI, q1)
    qc.cx(q0, q1)
    qc.ry(-2 * b - HALF_PI, q1)
    qc.cx(q1, q0)
    qc.rz(-HALF_PI, q0)


def edge_coloring(pairs: list[PairTerm]) -> list[list[PairTerm]]:
    """Greedy edge colouring: layers of qubit-disjoint pair terms (<= 2*maxdeg - 1 layers)."""
    degree: dict[int, int] = {}
    for p in pairs:
        degree[p.i] = degree.get(p.i, 0) + 1
        degree[p.j] = degree.get(p.j, 0) + 1
    order = sorted(pairs, key=lambda p: -(degree[p.i] + degree[p.j]))
    layers: list[list[PairTerm]] = []
    used: list[set[int]] = []
    for p in order:
        for layer, qubits in zip(layers, used):
            if p.i not in qubits and p.j not in qubits:
                layer.append(p)
                qubits.update((p.i, p.j))
                break
        else:
            layers.append([p])
            used.append({p.i, p.j})
    return layers


@dataclass
class Block:
    kind: str  # "z" or "pairs"
    terms: list[PairTerm] | np.ndarray

    @property
    def cx_cost(self) -> int:
        return 0 if self.kind == "z" else sum(t.cx_cost for t in self.terms)


class TrotterCompiler:
    """Builds Trotterised evolution / FID circuits for a :class:`SpinSystem`.

    Parameters
    ----------
    order : 1 or 2 (Suzuki-Trotter order).
    cutoff, secular_ratio : passed to :func:`pauli_hamiltonian` (term pruning).
    """

    def __init__(self, system: SpinSystem, order: int = 1, cutoff: float = 0.0, secular_ratio: float | None = None):
        if order not in (1, 2):
            raise ValueError("order must be 1 or 2")
        self.system = system
        self.order = order
        self.n = system.n
        self.ham: PauliHamiltonian = pauli_hamiltonian(system, cutoff, secular_ratio)
        self.layers = edge_coloring(self.ham.pairs)
        zblock = [Block("z", self.ham.z)] if np.any(self.ham.z != 0) else []
        pblocks = [Block("pairs", layer) for layer in self.layers]
        if order == 1:
            self.blocks = zblock + pblocks
        else:
            pblocks.sort(key=lambda b: -b.cx_cost)
            if len(pblocks) >= 2:
                self.blocks = [pblocks[0]] + zblock + pblocks[2:] + [pblocks[1]]
            else:
                self.blocks = pblocks + zblock

    # ------------------------------------------------------------- blocks
    def _apply(self, qc: QuantumCircuit, block: Block, dt: float) -> None:
        if block.kind == "z":
            for q, h in enumerate(block.terms):
                if h != 0.0:
                    qc.rz(2 * h * dt, q)
        else:
            for term in block.terms:
                append_pair_evolution(qc, term, dt)

    def _strang_inner(self, qc: QuantumCircuit, dt: float) -> None:
        """Everything except the outermost block of a 2nd-order step."""
        inner = self.blocks[1:]
        for b in inner[:-1]:
            self._apply(qc, b, dt / 2)
        if inner:
            self._apply(qc, inner[-1], dt)
        for b in reversed(inner[:-1]):
            self._apply(qc, b, dt / 2)

    def step(self, dt: float) -> QuantumCircuit:
        """One (unmerged) Trotter step ``U(dt)``."""
        qc = QuantumCircuit(self.n, name=f"trotter{self.order}")
        if self.order == 1 or len(self.blocks) == 1:
            for b in self.blocks:
                self._apply(qc, b, dt)
        else:
            self._apply(qc, self.blocks[0], dt / 2)
            self._strang_inner(qc, dt)
            self._apply(qc, self.blocks[0], dt / 2)
        return qc

    def evolution(self, t, n_steps: int) -> QuantumCircuit:
        """``U(t) ~ step(t/n)^n``; for 2nd order, adjacent outer half-blocks are merged.

        ``t`` may be a :class:`qiskit.circuit.Parameter`: the resulting parametric
        circuit is transpiled once and bound per time point (structural gate count,
        no angle-specific simplifications).
        """
        if n_steps < 1:
            raise ValueError("n_steps must be >= 1")
        dt = t / n_steps
        if self.order == 1 or len(self.blocks) == 1:
            qc = QuantumCircuit(self.n, name="U")
            for _ in range(n_steps):
                qc.compose(self.step(dt), inplace=True)
            return qc
        qc = QuantumCircuit(self.n, name="U")
        self._apply(qc, self.blocks[0], dt / 2)
        for k in range(n_steps):
            self._strang_inner(qc, dt)
            self._apply(qc, self.blocks[0], dt if k < n_steps - 1 else dt / 2)
        return qc

    def cx_count(self, n_steps: int) -> int:
        """Logical CNOT count of :meth:`evolution` (before routing)."""
        return int(self.evolution(1.0, n_steps).count_ops().get("cx", 0))

    # ---------------------------------------------------------- experiments
    def excitation(self, branch: tuple[int, ...] | None = None, species: str = "1H") -> QuantumCircuit:
        """Prepare computational basis state ``branch`` then apply ``90_y`` to the observed spins."""
        qc = QuantumCircuit(self.n, name="prep")
        for q, bit in enumerate(branch or ()):
            if bit:
                qc.x(q)
        for q in self.system.indices(species):
            qc.r(HALF_PI, HALF_PI, q)
        return qc

    def fid_circuit(self, t, n_steps: int, branch=None, species: str = "1H") -> QuantumCircuit:
        """Excitation + evolution; pass a ``Parameter`` for ``t`` to get a parametric circuit."""
        qc = self.excitation(branch, species)
        qc.compose(self.evolution(t, n_steps), inplace=True)
        return qc

    def parametric_evolution(self, n_steps: int):
        """``(circuit, t_parameter)``: the evolution circuit with symbolic total time."""
        from qiskit.circuit import Parameter

        t = Parameter("t")
        return self.evolution(t, n_steps), t


def initial_branches(system: SpinSystem, max_mixed: int = 10) -> list[tuple[tuple[int, ...], float]]:
    """Decompose the (diagonal) equilibrium state into weighted computational basis states.

    Spins with ``p = 1`` start in ``|0>``; spins with ``p < 1`` contribute two
    branches with weights ``(1 +- p)/2``. Unitary circuits are run per branch
    and expectation values are averaged with these weights.
    """
    mixed = [i for i, p in enumerate(system.polarization) if p < 1.0]
    if len(mixed) > max_mixed:
        raise ValueError(f"{len(mixed)} mixed spins -> 2^{len(mixed)} branches; sample instead")
    out = []
    for bits in product((0, 1), repeat=len(mixed)):
        state = [0] * system.n
        w = 1.0
        for i, b in zip(mixed, bits):
            state[i] = b
            p = system.polarization[i]
            w *= (1 + p) / 2 if b == 0 else (1 - p) / 2
        if w > 0:
            out.append((tuple(state), w))
    return out
