"""Open-system (relaxing) spin dynamics on circuits: two paradigms (goal G3).

Paradigm (b): collision model (``mode="collision"``)
    Each Trotter step ``U(dt)`` is followed, for every relaxing spin, by
    ancilla-reset collisions that implement the Lindblad channels of the
    classical engine exactly for one step:

    * amplitude damping toward ``|0>`` (spin-up), probability ``1 - exp(-g dt)``:
      ``cry(theta) s->a ; cx a->s ; reset a`` with ``sin^2(theta/2) = gamma``;
    * for ``p < 1`` (e.g. the paramagnetic centre) a second, X-conjugated
      collision pumps toward ``|1>`` (generalised amplitude damping);
    * pure dephasing ``rho -> (1-q) rho + q Z rho Z`` with ``1 - 2q = exp(-gamma_phi dt)``:
      ``ry(theta) a ; cz a,s ; reset a``.

    Relaxation is fully programmable (T1, T2 and hence ``r1``, ``r2``, set by
    angles only), at the cost of one ancilla per relaxing spin and about 4
    two-qubit gates per spin per step. The Lie splitting ``e^{L_H dt} e^{L_D dt}``
    has O(dt) error.

Paradigm (a): native relaxation (``mode="native"``)
    The hardware qubit's own T1 plays the spin's T1. A spin relaxation interval
    ``tau`` becomes a physical delay ``tau * T1q / T1_spin``. There are no
    ancillas and no extra gates, but:

    * only ``p = 1`` spins (relaxation toward ``|0>``) can be emulated;
    * the emulated ``T2/T1`` ratio is fixed by the hardware (``T2q/T1q``);
    * accuracy depends on knowing T1q. A drift of T1q rescales every rate by
      the same factor, which a known reference (``[C] = 0``) calibrates out.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit

from ..classical_solver.hamiltonian import SpinSystem
from ..quantum_circuits.trotter import TrotterCompiler, initial_branches

HALF_PI = np.pi / 2


def _theta(prob: float) -> float:
    return 2 * np.arcsin(np.sqrt(np.clip(prob, 0.0, 1.0)))


def append_amplitude_damping(qc: QuantumCircuit, s: int, a: int, gamma: float, toward_one: bool = False) -> None:
    if gamma <= 0:
        return
    if toward_one:
        qc.x(s)
    qc.cry(_theta(gamma), s, a)
    qc.cx(a, s)
    qc.reset(a)
    if toward_one:
        qc.x(s)


def append_dephasing(qc: QuantumCircuit, s: int, a: int, q: float) -> None:
    if q <= 0:
        return
    qc.ry(_theta(q), a)
    qc.cz(a, s)
    qc.reset(a)


class OpenSystemCompiler:
    """Builds FID / inversion-recovery / spin-echo circuits for a relaxing :class:`SpinSystem`.

    Parameters
    ----------
    mode : ``"collision"`` (paradigm b) or ``"native"`` (paradigm a).
    T1q_assumed : qubit T1 (s) used to convert spin time to physical delay (native mode).
    order, cutoff, secular_ratio : passed to :class:`TrotterCompiler` for the coherent part.
    """

    def __init__(self, system: SpinSystem, mode: str = "collision", T1q_assumed: float | None = None,
                 order: int = 1, cutoff: float = 0.0, secular_ratio: float | None = None):
        if mode not in ("collision", "native"):
            raise ValueError("mode must be 'collision' or 'native'")
        self.system, self.mode = system, mode
        self.coherent = TrotterCompiler(system, order=order, cutoff=cutoff, secular_ratio=secular_ratio)
        self.has_hamiltonian = bool(self.coherent.ham.pairs) or bool(np.any(self.coherent.ham.z != 0))
        n = system.n
        self.relaxing = [i for i in range(n) if np.isfinite(system.T1[i]) or system.dephasing_rates()[i] > 0]
        if mode == "native":
            if T1q_assumed is None:
                raise ValueError("native mode needs T1q_assumed")
            if np.any(system.polarization < 1):
                raise ValueError("native relaxation only emulates p = 1 spins (decay toward |0>)")
            self.T1q = T1q_assumed
            self.ancilla = {}
        else:
            self.ancilla = {s: n + k for k, s in enumerate(self.relaxing)}
        self.num_qubits = n + len(self.ancilla)

    # -------------------------------------------------------------- dynamics
    def _dissipate(self, qc: QuantumCircuit, dt: float) -> None:
        sysm = self.system
        if self.mode == "native":
            for s in self.relaxing:
                if np.isfinite(sysm.T1[s]):
                    qc.delay(dt * self.T1q / sysm.T1[s], s, unit="s")
            return
        gphi = sysm.dephasing_rates()
        for s in self.relaxing:
            a, p = self.ancilla[s], sysm.polarization[s]
            if np.isfinite(sysm.T1[s]):
                g = 1.0 / sysm.T1[s]
                append_amplitude_damping(qc, s, a, 1 - np.exp(-g * (1 + p) / 2 * dt))
                if p < 1:
                    append_amplitude_damping(qc, s, a, 1 - np.exp(-g * (1 - p) / 2 * dt), toward_one=True)
            if gphi[s] > 0:
                append_dephasing(qc, s, a, (1 - np.exp(-gphi[s] * dt)) / 2)

    def evolve(self, qc: QuantumCircuit, t: float, n_steps: int) -> None:
        """Append ``n_steps`` of [coherent step, dissipation] covering time ``t``."""
        if t <= 0:
            return
        dt = t / n_steps
        sys_q = list(range(self.system.n))
        step = self.coherent.step(dt) if self.has_hamiltonian else None
        for _ in range(n_steps):
            if step is not None:
                qc.compose(step, qubits=sys_q, inplace=True)
            self._dissipate(qc, dt)

    # ----------------------------------------------------------- experiments
    def _prep(self, branch) -> QuantumCircuit:
        qc = QuantumCircuit(self.num_qubits)
        for q, bit in enumerate(branch or ()):
            if bit:
                qc.x(q)
        return qc

    def _pulse(self, qc, angle, phase, species):
        for q in self.system.indices(species):
            qc.r(angle, phase, q)

    def fid(self, t: float, n_steps: int, branch=None, species: str = "1H") -> QuantumCircuit:
        qc = self._prep(branch)
        self._pulse(qc, HALF_PI, HALF_PI, species)
        self.evolve(qc, t, n_steps)
        return qc

    def inversion_recovery(self, tau: float, n_steps: int, branch=None, species: str = "1H") -> QuantumCircuit:
        qc = self._prep(branch)
        self._pulse(qc, np.pi, 0.0, species)
        self.evolve(qc, tau, n_steps)
        return qc

    def spin_echo(self, te: float, n_steps: int, branch=None, species: str = "1H") -> QuantumCircuit:
        """``90_x - TE/2 - 180_y - TE/2``; echo amplitude is ``-My`` (as in the classical engine)."""
        qc = self._prep(branch)
        self._pulse(qc, HALF_PI, 0.0, species)
        self.evolve(qc, te / 2, n_steps)
        self._pulse(qc, np.pi, HALF_PI, species)
        self.evolve(qc, te / 2, n_steps)
        return qc

    def branches(self):
        return initial_branches(self.system)


def magnetization_paulis(system: SpinSystem, species: str = "1H") -> dict[str, list[tuple[str, int, float]]]:
    """``M_a / M0`` as single-qubit Pauli terms ``(axis, qubit, coeff)`` for the executor."""
    idx = system.indices(species)
    c = 1.0 / (len(idx) * float(np.mean(system.polarization[idx])))
    return {f"m{a}": [(a, q, c) for q in idx] for a in "xyz"}
