"""Noisy execution pipeline with a configurable mitigation stack (qiskit-aer density matrix).

Pipeline per logical circuit::

    route (heavy-hex, native basis, best Sabre seed)  -- once per circuit structure
      -> compact (drop idle physical qubits; keep virtual->compact map)
      -> [Pauli twirl instance]                       -- per random instance
      -> [fold 2q gates to scale lambda]               -- per ZNE scale factor
      -> schedule: gate errors, idle relaxation, quasi-static detuning, ZZ crosstalk, [XY4 DD]
      -> Aer density-matrix simulation, exact <P> via save_expectation_value
      -> analytic readout attenuation (1-2q) per single-qubit Pauli, [readout correction]
      -> average over instances -> [ZNE extrapolation]

Expectation values are exact (no shot noise) unless ``shots`` is given, in
which case binomial shot noise is added per Pauli term.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer import AerSimulator

from ..quantum_circuits.hardware import BASIS_GATES, heavy_hex, route
from .mitigation import extrapolate, fold_2q_gates, twirl
from .noise import DeviceNoise
from .scheduling import schedule

#: Observable = list of (axis, virtual_qubit, coefficient) single-qubit Pauli terms.
Observable = list[tuple[str, int, float]]


@dataclass(frozen=True)
class MitigationConfig:
    readout: bool = False
    twirl: bool = False
    dd: bool = False
    zne: bool = False
    scale_factors: tuple[float, ...] = (1.0, 3.0, 5.0)
    extrapolation: str = "richardson"
    label: str = ""

    @property
    def name(self) -> str:
        if self.label:
            return self.label
        parts = [p for p, on in (("RO", self.readout), ("TW", self.twirl), ("DD", self.dd),
                                 (f"ZNE-{self.extrapolation}", self.zne)) if on]
        return "+".join(parts) or "raw"


RAW = MitigationConfig(label="raw")
STACKS = {
    "raw": RAW,
    "RO": MitigationConfig(readout=True, label="RO"),
    "RO+TW": MitigationConfig(readout=True, twirl=True, label="RO+TW"),
    "RO+TW+DD": MitigationConfig(readout=True, twirl=True, dd=True, label="RO+TW+DD"),
    "RO+TW+DD+ZNE": MitigationConfig(readout=True, twirl=True, dd=True, zne=True, label="RO+TW+DD+ZNE"),
}


@dataclass
class PreparedCircuit:
    circuit: QuantumCircuit  # compact, native, routed
    v2c: list[int]  # virtual qubit -> compact index
    n_2q: int
    edges: list[tuple[int, int]] = field(default_factory=list)  # coupled compact pairs (ZZ crosstalk)
    meta: dict = field(default_factory=dict)


def compact(tqc: QuantumCircuit, n_virtual: int, coupling_map=None):
    """Restrict a routed circuit to its active physical qubits.

    Returns ``(circuit, virtual->compact map, coupled compact pairs)``.
    """
    if tqc.layout is not None:
        final = tqc.layout.final_index_layout()
    else:
        final = list(range(n_virtual))
    active = sorted({tqc.find_bit(q).index for inst in tqc.data for q in inst.qubits} | set(final[:n_virtual]))
    pos = {p: k for k, p in enumerate(active)}
    out = QuantumCircuit(len(active))
    for inst in tqc.data:
        if inst.operation.name == "barrier":
            continue
        out.append(inst.operation, [pos[tqc.find_bit(q).index] for q in inst.qubits])
    edges = []
    if coupling_map is not None:
        edges = sorted({tuple(sorted((pos[a], pos[b]))) for a, b in coupling_map.get_edges()
                        if a in pos and b in pos})
    return out, [pos[final[v]] for v in range(n_virtual)], edges


class NoisyExecutor:
    """Runs logical circuits under a :class:`DeviceNoise` model with a mitigation stack."""

    def __init__(
        self,
        noise: DeviceNoise,
        family: str = "eagle",
        n_instances: int = 8,
        route_seeds=(0, 1, 2),
        seed: int = 1234,
        shots: int | None = None,
    ):
        self.noise = noise
        self.family = family
        self.n_instances = n_instances
        self.route_seeds = route_seeds
        self.seed = seed
        self.shots = shots
        self.cmap = heavy_hex(3)
        # gate noise is inserted by the scheduler (faster than an Aer NoiseModel, same channels)
        self.sim = AerSimulator(method="density_matrix")
        self.n_circuits_run = 0

    # ----------------------------------------------------------------- prep
    def prepare(self, logical: QuantumCircuit, routed: bool = True) -> PreparedCircuit:
        if routed:
            tqc, m = route(logical, self.family, coupling_map=self.cmap, seeds=self.route_seeds)
            n2 = m.n_2q
        else:  # all-to-all connectivity: basis translation only (validation / idealised device)
            tqc = transpile(logical, basis_gates=BASIS_GATES[self.family] + ["reset", "delay"], optimization_level=1)
            n2 = sum(1 for i in tqc.data if i.operation.num_qubits == 2)
        circ, v2c, edges = compact(tqc, logical.num_qubits, self.cmap if routed else None)
        return PreparedCircuit(circ, v2c, n2, edges)

    # ------------------------------------------------------------------ run
    def _variants(self, prep: PreparedCircuit, config: MitigationConfig, inst: int):
        rng = np.random.default_rng([self.seed, inst])
        base = twirl(prep.circuit, seed=int(rng.integers(2**31))) if config.twirl else prep.circuit
        scales = config.scale_factors if config.zne else (1.0,)
        det = (rng.normal(0.0, self.noise.detuning_sigma_hz, base.num_qubits)
               if self.noise.detuning_sigma_hz else np.zeros(base.num_qubits))
        for s in scales:
            folded = fold_2q_gates(base, s, rng) if s != 1.0 else base
            sched, _ = schedule(folded, self.noise, dd="xy4" if config.dd else None, detuning_hz=det,
                                edges=prep.edges)
            yield s, sched

    def expectation_values(
        self,
        prepared: list[PreparedCircuit],
        observables: dict[str, Observable],
        config: MitigationConfig = RAW,
    ) -> dict[str, np.ndarray]:
        """Mitigated expectation values ``{name: array over prepared circuits}``."""
        stochastic = config.twirl or self.noise.detuning_sigma_hz > 0
        n_inst = self.n_instances if stochastic else 1
        scales = config.scale_factors if config.zne else (1.0,)
        circuits, index = [], []
        for c, prep in enumerate(prepared):
            ops = {}
            for name, terms in observables.items():
                ops[name] = SparsePauliOp.from_sparse_list(
                    [(ax.upper(), [prep.v2c[v]], coef) for ax, v, coef in terms], num_qubits=prep.circuit.num_qubits
                )
            for inst in range(n_inst):
                for s, sched in self._variants(prep, config, inst):
                    for name, op in ops.items():
                        sched.save_expectation_value(op, list(range(sched.num_qubits)), label=name)
                    circuits.append(sched)
                    index.append((c, inst, s))
        result = self.sim.run(circuits).result()
        self.n_circuits_run += len(circuits)

        f = self.noise.readout_factor
        raw = {name: np.zeros((len(prepared), n_inst, len(scales))) for name in observables}
        rng = np.random.default_rng(self.seed + 7)
        for k, (c, inst, s) in enumerate(index):
            data = result.data(k)
            for name in observables:
                v = float(np.real(data[name])) * f  # symmetric readout error attenuates each 1q Pauli
                if self.shots:
                    norm = sum(abs(coef) for _, _, coef in observables[name])
                    p = np.clip((v / norm + 1) / 2, 0, 1) if norm else 0.5
                    v = norm * (2 * rng.binomial(self.shots, p) / self.shots - 1)
                if config.readout:
                    v /= f
                raw[name][c, inst, scales.index(s)] = v
        out = {}
        for name, arr in raw.items():
            mean = arr.mean(axis=1)  # over instances -> (n_circuits, n_scales)
            if config.zne:
                bound = sum(abs(coef) for _, _, coef in observables[name])
                out[name] = np.array([extrapolate(scales, row, config.extrapolation, bound=bound) for row in mean])
            else:
                out[name] = mean[:, 0]
        return out
