"""Native-gate transpilation and SWAP routing onto IBM heavy-hex topologies."""

from __future__ import annotations

from dataclasses import dataclass

from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap

#: Native basis sets: Eagle (ECR) and Heron (CZ) processors.
BASIS_GATES = {
    "eagle": ["ecr", "rz", "sx", "x"],
    "heron": ["cz", "rz", "sx", "x"],
}


def heavy_hex(distance: int = 3) -> CouplingMap:
    """Heavy-hex lattice (distance 3 -> 19 qubits, max degree 3), as on IBM Eagle/Heron."""
    return CouplingMap.from_heavy_hex(distance)


@dataclass
class RoutedMetrics:
    n_2q: int
    depth: int
    depth_2q: int
    n_1q: int
    seed: int

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def two_qubit_depth(qc: QuantumCircuit) -> int:
    return qc.depth(lambda inst: inst.operation.num_qubits == 2)


def route(
    circuit: QuantumCircuit,
    family: str = "eagle",
    coupling_map: CouplingMap | None = None,
    seeds=(0, 1, 2),
    optimization_level: int = 3,
) -> tuple[QuantumCircuit, RoutedMetrics]:
    """Transpile to the native basis on a heavy-hex map; keep the best of several Sabre seeds.

    "Best" = fewest two-qubit gates, then lowest two-qubit depth.
    """
    cmap = coupling_map or heavy_hex(3)
    basis = BASIS_GATES[family]
    best = None
    for seed in seeds:
        tqc = transpile(
            circuit,
            coupling_map=cmap,
            basis_gates=basis,
            optimization_level=optimization_level,
            seed_transpiler=seed,
        )
        ops = tqc.count_ops()
        n2 = sum(v for k, v in ops.items() if k in ("ecr", "cz", "cx", "swap"))
        n1 = sum(v for k, v in ops.items() if k in ("rz", "sx", "x"))
        m = RoutedMetrics(n2, tqc.depth(), two_qubit_depth(tqc), n1, seed)
        if best is None or (m.n_2q, m.depth_2q) < (best[1].n_2q, best[1].depth_2q):
            best = (tqc, m)
    return best
