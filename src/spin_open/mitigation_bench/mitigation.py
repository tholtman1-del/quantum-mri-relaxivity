"""Error-mitigation primitives: Pauli twirling, unitary gate folding, ZNE extrapolation, readout correction.

ZNE extrapolation uses Mitiq's factories (``RichardsonFactory``,
``ExpFactory``, ``LinearFactory``). Folding is done here, directly on the
native routed circuit, so that only two-qubit gates are folded and the folded
gates also lengthen the idle windows (scaling idle noise consistently).
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import CircuitInstruction, pauli_twirl_2q_gates
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import Optimize1qGatesDecomposition

from .noise import TWO_Q_GATES

_MERGE_1Q = PassManager([Optimize1qGatesDecomposition(basis=["rz", "sx", "x"])])


def twirl(circuit: QuantumCircuit, seed: int) -> QuantumCircuit:
    """One random Pauli-twirl instance of every 2q gate, re-merged into the native 1q basis.

    Averaging over instances turns coherent 2q errors (e.g. ZZ over-rotation)
    into a stochastic Pauli channel; the ideal circuit is unchanged.
    """
    tw = pauli_twirl_2q_gates(circuit, seed=seed)
    return _MERGE_1Q.run(tw)


def fold_2q_gates(circuit: QuantumCircuit, scale: float, rng: np.random.Generator | None = None) -> QuantumCircuit:
    """Local unitary folding of 2q gates: ``G -> G (G^dag G)^k`` to reach noise scale ``scale`` >= 1.

    Odd integer scales fold every gate ``(scale-1)/2`` times. Non-integer scales
    fold a random subset once more. Native ECR/CZ/CX are self-inverse.
    """
    if scale < 1:
        raise ValueError("scale must be >= 1")
    rng = rng or np.random.default_rng(0)
    idx = [k for k, inst in enumerate(circuit.data) if inst.operation.name in TWO_Q_GATES]
    base = int((scale - 1) // 2)
    frac = (scale - 1 - 2 * base) / 2
    extra = set(rng.choice(idx, size=int(round(frac * len(idx))), replace=False).tolist()) if idx and frac else set()
    out = circuit.copy_empty_like()
    idx_set = set(idx)
    for k, inst in enumerate(circuit.data):
        out._append(inst)
        if k in idx_set:
            reps = base + (1 if k in extra else 0)
            inv = CircuitInstruction(inst.operation.inverse(), inst.qubits, inst.clbits) if reps else None
            for _ in range(reps):
                out._append(inv)
                out._append(inst)
    return out


def _exp_consistent(scales, values) -> bool:
    """Data an exponential decay to 0 can describe: one sign, magnitude non-increasing with noise scale."""
    v = np.asarray(values)[np.argsort(scales)]
    if not np.all(np.isfinite(v)) or np.any(v == 0) or not (np.all(v > 0) or np.all(v < 0)):
        return False
    return bool(np.all(np.diff(np.abs(v)) <= 0))


def extrapolate(scales, values, method: str = "richardson", bound: float | None = None) -> float:
    """Zero-noise extrapolation of ``values`` measured at noise ``scales`` (Mitiq factories).

    Guarded: ``exp`` is only used on data consistent with exponential decay to 0
    (same sign, magnitude decreasing with scale). Any non-finite result, or one
    with ``|value| > bound``, falls back to the linear fit. The result is finally
    clipped to ``[-bound, bound]`` (``bound`` = the observable's operator-norm
    bound, e.g. 1 for normalised magnetisation).
    """
    from mitiq.zne.inference import ExpFactory, LinearFactory, RichardsonFactory

    scales, values = list(map(float, scales)), list(map(float, values))

    def ok(r):
        return np.isfinite(r) and (bound is None or abs(r) <= bound)

    def linear():
        return float(LinearFactory.extrapolate(scales, values))

    if method == "richardson":
        r = float(RichardsonFactory.extrapolate(scales, values))
    elif method == "linear":
        r = linear()
    elif method == "exp":
        # asymptote 0: magnetisation of a fully depolarised register
        r = np.nan
        if _exp_consistent(scales, values):
            try:
                r = float(ExpFactory.extrapolate(scales, values, asymptote=0.0))
            except Exception:  # noqa: BLE001
                r = np.nan
    else:
        raise ValueError(f"unknown extrapolation {method!r}")
    if not ok(r):
        r = linear()
    if bound is not None:
        r = float(np.clip(r, -bound, bound))
    return r
