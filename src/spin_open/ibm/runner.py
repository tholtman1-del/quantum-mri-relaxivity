"""IBM Quantum execution (goal G5): the Phase 3 mitigation stack on real or fake heavy-hex devices.

All mitigation is done client-side, so the same pipeline runs offline on the
fake backends of ``qiskit_ibm_runtime.fake_provider`` and on hardware::

    transpile to the device ISA (one fixed layout for a whole experiment)
      -> [Pauli twirl instance]              per instance (shots split over instances; untwirled
                                             circuits are repeated, since a job needs uniform shots)
      -> [fold CZ/ECR gates to scale lambda] per ZNE scale factor
      -> [XY4 DD padding]                    ALAP, the device's own gate durations
      -> basis change + measurement of the observed qubits (one circuit per Pauli axis)
    SamplerV2 (job mode: the Open Plan has no sessions)
      -> per-bit means -> [per-qubit readout correction from |0..0>, |1..1> calibration]
      -> average over twirl instances -> [guarded ZNE extrapolation]

A :class:`Plan` is fully described by JSON-serialisable metadata plus the
per-circuit bit means. A hardware job can therefore be decoded later (``fetch``)
without rebuilding any circuit.

Credentials are never handled here: real backends come from
``QiskitRuntimeService()``, i.e. the account saved in ``~/.qiskit``.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, transpile
from qiskit.circuit import CircuitInstruction
from qiskit.circuit.library import RZGate, XGate, YGate
from qiskit.transpiler import InstructionProperties, PassManager
from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDynamicalDecoupling

from ..mitigation_bench.executor import MitigationConfig
from ..mitigation_bench.mitigation import extrapolate, fold_2q_gates, twirl
from ..mitigation_bench.noise import TWO_Q_GATES

FAKE_BACKENDS = {
    "fake_marrakesh": "FakeMarrakesh",
    "fake_fez": "FakeFez",
    "fake_kingston": "FakeKingston",
    "fake_torino": "FakeTorino",
}

#: Default stacks for hardware runs. Raw and RO share circuits, and so do RO+TW+DD and its ZNE.
HW_STACKS = {
    "raw": MitigationConfig(label="raw"),
    "RO": MitigationConfig(readout=True, label="RO"),
    "RO+TW+DD": MitigationConfig(readout=True, twirl=True, dd=True, label="RO+TW+DD"),
    "RO+TW+DD+ZNE": MitigationConfig(readout=True, twirl=True, dd=True, zne=True, extrapolation="exp",
                                     label="RO+TW+DD+ZNE"),
}


def get_backend(name: str | None = None):
    """``fake_*`` -> offline fake backend; otherwise a real device of the saved account (least busy if None)."""
    if name and name.startswith("fake_"):
        from qiskit_ibm_runtime import fake_provider

        if name not in FAKE_BACKENDS:
            raise ValueError(f"unknown fake backend {name!r}; choose from {sorted(FAKE_BACKENDS)}")
        return getattr(fake_provider, FAKE_BACKENDS[name])()
    from qiskit_ibm_runtime import QiskitRuntimeService

    svc = QiskitRuntimeService()
    return svc.backend(name) if name else svc.least_busy(operational=True, simulator=False)


def is_fake(backend) -> bool:
    return backend.name.startswith("fake_")


def _basis_change(axis: str) -> QuantumCircuit:
    """1q circuit (native rz/sx) rotating the ``axis`` eigenbasis onto Z."""
    qc = QuantumCircuit(1)
    if axis == "x":
        qc.h(0)
    elif axis == "y":
        qc.sdg(0)
        qc.h(0)
    elif axis != "z":
        raise ValueError(axis)
    return transpile(qc, basis_gates=["rz", "sx", "x"], optimization_level=1)


_BASIS = {a: _basis_change(a) for a in "xyz"}


def replace_y(circuit: QuantumCircuit) -> QuantumCircuit:
    """``Y -> RZ(pi) X`` (equal up to global phase; RZ is virtual, so pulse timing is unchanged).

    Also drops the delays that scheduling puts on otherwise unused device qubits.
    """
    out = circuit.copy_empty_like()
    rz = RZGate(np.pi)
    x = XGate()
    used = {q for inst in circuit.data if inst.operation.name != "delay" for q in inst.qubits}
    for inst in circuit.data:
        if inst.operation.name == "delay" and inst.qubits[0] not in used:
            continue
        if inst.operation.name == "y":
            out._append(CircuitInstruction(rz, inst.qubits, ()))
            out._append(CircuitInstruction(x, inst.qubits, ()))
        else:
            out._append(inst)
    return out


def xy4_pass(target) -> PassManager:
    """ALAP scheduling + XY4 padding with the device's durations.

    Heron has no native Y, so Y is added to a copy of the target with X's
    durations and replaced afterwards by :func:`replace_y`.
    """
    tgt = target
    if "y" not in target.operation_names:
        tgt = copy.deepcopy(target)
        tgt.add_instruction(
            YGate(), {q: InstructionProperties(duration=p.duration, error=p.error) for q, p in target["x"].items()}
        )
    return PassManager([
        ALAPScheduleAnalysis(target=tgt),
        PadDynamicalDecoupling(target=tgt, dd_sequence=[XGate(), YGate(), XGate(), YGate()]),
    ])


@dataclass
class DevicePrepared:
    circuit: QuantumCircuit  # ISA circuit on the full device, unmeasured
    layout: list[int]  # virtual qubit -> physical qubit at the end of the circuit
    n_2q: int
    duration_s: float


@dataclass
class Plan:
    """Circuits to submit, plus everything needed to decode their results."""

    circuits: list[QuantumCircuit]
    shots: list[int]
    meta: dict = field(default_factory=dict)

    @property
    def n_circuits(self) -> int:
        return len(self.circuits)

    def summary(self) -> dict:
        m = self.meta
        return {
            "backend": m["backend"],
            "circuits": self.n_circuits,
            "total_shots": int(sum(self.shots)),
            "max_2q_gates": int(max(m["n_2q"])),
            "max_duration_us": round(1e6 * max(m["duration_s"]), 1),
            "layout": m["layouts"][0],
            "estimated_qpu_seconds": round(m["estimated_qpu_s"], 1),
        }


class DeviceExecutor:
    """Builds, runs and decodes mitigated expectation-value experiments on an IBM backend."""

    def __init__(self, backend, shots: int = 4000, n_twirls: int = 4, seed: int = 1234,
                 optimization_level: int = 3):
        self.backend = backend
        self.shots = shots
        self.n_twirls = n_twirls
        self.seed = seed
        self.optimization_level = optimization_level
        self._dd = None
        self._aer = None

    @property
    def shots_per_circuit(self) -> int:
        return max(1, self.shots // self.n_twirls)

    # ----------------------------------------------------------------- prep
    def prepare(self, logicals: list[QuantumCircuit], initial_layout=None) -> list[DevicePrepared]:
        """Transpile all circuits with one shared initial layout (chosen on the deepest circuit)."""
        n = logicals[0].num_qubits
        kw = dict(optimization_level=self.optimization_level, seed_transpiler=self.seed)
        if initial_layout is None:
            deepest = max(logicals, key=lambda c: c.size())
            t = transpile(deepest, self.backend, **kw)
            initial_layout = t.layout.initial_index_layout(filter_ancillas=True)[:n]
        out = []
        for c in logicals:
            t = transpile(c, self.backend, initial_layout=list(initial_layout), **kw)
            n2 = sum(1 for i in t.data if i.operation.name in TWO_Q_GATES)
            try:
                dur = float(t.estimate_duration(self.backend.target, unit="s"))
            except Exception:  # noqa: BLE001  (targets without durations)
                dur = 0.0
            out.append(DevicePrepared(t, list(t.layout.final_index_layout(filter_ancillas=True)[:n]), n2, dur))
        return out

    def _dd_pm(self):
        if self._dd is None:
            self._dd = xy4_pass(self.backend.target)
        return self._dd

    def _measured(self, circ: QuantumCircuit, layout: list[int], axis: str) -> QuantumCircuit:
        out = circ.copy()
        creg = ClassicalRegister(len(layout), "c")
        out.add_register(creg)
        for p in layout:
            out.compose(_BASIS[axis], [p], inplace=True)
        for v, p in enumerate(layout):
            out.measure(p, creg[v])
        return out

    def _calibration(self, qubits: list[int], state: int) -> QuantumCircuit:
        qc = QuantumCircuit(self.backend.num_qubits)
        creg = ClassicalRegister(len(qubits), "c")
        qc.add_register(creg)
        if state:
            for p in qubits:
                qc.x(p)
        for k, p in enumerate(qubits):
            qc.measure(p, creg[k])
        return qc

    # ----------------------------------------------------------------- plan
    def build(self, prepared: list[DevicePrepared], observables: dict, stacks: dict[str, MitigationConfig],
              circuit_observables: list[list[str]] | None = None) -> Plan:
        """All circuits needed by every stack, deduplicated (e.g. raw and RO share circuits).

        ``circuit_observables[c]`` restricts circuit ``c`` to some observables, so that only their Pauli
        axes are measured (e.g. Z for inversion recovery, Y for spin echoes). Default: all observables.
        """
        def axes_of(names):
            return sorted({ax for n in names for ax, _, _ in observables[n]})

        all_names = list(observables)
        axes_c = [axes_of(circuit_observables[c] if circuit_observables else all_names) for c in range(len(prepared))]
        circuits, shots, entries, keys = [], [], [], {}
        twirled_cache = {}
        for cfg in stacks.values():
            variant = ("tw" if cfg.twirl else "") + ("dd" if cfg.dd else "") or "plain"
            n_inst = self.n_twirls  # same for every stack: SamplerV2 needs one shot count per job
            scales = tuple(cfg.scale_factors) if cfg.zne else (1.0,)
            n_shots = self.shots_per_circuit
            for c, prep in enumerate(prepared):
                for inst in range(n_inst):
                    base_key = (c, cfg.twirl, inst)
                    if base_key not in twirled_cache:
                        twirled_cache[base_key] = (
                            twirl(prep.circuit, seed=int(np.random.default_rng([self.seed, c, inst]).integers(2**31)))
                            if cfg.twirl else prep.circuit
                        )
                    base = twirled_cache[base_key]
                    for s in scales:
                        folded = None
                        for axis in axes_c[c]:
                            key = (c, axis, variant, inst, float(s))
                            if key in keys:
                                continue
                            if folded is None:
                                folded = fold_2q_gates(base, s) if s != 1.0 else base
                                if cfg.dd:
                                    folded = replace_y(self._dd_pm().run(folded))
                            keys[key] = len(circuits)
                            circuits.append(self._measured(folded, prep.layout, axis))
                            shots.append(n_shots)
                            entries.append({"c": c, "axis": axis, "variant": variant, "inst": inst, "scale": float(s)})
        cal_qubits = sorted({p for prep in prepared for p in prep.layout})
        for state in (0, 1):
            for inst in range(self.n_twirls):
                circuits.append(self._calibration(cal_qubits, state))
                shots.append(self.shots_per_circuit)
                entries.append({"cal": state, "inst": inst})

        config = getattr(self.backend, "configuration", lambda: None)()
        rep = float(getattr(config, "default_rep_delay", None) or 250e-6)
        dur = [prepared[e["c"]].duration_s * e["scale"] if "c" in e else 0.0 for e in entries]
        est = 2.0 + float(sum(s * (rep + d + 2e-6) for s, d in zip(shots, dur)))
        meta = {
            "backend": self.backend.name,
            "entries": entries,
            "cal_qubits": cal_qubits,
            "layouts": [p.layout for p in prepared],
            "n_2q": [p.n_2q for p in prepared],
            "duration_s": [p.duration_s for p in prepared],
            "observables": {k: [list(t) for t in v] for k, v in observables.items()},
            "circuit_observables": circuit_observables,
            "stacks": {k: asdict(v) for k, v in stacks.items()},
            "n_twirls": self.n_twirls,
            "shots": self.shots,
            "seed": self.seed,
            "estimated_qpu_s": est,
        }
        return Plan(circuits, shots, meta)

    # ------------------------------------------------------------------ run
    def submit(self, plan: Plan):
        """Submit all circuits as one SamplerV2 job.

        Fake backends run locally with an Aer sampler built once from the
        backend's noise model (much faster than runtime local mode, same data format).
        """
        pubs = [(c, None, s) for c, s in zip(plan.circuits, plan.shots)]
        if is_fake(self.backend):
            from qiskit_aer import AerSimulator
            from qiskit_aer.primitives import SamplerV2 as AerSampler

            if getattr(self, "_aer", None) is None:
                self._aer = AerSampler.from_backend(AerSimulator.from_backend(self.backend), seed=self.seed)
            return self._aer.run(pubs)
        from qiskit_ibm_runtime import SamplerV2

        return SamplerV2(mode=self.backend).run(pubs)


def bit_counts(result) -> list[dict[str, int]]:
    """Per circuit, the measured bitstring counts (Qiskit order: bit k is character ``-1-k``)."""
    return [{k: int(v) for k, v in r.data.c.get_counts().items()} for r in result]


def counts_matrix(counts: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    """``(bits, n)``: 0/1 matrix (outcomes x bits, bit k = virtual qubit k) and the count of each outcome."""
    keys = list(counts)
    nb = len(keys[0])
    bits = np.array([[k[-1 - i] == "1" for i in range(nb)] for k in keys], float)
    return bits, np.array([counts[k] for k in keys], float)


def means_from_counts(counts: list[dict[str, int]]) -> list[list[float]]:
    out = []
    for c in counts:
        bits, n = counts_matrix(c)
        out.append((n @ bits / n.sum()).tolist())
    return out


def _try_float(fn, *args):
    try:
        return float(fn(*args))
    except Exception:  # noqa: BLE001  (missing calibration entries)
        return None


def provenance(backend, qubits, when=None) -> dict:
    """Software versions and the device calibration (T1, T2, readout, 1q/2q errors) of the used qubits.

    ``when`` (datetime) asks the service for the calibration valid at that time (real devices only).
    """
    import importlib.metadata as md

    versions = {}
    for pkg in ("quantum-mri-relaxivity", "qiskit", "qiskit-aer", "qiskit-ibm-runtime", "mitiq", "numpy", "scipy"):
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    out = {"versions": versions, "backend": backend.name}
    try:
        props = backend.properties(datetime=when) if when is not None and not is_fake(backend) else backend.properties()
    except Exception:  # noqa: BLE001
        props = None
    if props is None:
        return out
    out["calibration_time"] = str(props.last_update_date)
    out["qubits"] = {
        str(q): {"T1_s": _try_float(props.t1, q), "T2_s": _try_float(props.t2, q),
                 "readout_error": _try_float(props.readout_error, q), "sx_error": _try_float(props.gate_error, "sx", q)}
        for q in qubits
    }
    two_q = next((g for g in TWO_Q_GATES if g in backend.operation_names), None)
    edges = sorted({tuple(sorted(e)) for e in backend.coupling_map.get_edges() if set(e) <= set(qubits)})
    out["two_qubit_gate"] = two_q
    out["two_qubit_errors"] = {f"{a}-{b}": _try_float(props.gate_error, two_q, [a, b]) for a, b in edges}
    return out


def bit_means(result) -> list[list[float]]:
    """Per circuit, the fraction of shots in which each classical bit was 1 (bit k = virtual qubit k)."""
    out = []
    for r in result:
        arr = r.data.c.to_bool_array(order="little")
        out.append(arr.mean(axis=0).tolist())
    return out


def decode(meta: dict, means: list[list[float]]) -> dict:
    """Mitigated expectation values ``{stack: {observable: array over prepared circuits}}``.

    Also returns ``{stack: {observable: (n_circuits, n_scales) array}}`` under ``"_per_scale"``.
    """
    entries = meta["entries"]
    cal = {s: np.mean([means[k] for k, e in enumerate(entries) if e.get("cal") == s], axis=0) for s in (0, 1)}
    cal_q = meta["cal_qubits"]
    e0 = dict(zip(cal_q, cal[0]))  # P(read 1 | prepared 0)
    e1 = dict(zip(cal_q, 1.0 - cal[1]))  # P(read 0 | prepared 1)
    index = {(e["c"], e["axis"], e["variant"], e["inst"], e["scale"]): k for k, e in enumerate(entries) if "c" in e}
    n_c = len(meta["layouts"])
    observables = {k: [tuple(t) for t in v] for k, v in meta["observables"].items()}
    measured = meta.get("circuit_observables") or [list(observables)] * n_c
    out, per_scale = {}, {}
    for name, d in meta["stacks"].items():
        cfg = MitigationConfig(**{**d, "scale_factors": tuple(d["scale_factors"])})
        variant = ("tw" if cfg.twirl else "") + ("dd" if cfg.dd else "") or "plain"
        n_inst = meta["n_twirls"]
        scales = tuple(cfg.scale_factors) if cfg.zne else (1.0,)
        res, ps = {}, {}
        for obs, terms in observables.items():
            arr = np.full((n_c, len(scales)), np.nan)
            for c in range(n_c):
                if obs not in measured[c]:
                    continue
                layout = meta["layouts"][c]
                for j, s in enumerate(scales):
                    vals = []
                    for inst in range(n_inst):
                        v = 0.0
                        for ax, q, coef in terms:
                            z = 1.0 - 2.0 * means[index[(c, ax, variant, inst, float(s))]][q]
                            if cfg.readout:
                                p = layout[q]
                                z = (z - (e1[p] - e0[p])) / (1.0 - e0[p] - e1[p])
                            v += coef * z
                        vals.append(v)
                    arr[c, j] = np.mean(vals)
            bound = sum(abs(coef) for _, _, coef in terms)
            ps[obs] = arr
            res[obs] = (np.array([extrapolate(scales, row, cfg.extrapolation, bound=bound)
                                  if np.all(np.isfinite(row)) else np.nan for row in arr])
                        if cfg.zne else arr[:, 0])
        out[name] = res
        per_scale[name] = ps
    out["_per_scale"] = per_scale
    out["_readout"] = {"p1_given_0": e0, "p0_given_1": e1}
    return out


# ------------------------------------------------------------ IBM Estimator
def estimator_pubs(prepared: list[DevicePrepared], observables: dict, num_qubits: int) -> list:
    """EstimatorV2 pubs: each ISA circuit with its observables mapped onto the physical qubits."""
    from qiskit.quantum_info import SparsePauliOp

    names = list(observables)
    pubs = []
    for prep in prepared:
        ops = [SparsePauliOp.from_sparse_list([(ax.upper(), [prep.layout[v]], coef) for ax, v, coef in observables[n]],
                                              num_qubits=num_qubits) for n in names]
        pubs.append((prep.circuit, ops))
    return pubs


def estimator_options(shots: int, n_twirls: int, zne: bool = True, dd: bool = True,
                      noise_factors=(1, 3, 5)) -> dict:
    """IBM's own mitigation, configured to mirror our full stack.

    It applies TREX readout mitigation, gate twirling, XY4 DD and ZNE by gate folding (with exponential,
    then linear, extrapolation).
    """
    return {
        "default_shots": shots,
        "resilience": {
            "measure_mitigation": True,
            "zne_mitigation": zne,
            "zne": {"noise_factors": list(noise_factors), "extrapolator": ["exponential", "linear"]},
        },
        "twirling": {"enable_gates": True, "enable_measure": True, "num_randomizations": n_twirls},
        "dynamical_decoupling": {"enable": dd, "sequence_type": "XY4"},
    }


def estimator_cost(prepared: list[DevicePrepared], observables: dict, options: dict, backend) -> float:
    """Rough QPU seconds: shots x measurement bases x noise factors per circuit, plus readout learning."""
    config = getattr(backend, "configuration", lambda: None)()
    rep = float(getattr(config, "default_rep_delay", None) or 250e-6)
    n_bases = len({ax for terms in observables.values() for ax, _, _ in terms})
    res = options["resilience"]
    factors = res["zne"]["noise_factors"] if res["zne_mitigation"] else [1]
    shots = options["default_shots"]
    t = sum(shots * n_bases * (rep + f * p.duration_s + 2e-6) for p in prepared for f in factors)
    return 10.0 + t + 2 * 2048 * rep  # job overhead + TREX calibration


def submit_estimator(backend, pubs, options: dict):
    """Run on IBM's EstimatorV2 with ``options``.

    Fake backends: the circuits are cut down to their active qubits and run on an Aer estimator with the
    device noise model. Local mode ignores IBM's mitigation options anyway, so offline this only checks the
    plumbing.
    """
    if is_fake(backend):
        from qiskit.quantum_info import SparsePauliOp
        from qiskit_aer import AerSimulator
        from qiskit_aer.primitives import EstimatorV2 as AerEstimator

        small = []
        for circ, ops in pubs:
            active = sorted({circ.find_bit(q).index for inst in circ.data for q in inst.qubits}
                            | {i for op in ops for i in _support(op)})
            pos = {q: k for k, q in enumerate(active)}
            c2 = _restrict(circ, pos)
            ops2 = [SparsePauliOp.from_sparse_list([(lbl, [pos[i] for i in idx], co)
                                                    for lbl, idx, co in op.to_sparse_list()], len(active))
                    for op in ops]
            small.append((c2, ops2))
        est = AerEstimator.from_backend(AerSimulator.from_backend(backend),
                                        options={"default_precision": 1 / np.sqrt(options["default_shots"])})
        return est.run(small)
    from qiskit_ibm_runtime import EstimatorV2

    return EstimatorV2(mode=backend, options=options).run(pubs)


def _support(op) -> set[int]:
    return {i for _, idx, _ in op.to_sparse_list() for i in idx}


def _restrict(circ: QuantumCircuit, pos: dict[int, int]) -> QuantumCircuit:
    out = QuantumCircuit(len(pos))
    for inst in circ.data:
        if inst.operation.name in ("barrier", "delay"):
            continue
        out.append(inst.operation, [pos[circ.find_bit(q).index] for q in inst.qubits])
    return out


def estimator_values(result, names: list[str]) -> tuple[dict, dict]:
    """``({observable: values over circuits}, {observable: standard errors})`` from an EstimatorV2 result."""
    evs = {n: [float(np.real(r.data.evs[k])) for r in result] for k, n in enumerate(names)}
    stds = {n: [float(np.real(r.data.stds[k])) for r in result] for k, n in enumerate(names)}
    return evs, stds
