"""Timeline scheduling with explicit gate noise, idle noise, ZZ crosstalk and XY4 dynamical decoupling.

qiskit-aer only applies noise to gates, so everything time-dependent is made
explicit here, in two passes:

1. **ASAP timing.** Every instruction gets a start time. Each idle window of
   qubit ``q`` (gaps, the tail up to the common end time, and explicit
   ``delay`` instructions) is recorded. With ``dd="xy4"``, a long enough gap
   gets the timed sequence ``tau/8 - X - tau/4 - Y - tau/4 - X - tau/4 - Y - tau/8``.
   Its toggling-frame signs ``+ - + - +`` cancel a static Z term exactly.
   Explicit delays are never decoupled: they are the *physical* relaxation of
   the native paradigm.
2. **Time-ordered sweep.** Events are emitted in time order. Between
   consecutive event boundaries:

   * each idle qubit accrues quasi-static detuning ``2 pi delta_q tau`` and
     thermal relaxation time;
   * each coupled pair with at least one idle member (and not partners in the
     same 2q gate) accrues always-on ZZ phase ``pi zeta tau``,
     i.e. ``H = (2 pi zeta / 4) Z Z``.

   Accrued terms are flushed (``rz``, thermal channel, ``rzz``) right before
   the next non-diagonal operation on the qubit. This is exact: thermal
   relaxation is phase-covariant, so it commutes with Z and ZZ rotations, and
   diagonal gates commute with all of them. Gate errors are appended after
   every native 1q/2q gate, including the DD pulses.

Because neighbouring qubits' DD pulses are emitted at their true times, the
sweep reproduces the known failure of synchronous XY4 on two coupled idle
qubits (their ZZ is *not* refocused).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import CircuitInstruction
from qiskit.circuit.library import RZGate, RZZGate, XGate, YGate

from .noise import ONE_Q_GATES, TWO_Q_GATES, DeviceNoise, gate_error_instructions, thermal_instruction

VIRTUAL = ("rz", "z", "id", "barrier")
DIAGONAL = ("rz", "z", "id", "cz", "rzz", "delay")
T_RESET = 1.0e-6
_X, _Y = XGate(), YGate()


def _duration(name: str, inst, noise: DeviceNoise) -> float:
    if name in VIRTUAL:
        return 0.0
    if name in TWO_Q_GATES:
        return noise.t2q
    if name in ONE_Q_GATES:
        return noise.t1q
    if name == "reset":
        return T_RESET
    if name == "delay":
        unit = inst.operation.unit
        d = float(inst.operation.duration)
        return {"s": d, "ms": d * 1e-3, "us": d * 1e-6, "ns": d * 1e-9}[unit]
    if name in ("measure",) or name.startswith("save_") or name in ("kraus", "quantum_channel"):
        return 0.0
    # non-native gate (only in un-routed validation circuits): duration by arity
    return noise.t2q if inst.operation.num_qubits >= 2 else noise.t1q


def schedule(
    circuit: QuantumCircuit,
    noise: DeviceNoise,
    rng: np.random.Generator | None = None,
    dd: str | None = None,
    detuning_hz: np.ndarray | None = None,
    edges=(),
    gate_noise: bool = True,
) -> tuple[QuantumCircuit, float]:
    """Return ``(noisy scheduled circuit, total duration in s)``.

    Parameters
    ----------
    edges : coupled qubit pairs (indices of ``circuit``) for ZZ crosstalk.
    detuning_hz : per-qubit static detuning of this noise realisation; drawn
        from ``N(0, noise.detuning_sigma_hz)`` if omitted.
    gate_noise : append gate-error channels after native gates. Disable to use
        an external Aer ``NoiseModel`` instead.
    """
    n = circuit.num_qubits
    if detuning_hz is None:
        rng = rng or np.random.default_rng()
        detuning_hz = rng.normal(0.0, noise.detuning_sigma_hz, n) if noise.detuning_sigma_hz else np.zeros(n)
    det = np.asarray(detuning_hz, float)
    zeta = noise.zz_crosstalk_hz
    edges = [tuple(sorted(e)) for e in edges] if zeta else []
    nbrs = defaultdict(list)
    for i, j in edges:
        nbrs[i].append((i, j))
        nbrs[j].append((i, j))

    # ---------------- pass 1: ASAP times, idle windows, DD pulse placement
    events = []  # (start, seq, op, qubits, clbits, duration, is_delay)
    free_at = np.zeros(n)
    for seq, inst in enumerate(circuit.data):
        name = inst.operation.name
        if name == "barrier":
            continue
        qs = tuple(circuit.find_bit(q).index for q in inst.qubits)
        cs = tuple(circuit.find_bit(c).index for c in inst.clbits)
        d = _duration(name, inst, noise)
        start = max(free_at[q] for q in qs)
        events.append([start, seq, inst.operation, qs, cs, d, name == "delay"])
        for q in qs:
            free_at[q] = start + d
    end = float(free_at.max()) if n else 0.0

    busy = defaultdict(list)  # q -> [(t0, t1)] of non-delay, non-virtual ops
    for start, _, _op, qs, _, d, is_delay in events:
        if d > 0 and not is_delay:
            for q in qs:
                busy[q].append((start, start + d))
    if dd == "xy4":
        t1 = noise.t1q
        dd_events = []
        for q in range(n):
            spans = sorted(busy[q])
            gaps, last = [], 0.0
            for t0, t1_ in spans:
                gaps.append((last, t0))
                last = t1_
            gaps.append((last, end))
            delays = [(ev[0], ev[0] + ev[5]) for ev in events if ev[6] and ev[3][0] == q]
            for g0, g1 in gaps:
                tau = g1 - g0
                if tau < 8 * t1 or any(a < g1 and b > g0 for a, b in delays):
                    continue
                s = (tau - 4 * t1) / 8
                t = g0 + s
                for k, gate in enumerate((_X, _Y, _X, _Y)):
                    dd_events.append([t, -1, gate, (q,), (), t1, False])
                    busy[q].append((t, t + t1))
                    t += t1 + (2 * s if k < 3 else s)
        events += dd_events
    events.sort(key=lambda e: (e[0], e[1]))

    # ---------------- pass 2: time-ordered sweep with accrued idle terms
    out = QuantumCircuit(n, circuit.num_clbits)
    Q, C = out.qubits, out.clbits
    err1, err2 = gate_error_instructions(noise) if gate_noise else (None, None)
    idle_t = np.zeros(n)  # accrued idle time (thermal + detuning)
    zz_phase = defaultdict(float)

    def emit(op, qs, cs=()):
        out._append(CircuitInstruction(op, tuple(Q[q] for q in qs), tuple(C[c] for c in cs)))

    def flush_qubit(q):
        tau = idle_t[q]
        if tau > 0:
            if det[q]:
                emit(RZGate(2 * np.pi * det[q] * tau), (q,))
            th = thermal_instruction(noise.T1q, noise.T2q, int(round(tau * 1e12)))
            if th is not None:
                emit(th, (q,))
            idle_t[q] = 0.0
        for e in nbrs.get(q, ()):
            ph = zz_phase.pop(e, 0.0)
            if ph:
                emit(RZZGate(ph), e)

    # events are emitted in time order, and every event end is a boundary, so "busy until" stamps
    # decide the state of each slice exactly
    busy_until = np.zeros(n)
    pair_until: dict = {}

    boundaries = sorted({0.0, end} | {e[0] for e in events} | {e[0] + e[5] for e in events})
    k = 0
    for bi, ta in enumerate(boundaries):
        while k < len(events) and events[k][0] <= ta + 1e-15:
            start, _, op, qs, cs, d, is_delay = events[k]
            k += 1
            if is_delay:
                continue  # delays only contribute idle time below
            if d > 0:
                for q in qs:
                    busy_until[q] = max(busy_until[q], start + d)
                if len(qs) == 2:
                    pair_until[tuple(sorted(qs))] = start + d
            if op.name not in DIAGONAL:
                for q in qs:
                    flush_qubit(q)
            emit(op, qs, cs)
            if gate_noise and d > 0:
                if op.name in TWO_Q_GATES and err2 is not None:
                    emit(err2, qs)
                elif (op.name in ONE_Q_GATES or op.name in ("x", "y")) and err1 is not None:
                    emit(err1, qs)
        if bi + 1 == len(boundaries):
            break
        tb = boundaries[bi + 1]
        dt = tb - ta
        if dt <= 0:
            continue
        idle = busy_until <= ta + 1e-15
        for q in range(n):
            if idle[q]:
                idle_t[q] += dt
        for e in edges:
            i, j = e
            if (idle[i] or idle[j]) and pair_until.get(e, -1.0) <= ta + 1e-15:
                zz_phase[e] += np.pi * zeta * dt
    for q in range(n):
        flush_qubit(q)
    return out, end
