"""Device noise models for qiskit-aer (Phase 3).

The model deliberately contains *both* stochastic and coherent errors, because
the mitigation techniques under test target different parts:

=============================  ==========================================  ==========================
error source                   implementation                              targeted by
=============================  ==========================================  ==========================
2q depolarising  ``p2``        ``depolarizing_error`` after every 2q gate   ZNE
1q depolarising  ``p1``        ``depolarizing_error`` after 1q gates        ZNE
gate-time relaxation           ``thermal_relaxation_error(T1q, T2q, t_g)``  ZNE
coherent 2q over-rotation      ``exp(-i theta/2 ZZ)`` after every 2q gate   Pauli twirling (+ ZNE)
idle relaxation                thermal relaxation on scheduled idle time    (native-T1 paradigm)
quasi-static detuning          ``rz(2 pi delta_q tau)`` on idle windows,    XY4 dynamical decoupling
                               ``delta_q ~ N(0, sigma)`` per realisation
always-on ZZ crosstalk         ``rzz(pi zeta tau)`` on coupled pairs while  XY4 dynamical decoupling
                               at least one of them idles
readout                        symmetric flip probability ``q``             readout correction
=============================  ==========================================  ==========================

Gate errors are inserted by the scheduler right after each gate (equivalent to
an Aer ``NoiseModel`` built by :func:`build_noise_model`, but much faster).
Readout error is applied analytically: a single-qubit Pauli expectation is
attenuated by ``(1 - 2q)``, exactly what symmetric bit-flip readout does.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from qiskit_aer.noise import (
    NoiseModel,
    coherent_unitary_error,
    depolarizing_error,
    thermal_relaxation_error,
)
from scipy.linalg import expm

TWO_Q_GATES = ("ecr", "cz", "cx")
ONE_Q_GATES = ("sx", "x", "y")


@dataclass(frozen=True)
class DeviceNoise:
    """Parameters of a synthetic superconducting-QPU noise model (SI units)."""

    p2: float = 5e-3  # 2q depolarising probability
    p1: float = 3e-4  # 1q depolarising probability
    T1q: float = 200e-6  # qubit T1 (s)
    T2q: float = 150e-6  # qubit T2 (s)
    t2q: float = 500e-9  # 2q gate duration (s)
    t1q: float = 40e-9  # 1q (sx/x/y) duration (s)
    zz_overrotation: float = 0.01  # coherent ZZ angle (rad) after each 2q gate
    detuning_sigma_hz: float = 3e3  # quasi-static detuning spread (Hz); T2* ~ 1/(sqrt(2) pi sigma)
    zz_crosstalk_hz: float = 0.0  # always-on static ZZ between coupled qubits (Hz)
    readout: float = 1e-2  # symmetric readout flip probability
    name: str = "custom"

    def scaled(self, p2: float) -> DeviceNoise:
        """Same device with the 2q error rate set to ``p2`` and the other gate errors scaled alike."""
        f = p2 / self.p2 if self.p2 else 1.0
        return replace(self, p2=p2, p1=self.p1 * f, zz_overrotation=self.zz_overrotation * np.sqrt(f),
                       name=f"{self.name}@p2={p2:.0e}")

    def noiseless(self) -> DeviceNoise:
        return replace(self, p2=0.0, p1=0.0, T1q=np.inf, T2q=np.inf, zz_overrotation=0.0,
                       detuning_sigma_hz=0.0, zz_crosstalk_hz=0.0, readout=0.0, name="noiseless")

    @property
    def readout_factor(self) -> float:
        return 1.0 - 2.0 * self.readout


#: Representative of IBM Eagle-class devices (ECR basis, fixed couplers -> sizeable static ZZ); synthetic.
EAGLE_LIKE = DeviceNoise(p2=7e-3, p1=3e-4, T1q=250e-6, T2q=150e-6, t2q=600e-9, t1q=50e-9,
                         zz_overrotation=0.01, detuning_sigma_hz=3e3, zz_crosstalk_hz=30e3, readout=1.5e-2,
                         name="eagle-like")
#: Representative of IBM Heron-class devices (CZ basis, tunable couplers -> small static ZZ); synthetic.
HERON_LIKE = DeviceNoise(p2=3e-3, p1=2.5e-4, T1q=250e-6, T2q=200e-6, t2q=70e-9, t1q=32e-9,
                         zz_overrotation=0.005, detuning_sigma_hz=2e3, zz_crosstalk_hz=2e3, readout=1e-2,
                         name="heron-like")


def _thermal(T1q, T2q, t):
    if not np.isfinite(T1q) or t <= 0:
        return None
    return thermal_relaxation_error(T1q, min(T2q, 2 * T1q), t)


@lru_cache(maxsize=4096)
def thermal_instruction(T1q: float, T2q: float, t_ps: int):
    """Cached thermal-relaxation channel instruction for an idle time of ``t_ps`` picoseconds."""
    err = _thermal(T1q, T2q, t_ps * 1e-12)
    return None if err is None else _kraus_instruction(err)


def _kraus_instruction(err):
    """Native ``kraus`` instruction (Aer simulates it directly, no noise-model assembly)."""
    from qiskit.quantum_info import Kraus

    return Kraus(err.to_quantumchannel()).to_instruction()


@lru_cache(maxsize=64)
def gate_error_instructions(noise: DeviceNoise):
    """``(err_1q, err_2q)`` channel instructions (or None), cached per device."""
    e1, e2 = gate_errors(noise)
    return (None if e1 is None else _kraus_instruction(e1), None if e2 is None else _kraus_instruction(e2))


def gate_errors(noise: DeviceNoise):
    """``(QuantumError 1q, QuantumError 2q)``: depolarising + gate-time relaxation (+ coherent ZZ for 2q)."""
    # 1q gates
    err1 = None
    if noise.p1 > 0:
        err1 = depolarizing_error(noise.p1, 1)
    th1 = _thermal(noise.T1q, noise.T2q, noise.t1q)
    if th1 is not None:
        err1 = th1 if err1 is None else err1.compose(th1)
    # 2q gates
    err2 = None
    if noise.zz_overrotation:
        zz = np.diag([1, -1, -1, 1]).astype(complex)
        err2 = coherent_unitary_error(expm(-0.5j * noise.zz_overrotation * zz))
    if noise.p2 > 0:
        dep = depolarizing_error(noise.p2, 2)
        err2 = dep if err2 is None else err2.compose(dep)
    th2 = _thermal(noise.T1q, noise.T2q, noise.t2q)
    if th2 is not None:
        th2 = th2.tensor(th2)
        err2 = th2 if err2 is None else err2.compose(th2)
    return err1, err2


def build_noise_model(noise: DeviceNoise) -> NoiseModel:
    """Aer ``NoiseModel`` with the gate errors of :func:`gate_errors` (reference / external use).

    The executor does not use it: the scheduler inserts the same channels explicitly.
    Idle noise (relaxation, detuning, ZZ crosstalk) only exists in scheduled circuits.
    """
    nm = NoiseModel(basis_gates=["ecr", "cz", "cx", "rz", "sx", "x", "y", "reset"])
    err1, err2 = gate_errors(noise)
    if err1 is not None:
        nm.add_all_qubit_quantum_error(err1, list(ONE_Q_GATES))
    if err2 is not None:
        nm.add_all_qubit_quantum_error(err2, list(TWO_Q_GATES))
    return nm
