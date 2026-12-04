"""Ideal NMR/MRI pulse sequences: FID, T1 inversion recovery, T2 Hahn/CPMG-phase spin echo.

Pulses are instantaneous hard pulses applied to every spin of the observed
species (default ``"1H"``). The equilibrium state is the product of
single-spin equilibria: observed nuclei are fully polarised (``|0>``, spin-up),
which is also the natural initial state of a qubit register, while a
paramagnetic centre with ``polarization=0`` starts maximally mixed.

Magnetisation is normalised to its equilibrium value:
``M_a / M0 = (2 / (n_obs p)) sum_i <I_a^(i)>`` with ``p`` the mean equilibrium
polarisation of the observed spins, so equilibrium is ``Mz = 1``.

Polarisation regimes
--------------------
``p = 1`` (default) is the fully polarised / hyperpolarised regime, native to a
qubit register (``|0...0>``). Clinical MRI is in the thermal regime ``p ~ 1e-5``,
where signals are linear in ``p``. The two agree for anything linear in the
initial magnetisation, but effects that are nonlinear in polarisation (e.g.
cross terms between recovering ``Iz`` and transverse coherence of coupled
spins during a long acquisition) are O(1) at ``p = 1`` and O(p) at thermal
polarisation. Use ``system.with_updates(polarization=1e-3)`` for the thermal limit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .hamiltonian import SpinSystem
from .lindblad import LindbladSolver
from .operators import apply_pulse, total_operator

HALF_PI = np.pi / 2


@dataclass
class MagnetizationCurve:
    kind: str
    t: np.ndarray
    mx: np.ndarray
    my: np.ndarray
    mz: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def transverse(self) -> np.ndarray:
        """Complex signal ``M+ = Mx + i My`` (offset ``+w`` precesses as ``exp(+i w t)``)."""
        return self.mx + 1j * self.my

    def to_array(self) -> np.ndarray:
        return np.column_stack([self.t, self.mx, self.my, self.mz])

    def save_csv(self, path) -> None:
        np.savetxt(path, self.to_array(), delimiter=",", header="t_s,mx,my,mz", comments="")


def make_solver(system: SpinSystem, backend: str = "numpy", **kwargs):
    """``backend="numpy"`` -> :class:`LindbladSolver`; ``"qutip"`` -> :class:`QutipSolver`."""
    if backend == "numpy":
        return LindbladSolver(system, **kwargs)
    if backend == "qutip":
        from .qutip_backend import QutipSolver

        return QutipSolver(system, **kwargs)
    raise ValueError(f"unknown backend {backend!r}")


def equilibrium_state(system: SpinSystem) -> np.ndarray:
    return system.equilibrium_state()


def magnetization_observables(system: SpinSystem, species: str = "1H") -> dict:
    """``M_a / M0`` for the observed species, with ``M0`` the mean equilibrium polarisation."""
    idx = system.indices(species)
    m0 = float(np.mean(system.polarization[idx]))
    if m0 <= 0:
        raise ValueError("observed spins must have non-zero equilibrium polarisation")
    norm = 2.0 / (len(idx) * m0)
    return {f"m{a}": norm * total_operator(a, idx, system.n) for a in "xyz"}


def _pulse(system, rho, angle, phase, species):
    return apply_pulse(rho, angle, phase, system.indices(species), system.n)


def _curve(kind, t, res, meta=None) -> MagnetizationCurve:
    e = res.expect
    return MagnetizationCurve(kind, np.asarray(t, float), e["mx"], e["my"], e["mz"], meta or {})


def simulate_fid(system: SpinSystem, times, *, species: str = "1H", solver=None) -> MagnetizationCurve:
    """Free induction decay after a ``90_y`` pulse (+z -> +x)."""
    solver = solver or make_solver(system)
    rho = _pulse(system, equilibrium_state(system), HALF_PI, HALF_PI, species)
    res = solver.evolve(rho, times, magnetization_observables(system, species))
    return _curve("fid", times, res, {"system": system.name})


def simulate_inversion_recovery(system: SpinSystem, taus, *, species: str = "1H", solver=None) -> MagnetizationCurve:
    """``180_x - tau - read``: longitudinal recovery ``Mz(tau)`` after inversion.

    The read pulse + acquisition is replaced by direct measurement of ``<Mz>``,
    which is what a qubit register measures natively (Z basis).
    """
    solver = solver or make_solver(system)
    rho = _pulse(system, equilibrium_state(system), np.pi, 0.0, species)
    res = solver.evolve(rho, taus, magnetization_observables(system, species))
    return _curve("inversion_recovery", taus, res, {"system": system.name})


def simulate_spin_echo(system: SpinSystem, echo_times, *, species: str = "1H", solver=None) -> MagnetizationCurve:
    """Hahn echo with CPMG phases: ``90_x - TE/2 - 180_y - TE/2 - acquire``.

    Returns the magnetisation at the echo top for each echo time ``TE``. The
    echo forms along the initial direction (-y), so ``-my`` is the signed echo
    amplitude (``meta["amplitude"]``); static offsets are refocused, homonuclear
    couplings are not (J-modulation).
    """
    solver = solver or make_solver(system)
    te = np.asarray(echo_times, dtype=float)
    if np.any(np.diff(te) < 0) or np.any(te < 0):
        raise ValueError("echo_times must be non-negative and sorted")
    obs = magnetization_observables(system, species)
    rho = _pulse(system, equilibrium_state(system), HALF_PI, 0.0, species)
    out = {k: np.empty(te.size) for k in ("mx", "my", "mz")}
    t_prev = 0.0
    for k, T in enumerate(te):
        tau = T / 2
        if tau > t_prev:  # first leg incrementally: rho(tau_k) from rho(tau_{k-1})
            rho = solver.evolve(rho, [tau - t_prev]).final_state
            t_prev = tau
        echo = _pulse(system, rho, np.pi, HALF_PI, species)
        res = solver.evolve(echo, [tau], obs)
        for a in out:
            out[a][k] = res.expect[a][0]
    curve = MagnetizationCurve("spin_echo", te, out["mx"], out["my"], out["mz"], {"system": system.name})
    curve.meta["amplitude"] = -curve.my
    return curve
