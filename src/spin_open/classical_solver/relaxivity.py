"""End-to-end relaxivity estimation: simulate IR + echo vs. concentration, fit T1/T2, fit slopes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .analysis import RelaxivityResult, fit_inversion_recovery, fit_t2_echo, linear_relaxivity
from .hamiltonian import SpinSystem
from .sequences import make_solver, simulate_inversion_recovery, simulate_spin_echo


@dataclass
class RelaxivitySeries:
    concentration_mM: np.ndarray
    T1: np.ndarray
    T2: np.ndarray
    r1: RelaxivityResult
    r2: RelaxivityResult

    @property
    def R1(self) -> np.ndarray:
        return 1 / self.T1

    @property
    def R2(self) -> np.ndarray:
        return 1 / self.T2

    def table(self) -> str:
        rows = ["| [C] (mM) | T1 (s) | T2 (s) | R1 (1/s) | R2 (1/s) |", "|---|---|---|---|---|"]
        for c, t1, t2 in zip(self.concentration_mM, self.T1, self.T2):
            rows.append(f"| {c:.3g} | {t1:.4f} | {t2:.4f} | {1 / t1:.4f} | {1 / t2:.4f} |")
        rows.append(
            f"\nr1 = {self.r1.slope:.4f} ± {self.r1.slope_stderr:.1e} mM⁻¹s⁻¹ (R²={self.r1.r_squared:.6f}); "
            f"r2 = {self.r2.slope:.4f} ± {self.r2.slope_stderr:.1e} mM⁻¹s⁻¹ (R²={self.r2.r_squared:.6f})"
        )
        return "\n".join(rows)


def relaxivity_series(
    builder: Callable[[float], SpinSystem],
    concentrations_mM,
    *,
    n_points: int = 24,
    span_t1: float = 4.0,
    span_t2: float = 2.0,
    backend: str = "numpy",
    **solver_kwargs,
) -> RelaxivitySeries:
    """For each concentration build a system, simulate IR and spin echo, fit T1/T2, then fit r1/r2.

    Sampling windows adapt to the nominal relaxation times of the observed
    protons (``span_t1 * T1`` and ``span_t2 * T2``) so every fit sees the full decay.
    """
    conc = np.asarray(concentrations_mM, float)
    T1s, T2s = [], []
    for c in conc:
        system = builder(float(c))
        h = system.indices("1H")
        T1n, T2n = float(np.mean(system.T1[h])), float(np.mean(system.T2[h]))
        solver = make_solver(system, backend, **solver_kwargs)
        taus = np.linspace(0, span_t1 * T1n, n_points)
        ir = simulate_inversion_recovery(system, taus, solver=solver)
        T1s.append(fit_inversion_recovery(ir.t, ir.mz)["T1"])
        tes = np.linspace(0, span_t2 * T2n, n_points)
        echo = simulate_spin_echo(system, tes, solver=solver)
        T2s.append(fit_t2_echo(echo.t, echo.meta["amplitude"])["T"])
    T1s, T2s = np.array(T1s), np.array(T2s)
    return RelaxivitySeries(conc, T1s, T2s, linear_relaxivity(conc, 1 / T1s), linear_relaxivity(conc, 1 / T2s))
