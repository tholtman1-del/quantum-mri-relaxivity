"""Exact Lindblad (Liouville-von Neumann + dissipation) time evolution.

Master equation::

    d rho / dt = -i [H, rho] + sum_k g_k (L_k rho L_k^+ - 1/2 {L_k^+ L_k, rho})
               = -i H_eff rho + i rho H_eff^+ + sum_k g_k L_k rho L_k^+,
    H_eff = H - (i/2) sum_k g_k L_k^+ L_k.

Two exact back-ends share one interface:

``"propagator"``
    Builds the dense ``4^N x 4^N`` Liouvillian and caches ``expm(L dt)`` per
    distinct step. Exact to machine precision; practical for N <= 5-6.
``"ode"``
    Integrates the matrix-form equation (only ``2^N x 2^N`` dense state, sparse
    operators) with an adaptive 8th-order Dormand-Prince integrator and dense
    output. Error controlled by ``rtol``/``atol``; scales to N ~ 10-12.

Both are independent of QuTiP; :mod:`.qutip_backend` provides a third,
independent implementation used for cross-validation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.integrate import DOP853

from .hamiltonian import SpinSystem
from .operators import Observable


@dataclass
class EvolutionResult:
    times: np.ndarray
    expect: dict[str, np.ndarray]
    final_state: np.ndarray


def _check_times(times) -> np.ndarray:
    t = np.atleast_1d(np.asarray(times, dtype=float))
    if t.ndim != 1 or t.size == 0:
        raise ValueError("times must be a non-empty 1-D sequence")
    if t[0] < 0 or np.any(np.diff(t) < 0):
        raise ValueError("times must be non-negative and non-decreasing (t=0 is the initial state)")
    return t


class LindbladSolver:
    """Exact density-matrix solver for a :class:`SpinSystem`.

    Parameters
    ----------
    method : ``"auto"`` | ``"propagator"`` | ``"ode"``. ``"auto"`` uses the
        propagator for ``N <= max_propagator_spins`` and the ODE integrator otherwise.
    rtol, atol : integrator tolerances for the ``"ode"`` method.
    """

    def __init__(
        self,
        system: SpinSystem,
        method: str = "auto",
        rtol: float = 1e-9,
        atol: float = 1e-11,
        max_propagator_spins: int = 5,
    ):
        if method == "auto":
            method = "propagator" if system.n <= max_propagator_spins else "ode"
        if method not in ("propagator", "ode"):
            raise ValueError(f"unknown method {method!r}")
        self.system = system
        self.method = method
        self.rtol, self.atol = rtol, atol
        self.n, self.d = system.n, system.dim
        H = system.hamiltonian()
        self._jumps = [(g, L.tocsr()) for g, L in system.collapse_operators()]
        heff = H.astype(complex)
        for g, L in self._jumps:
            heff = heff - 0.5j * g * (L.conj().T @ L)
        self._heff = heff.tocsr()
        self._liouvillian: np.ndarray | None = None
        self._prop_cache: dict[float, np.ndarray] = {}
        self.n_rhs_evals = 0

    # ----------------------------------------------------------- generators
    def rhs(self, rho: np.ndarray) -> np.ndarray:
        """``d rho/dt`` for a Hermitian ``rho`` (matrix form, sparse-dense products only)."""
        self.n_rhs_evals += 1
        a = -1j * (self._heff @ rho)
        out = a + a.conj().T
        for g, L in self._jumps:
            # L rho L^+ = L (L rho)^+  for Hermitian rho
            out += g * (L @ (L @ rho).conj().T)
        return out

    def liouvillian(self) -> np.ndarray:
        """Dense superoperator acting on row-major ``vec(rho) = rho.reshape(-1)``.

        Uses ``vec(A rho B) = (A kron B^T) vec(rho)``.
        """
        if self._liouvillian is None:
            eye = sp.identity(self.d, dtype=complex, format="csr")
            heff = self._heff
            sup = -1j * sp.kron(heff, eye) + 1j * sp.kron(eye, heff.conj())
            for g, L in self._jumps:
                sup = sup + g * sp.kron(L, L.conj())
            self._liouvillian = sup.toarray()
        return self._liouvillian

    def _propagator(self, dt: float) -> np.ndarray:
        key = round(float(dt), 15)
        P = self._prop_cache.get(key)
        if P is None:
            P = sla.expm(self.liouvillian() * dt)
            if len(self._prop_cache) > 8:
                self._prop_cache.clear()
            self._prop_cache[key] = P
        return P

    # --------------------------------------------------------------- evolve
    def evolve(
        self,
        rho0: np.ndarray,
        times,
        observables: Mapping[str, sp.spmatrix] | None = None,
    ) -> EvolutionResult:
        """Evolve ``rho0`` (at t=0) and record ``Re Tr(O rho(t))`` at each time in ``times``."""
        t = _check_times(times)
        rho0 = np.asarray(rho0, dtype=complex)
        if rho0.shape != (self.d, self.d):
            raise ValueError(f"rho0 must be {self.d}x{self.d}")
        rho0 = 0.5 * (rho0 + rho0.conj().T)
        obs = {k: Observable(v) for k, v in (observables or {}).items()}
        expect = {k: np.empty(t.size) for k in obs}

        def record(i: int, rho: np.ndarray) -> None:
            for k, o in obs.items():
                expect[k][i] = o(rho)

        if self.method == "propagator":
            final = self._evolve_propagator(rho0, t, record)
        else:
            final = self._evolve_ode(rho0, t, record)
        return EvolutionResult(t, expect, final)

    def final_state(self, rho0: np.ndarray, t: float) -> np.ndarray:
        """Convenience: ``rho(t)`` only."""
        return self.evolve(rho0, [t]).final_state

    def _evolve_propagator(self, rho0, t, record):
        vec = rho0.reshape(-1).copy()
        t_prev = 0.0
        for i, ti in enumerate(t):
            dt = ti - t_prev
            if dt > 0:
                vec = self._propagator(dt) @ vec
            t_prev = ti
            record(i, vec.reshape(self.d, self.d))
        return vec.reshape(self.d, self.d)

    def _evolve_ode(self, rho0, t, record):
        d = self.d
        k = 0
        while k < t.size and t[k] == 0.0:
            record(k, rho0)
            k += 1
        if k == t.size:
            return rho0.copy()

        def fun(_t, y):
            return self.rhs(y.reshape(d, d)).reshape(-1)

        integ = DOP853(fun, 0.0, rho0.reshape(-1), t_bound=float(t[-1]), rtol=self.rtol, atol=self.atol)
        while k < t.size:
            msg = integ.step()
            if integ.status == "failed":
                raise RuntimeError(f"ODE integration failed: {msg}")
            dense = integ.dense_output()
            while k < t.size and t[k] <= integ.t:
                y = integ.y if t[k] == integ.t else dense(t[k])
                record(k, y.reshape(d, d))
                k += 1
        return integ.y.reshape(d, d).copy()
