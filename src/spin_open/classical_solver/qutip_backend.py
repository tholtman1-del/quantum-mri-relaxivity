"""QuTiP ``mesolve`` back-end with the same interface as :class:`LindbladSolver`.

Used as an independent reference implementation (cross-validation in the test
suite) and as an optional production back-end. Requires ``qutip >= 5``.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import scipy.sparse as sp

from .hamiltonian import SpinSystem
from .lindblad import EvolutionResult, _check_times


class QutipSolver:
    method = "qutip"

    def __init__(self, system: SpinSystem, rtol: float = 1e-10, atol: float = 1e-12, nsteps: int = 1_000_000):
        import qutip  # deferred: optional dependency

        self._qt = qutip
        self.system = system
        self.n, self.d = system.n, system.dim
        self._dims = [[2] * self.n, [2] * self.n]
        self.H = qutip.Qobj(system.hamiltonian(), dims=self._dims)
        self.c_ops = [qutip.Qobj(np.sqrt(g) * L, dims=self._dims) for g, L in system.collapse_operators()]
        self.options = {"store_final_state": True, "rtol": rtol, "atol": atol, "nsteps": nsteps}

    def evolve(
        self,
        rho0: np.ndarray,
        times,
        observables: Mapping[str, sp.spmatrix] | None = None,
    ) -> EvolutionResult:
        qt = self._qt
        t = _check_times(times)
        names = list((observables or {}).keys())
        e_ops = [qt.Qobj(observables[k], dims=self._dims) for k in names]
        r0 = qt.Qobj(np.asarray(rho0, dtype=complex), dims=self._dims)
        if t[-1] == 0.0:
            rho = np.asarray(rho0, dtype=complex)
            expect = {k: np.full(t.size, float(np.real((e.full() @ rho).trace()))) for k, e in zip(names, e_ops)}
            return EvolutionResult(t, expect, rho.copy())
        prepend = t[0] > 0
        tlist = np.concatenate([[0.0], t]) if prepend else t
        res = qt.mesolve(self.H, r0, tlist, c_ops=self.c_ops, e_ops=e_ops, options=self.options)
        expect = {}
        for k, vals in zip(names, res.expect):
            vals = np.real(np.asarray(vals))
            expect[k] = vals[1:] if prepend else vals
        return EvolutionResult(t, expect, res.final_state.full())
