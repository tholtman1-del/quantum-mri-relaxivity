"""Coupled spin-1/2 systems: Heisenberg-Zeeman-dipolar Hamiltonian plus Lindblad relaxation.

Hamiltonian (rotating frame, angular units of rad/s; ``J`` in Hz)::

    H = sum_i w_i Iz_i
      + sum_{i<j} 2 pi J_ij (I_i . I_j)
      + sum_{i<j} D_ij (3 Iz_i Iz_j - I_i . I_j)

For *heteronuclear* pairs (different ``species``, e.g. a proton and the
paramagnetic centre) the flip-flop terms are non-secular and are dropped
(``secular_heteronuclear=True``, the default)::

    2 pi J_ij (I_i . I_j)          ->  2 pi J_ij Iz_i Iz_j
    D_ij (3 Iz_i Iz_j - I_i . I_j) ->  2 D_ij Iz_i Iz_j

Relaxation is local (one bath per spin):

* T1: (generalised) amplitude damping toward the equilibrium polarisation
  ``p_i`` (``Mz_eq = p_i``): ``L = |0><1|`` at rate ``(1+p)/(2 T1)`` and
  ``L = |1><0|`` at rate ``(1-p)/(2 T1)``. ``p = 1`` (default, protons) is
  plain amplitude damping to ``|0>``; ``p = 0`` is an infinite-temperature bath
  (e.g. a paramagnetic electron spin that flips randomly at rate ``1/T1``).
* T2: additional pure dephasing ``L = sigma_z`` with rate ``gamma_phi / 2`` where
  ``gamma_phi = 1/T2 - 1/(2 T1)``, so the total transverse decay rate is ``1/T2``.
  This requires ``T2 <= 2 T1``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp

from .operators import spin_operators


def _as_vector(x, n: int, name: str) -> np.ndarray:
    v = np.broadcast_to(np.asarray(x, dtype=float), (n,)).copy()
    if v.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},)")
    return v


def _as_coupling(x, n: int, name: str) -> np.ndarray:
    m = np.zeros((n, n)) if x is None else np.asarray(x, dtype=float).copy()
    if m.shape != (n, n):
        raise ValueError(f"{name} must have shape ({n}, {n})")
    if not np.allclose(m, m.T):
        raise ValueError(f"{name} must be symmetric")
    np.fill_diagonal(m, 0.0)
    return m


@dataclass(frozen=True, eq=False)
class SpinSystem:
    """A cluster of coupled spin-1/2 nuclei / centres with local relaxation.

    Parameters
    ----------
    offsets : rotating-frame offsets ``w_i`` in rad/s.
    J : scalar couplings ``J_ij`` in Hz (symmetric, diagonal ignored).
    D : secular dipolar couplings ``D_ij`` in rad/s (symmetric, diagonal ignored).
    T1, T2 : relaxation times in seconds per spin (``np.inf`` = no relaxation).
    species : label per spin, e.g. ``"1H"`` or ``"e"``; pulses and observables
        select spins by species.
    polarization : equilibrium polarisation ``p_i`` in [0, 1] per spin (default 1).
    """

    offsets: np.ndarray
    J: np.ndarray
    D: np.ndarray
    T1: np.ndarray
    T2: np.ndarray
    species: tuple[str, ...]
    labels: tuple[str, ...] = ()
    name: str = ""
    secular_heteronuclear: bool = True
    polarization: np.ndarray | float = 1.0
    meta: dict = field(default_factory=dict, compare=False)

    def __post_init__(self):
        n = len(self.species)
        if n < 1:
            raise ValueError("a SpinSystem needs at least one spin")
        object.__setattr__(self, "species", tuple(self.species))
        object.__setattr__(self, "offsets", _as_vector(self.offsets, n, "offsets"))
        object.__setattr__(self, "J", _as_coupling(self.J, n, "J"))
        object.__setattr__(self, "D", _as_coupling(self.D, n, "D"))
        T1 = _as_vector(self.T1, n, "T1")
        T2 = _as_vector(self.T2, n, "T2")
        if np.any(T1 <= 0) or np.any(T2 <= 0):
            raise ValueError("T1 and T2 must be positive")
        bad = T2 > 2 * T1 * (1 + 1e-12)
        if np.any(bad):
            raise ValueError(f"T2 must satisfy T2 <= 2*T1 (violated for spins {np.flatnonzero(bad).tolist()})")
        pol = _as_vector(self.polarization, n, "polarization")
        if np.any(pol < 0) or np.any(pol > 1):
            raise ValueError("polarization must lie in [0, 1]")
        object.__setattr__(self, "polarization", pol)
        object.__setattr__(self, "T1", T1)
        object.__setattr__(self, "T2", T2)
        labels = tuple(self.labels) if self.labels else tuple(f"{s}{i}" for i, s in enumerate(self.species))
        if len(labels) != n:
            raise ValueError("labels must have one entry per spin")
        object.__setattr__(self, "labels", labels)

    # ------------------------------------------------------------------ basics
    @property
    def n(self) -> int:
        return len(self.species)

    @property
    def dim(self) -> int:
        return 2**self.n

    def indices(self, species: str | Sequence[str] | None = None) -> list[int]:
        """Indices of spins of the given species (all spins if ``None``)."""
        if species is None:
            return list(range(self.n))
        wanted = {species} if isinstance(species, str) else set(species)
        idx = [i for i, s in enumerate(self.species) if s in wanted]
        if not idx:
            raise ValueError(f"no spins of species {species!r} in {self.species}")
        return idx

    def with_updates(self, **changes) -> SpinSystem:
        """Return a copy with some fields replaced (re-validated)."""
        return replace(self, **changes)

    # ------------------------------------------------------------- operators
    def hamiltonian(self) -> sp.csr_matrix:
        n = self.n
        ops = spin_operators(n)
        Ix, Iy, Iz = ops["x"], ops["y"], ops["z"]
        H = sp.csr_matrix((self.dim, self.dim), dtype=complex)
        for i in range(n):
            if self.offsets[i] != 0.0:
                H = H + self.offsets[i] * Iz[i]
        for i in range(n):
            for j in range(i + 1, n):
                jij, dij = 2 * np.pi * self.J[i, j], self.D[i, j]
                if jij == 0.0 and dij == 0.0:
                    continue
                zz = Iz[i] @ Iz[j]
                if self.secular_heteronuclear and self.species[i] != self.species[j]:
                    H = H + (jij + 2 * dij) * zz
                else:
                    flipflop = Ix[i] @ Ix[j] + Iy[i] @ Iy[j]
                    # J (xx+yy+zz) + D (3zz - xx - yy - zz) = (J - D)(xx+yy) + (J + 2D) zz
                    H = H + (jij - dij) * flipflop + (jij + 2 * dij) * zz
        return H.tocsr()

    def dephasing_rates(self) -> np.ndarray:
        """Pure-dephasing rates ``gamma_phi = 1/T2 - 1/(2 T1)`` (>= 0)."""
        return np.maximum(1 / self.T2 - 0.5 / self.T1, 0.0)

    def collapse_operators(self) -> list[tuple[float, sp.csr_matrix]]:
        """Lindblad channels as ``(rate, L)`` pairs: ``D[L] rho = rate (L rho L^+ - {L^+ L, rho}/2)``."""
        ops = spin_operators(self.n)
        out: list[tuple[float, sp.csr_matrix]] = []
        gphi = self.dephasing_rates()
        for i in range(self.n):
            if np.isfinite(self.T1[i]):
                g1, p = 1.0 / self.T1[i], self.polarization[i]
                out.append((g1 * (1 + p) / 2, ops["decay"][i]))
                if p < 1:
                    out.append((g1 * (1 - p) / 2, ops["decay"][i].conj().T.tocsr()))
            if gphi[i] > 0:
                out.append((gphi[i] / 2, 2 * ops["z"][i]))  # L = sigma_z
        return out

    def equilibrium_state(self) -> np.ndarray:
        """Product of single-spin equilibria ``diag((1+p)/2, (1-p)/2)`` (fixed point of the T1 channels)."""
        rho = np.ones((1, 1), dtype=complex)
        for p in self.polarization:
            rho = np.kron(rho, np.diag([(1 + p) / 2, (1 - p) / 2]).astype(complex))
        return rho

    def summary(self) -> str:
        rows = [f"SpinSystem {self.name!r}: {self.n} spins, dim {self.dim}"]
        for i in range(self.n):
            rows.append(
                f"  [{i}] {self.labels[i]:>6s}  offset={self.offsets[i] / (2 * np.pi):9.3f} Hz"
                f"  T1={self.T1[i]:.4g} s  T2={self.T2[i]:.4g} s"
            )
        return "\n".join(rows)
