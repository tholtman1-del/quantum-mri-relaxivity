"""Spin-1/2 operators on an N-spin Hilbert space.

Conventions (used throughout the package)
-----------------------------------------
* Spin ``0`` is the left-most (most significant) tensor factor, so the
  computational basis index is ``b_0 b_1 ... b_{N-1}`` read as a binary number.
  NOTE: Qiskit is little-endian (qubit 0 is the least significant bit); the
  circuit layer must reverse the order when comparing states.
* ``|0>`` is spin-up (``Iz = +1/2``) and is the equilibrium state that T1
  relaxation returns to; ``|1>`` is spin-down.
* Spin operators are ``I = sigma / 2``.
* RF pulses rotate about an axis in the transverse plane,
  ``n = (cos phi, sin phi, 0)``, i.e. ``R = exp(-i theta (cos phi Ix + sin phi Iy))``.
  With this convention a 90-degree pulse with ``phi = 90 deg`` (``90_y``) takes
  +z to +x and a ``90_x`` pulse takes +z to -y.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from functools import lru_cache

import numpy as np
import scipy.sparse as sp

IX = np.array([[0, 1], [1, 0]], dtype=complex) / 2
IY = np.array([[0, -1j], [1j, 0]], dtype=complex) / 2
IZ = np.array([[1, 0], [0, -1]], dtype=complex) / 2
ID2 = np.eye(2, dtype=complex)
#: |0><1| : relaxes spin-down to spin-up (the equilibrium state). This is the
#: qubit "sigma_minus" amplitude-damping operator in quantum-computing language.
DECAY = np.array([[0, 1], [0, 0]], dtype=complex)


def embed(op: np.ndarray, site: int, n: int) -> sp.csr_matrix:
    """Embed a 2x2 operator acting on ``site`` into an ``n``-spin space."""
    if not 0 <= site < n:
        raise ValueError(f"site {site} out of range for {n} spins")
    left = sp.identity(2**site, dtype=complex, format="csr")
    right = sp.identity(2 ** (n - site - 1), dtype=complex, format="csr")
    return sp.kron(sp.kron(left, sp.csr_matrix(op)), right, format="csr")


@lru_cache(maxsize=64)
def spin_operators(n: int) -> dict[str, tuple[sp.csr_matrix, ...]]:
    """Cached single-site operators ``{"x": (Ix_0, ...), "y": ..., "z": ..., "decay": ...}``."""
    return {
        "x": tuple(embed(IX, i, n) for i in range(n)),
        "y": tuple(embed(IY, i, n) for i in range(n)),
        "z": tuple(embed(IZ, i, n) for i in range(n)),
        "decay": tuple(embed(DECAY, i, n) for i in range(n)),
    }


def total_operator(axis: str, sites: Iterable[int], n: int) -> sp.csr_matrix:
    """Sum of single-site spin operators ``sum_i I_axis^(i)`` over ``sites``."""
    ops = spin_operators(n)[axis]
    out = sp.csr_matrix((2**n, 2**n), dtype=complex)
    for s in sites:
        out = out + ops[s]
    return out.tocsr()


def rotation_2x2(angle: float, phase: float) -> np.ndarray:
    """Single-spin rotation ``exp(-i angle (cos(phase) Ix + sin(phase) Iy))`` (radians)."""
    c, s = np.cos(angle / 2), np.sin(angle / 2)
    return np.array(
        [[c, -1j * s * np.exp(-1j * phase)], [-1j * s * np.exp(1j * phase), c]],
        dtype=complex,
    )


def apply_local_unitary(rho: np.ndarray, u: np.ndarray, sites: Sequence[int], n: int) -> np.ndarray:
    """Return ``U rho U^dagger`` with ``U = prod_{s in sites} u^(s)``, without building ``U``.

    Cost is O(4^n) per site, versus O(8^n) for a dense ``U @ rho @ U^dagger``.
    """
    t = np.asarray(rho, dtype=complex).reshape([2] * (2 * n))
    uc = u.conj()
    for s in sites:
        t = np.moveaxis(np.tensordot(u, t, axes=([1], [s])), 0, s)  # ket side: u . rho
        t = np.moveaxis(np.tensordot(t, uc, axes=([n + s], [1])), -1, n + s)  # bra side: rho . u^dag
    return t.reshape(2**n, 2**n)


def apply_pulse(rho: np.ndarray, angle: float, phase: float, sites: Sequence[int], n: int) -> np.ndarray:
    """Ideal, instantaneous hard pulse on ``sites`` (angles in radians)."""
    return apply_local_unitary(rho, rotation_2x2(angle, phase), sites, n)


def product_state(bits: Sequence[int]) -> np.ndarray:
    """Density matrix of the computational-basis product state ``|b_0 b_1 ...>``."""
    n = len(bits)
    idx = int("".join(str(int(b)) for b in bits), 2) if n else 0
    rho = np.zeros((2**n, 2**n), dtype=complex)
    rho[idx, idx] = 1.0
    return rho


def expectation(op: sp.spmatrix, rho: np.ndarray) -> float:
    """``Re Tr(op rho)`` for a sparse ``op``."""
    coo = op.tocoo()
    return float(np.real(np.sum(coo.data * rho[coo.col, coo.row])))


class Observable:
    """Pre-indexed sparse observable for fast repeated ``Tr(O rho)`` evaluation."""

    def __init__(self, op: sp.spmatrix):
        coo = sp.coo_matrix(op)
        self.op = coo.tocsr()
        self._row, self._col, self._data = coo.row, coo.col, coo.data

    def __call__(self, rho: np.ndarray) -> float:
        return float(np.real(np.sum(self._data * rho[self._col, self._row])))
