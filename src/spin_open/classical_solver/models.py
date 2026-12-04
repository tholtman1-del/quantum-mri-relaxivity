"""Synthetic toy spin systems (no proprietary/clinical data).

All parameters are either synthetic or representative values of the order
reported in public peer-reviewed literature; sources are noted inline.
Units: seconds, Hz for user-facing inputs, rad/s inside :class:`SpinSystem`.
"""

from __future__ import annotations

import numpy as np

from .hamiltonian import SpinSystem

TWO_PI = 2 * np.pi
#: 1H gyromagnetic ratio / 2pi in MHz/T (CODATA).
GAMMA_1H_MHZ_PER_T = 42.577478

#: Representative relaxivities (mM^-1 s^-1) of a linear Gd(III) chelate at 3 T,
#: of the order reported for Gd-DTPA in plasma (Rohrer et al., Invest. Radiol.
#: 2005). Used only as synthetic defaults.
GD_R1_3T = 3.7
GD_R2_3T = 5.2

#: Inner-sphere Gd-H distance ~3.1 A (e.g. Caravan, Chem. Soc. Rev. 2006).
R_GD_H_INNER = 3.1
#: Intramolecular H-H distance in water (A).
R_HH_WATER = 1.52


def single_spin(offset_hz: float = 0.0, T1: float = np.inf, T2: float = np.inf) -> SpinSystem:
    """One isolated proton: the analytic reference for FID / IR / echo."""
    return SpinSystem(
        offsets=[TWO_PI * offset_hz], J=None, D=None, T1=[T1], T2=[T2], species=("1H",), name="single-spin"
    )


def _p2(cos_theta: np.ndarray) -> np.ndarray:
    return 0.5 * (3 * cos_theta**2 - 1)


def _directions(k_max: int = 16) -> np.ndarray:
    """Deterministic, well-spread unit vectors (Fibonacci sphere), fixed for any cluster size."""
    k = np.arange(k_max)
    z = 1 - 2 * (k + 0.5) / k_max
    phi = k * np.pi * (3 - np.sqrt(5))
    r = np.sqrt(1 - z**2)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def water_cluster_geometry(n_protons: int, shell_radii=None) -> np.ndarray:
    """Proton coordinates (A) around a paramagnetic centre at the origin.

    Protons come in water pairs (H-H = 1.52 A). Water ``k`` sits at distance
    ``shell_radii[k]`` from the centre: the first is inner-sphere (3.1 A), the
    rest are second/outer-sphere waters.
    """
    n_waters = (n_protons + 1) // 2
    if shell_radii is None:
        shell_radii = [R_GD_H_INNER] + [4.5 + 1.5 * k for k in range(n_waters)]
    dirs = _directions(max(16, n_waters))
    pos = []
    for k in range(n_waters):
        u = dirs[k]
        v = np.cross(u, [0.0, 0.0, 1.0] if abs(u[2]) < 0.9 else [1.0, 0.0, 0.0])
        v /= np.linalg.norm(v)
        center = shell_radii[k] * u
        pos.extend([center + 0.5 * R_HH_WATER * v, center - 0.5 * R_HH_WATER * v])
    return np.asarray(pos[:n_protons])


def water_gd_cluster(
    n_spins: int,
    concentration_mM: float = 0.0,
    *,
    r1: float = GD_R1_3T,
    r2: float = GD_R2_3T,
    T1_0: float = 3.0,
    T2_0: float = 2.0,
    T1e: float = 1e-3,
    T2e: float = 2e-3,
    hh_dipolar_hz: float = 0.0,
    eh_dipolar_hz: float = 5.0,
    pcs_hz: float = 15.0,
    include_center: bool = True,
) -> SpinSystem:
    """Toy cluster of water protons around one paramagnetic contrast-agent centre.

    Spin 0 is the paramagnetic centre (species ``"e"``, a spin-1/2 stand-in for
    Gd(III) with fast toy electronic relaxation ``T1e``/``T2e``). Its bath is at
    infinite temperature (``polarization = 0``): it flips randomly, and the
    resulting telegraph-noise dipolar field gives the protons an *emergent*
    extra dephasing that is not put in by hand. Spins
    ``1..n_spins-1`` are water protons (species ``"1H"``). With
    ``include_center=False`` all ``n_spins`` are protons.

    The default centre parameters put it in the motional-narrowing regime
    (``|D| T1e << 1``), where the emergent proton dephasing is
    ``~ D^2 T1e`` (~0.5 s^-1 for an inner-sphere proton) and independent of
    ``[C]``: it shifts the R2 intercept, not the r2 slope. ``T2e`` defaults to
    ``2 T1e`` (no extra centre dephasing) because the centre's coherences are
    never excited, which also avoids needless stiffness.

    Couplings (motionally-averaged *residual* values, a synthetic toy):

    * ``D_ij = -b (r_ref / r_ij)^3 P2(cos theta_ij)`` with B0 || z, where
      ``b = 2 pi * hh_dipolar_hz`` at ``r_ref = 1.52 A`` for H-H pairs and
      ``b = 2 pi * eh_dipolar_hz`` at ``r_ref = 3.1 A`` for centre-H pairs.
    * Proton offsets: pseudo-contact-like shift ``pcs_hz (3.1/r)^3 P2(cos theta)``.
    * ``hh_dipolar_hz = 0`` by default: intramolecular H-H couplings average out
      in an isotropic liquid. Set it > 0 (e.g. 10 Hz, an "ordered tissue"
      variant) for genuinely interacting, non-commuting proton dynamics, which
      is the interesting regime for Trotter benchmarks. Hahn-echo decays are
      then dipolar-modulated and are *not* single-exponential.

    Proton relaxation follows the fast-exchange relaxivity model
    ``1/T1 = 1/T1_0 + r1 [C]`` and ``1/T2 = 1/T2_0 + r2 [C]`` (``[C]`` in mM),
    so the linear relaxivity slope is a known ground truth.
    """
    n_center = 1 if include_center else 0
    n_protons = n_spins - n_center
    if n_protons < 1:
        raise ValueError("need at least one proton")
    pos_h = water_cluster_geometry(n_protons)
    positions = np.vstack([np.zeros((n_center, 3)), pos_h])
    species = ("e",) * n_center + ("1H",) * n_protons
    n = n_spins

    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            rvec = positions[j] - positions[i]
            r = np.linalg.norm(rvec)
            cos_t = rvec[2] / r
            if species[i] == species[j]:
                b, r_ref = TWO_PI * hh_dipolar_hz, R_HH_WATER
            else:
                b, r_ref = TWO_PI * eh_dipolar_hz, R_GD_H_INNER
            D[i, j] = D[j, i] = -b * (r_ref / r) ** 3 * _p2(cos_t)

    offsets = np.zeros(n)
    T1 = np.empty(n)
    T2 = np.empty(n)
    R1 = 1 / T1_0 + r1 * concentration_mM
    R2 = 1 / T2_0 + r2 * concentration_mM
    for i in range(n):
        if species[i] == "e":
            T1[i], T2[i] = T1e, T2e
        else:
            r = np.linalg.norm(positions[i])
            if include_center:
                offsets[i] = TWO_PI * pcs_hz * (R_GD_H_INNER / r) ** 3 * _p2(positions[i][2] / r)
            T1[i], T2[i] = 1 / R1, 1 / R2

    labels = (("Gd*",) if include_center else ()) + tuple(f"H{k}" for k in range(n_protons))
    return SpinSystem(
        offsets=offsets,
        J=None,
        D=D,
        T1=T1,
        T2=T2,
        species=species,
        labels=labels,
        polarization=[0.0 if sp_ == "e" else 1.0 for sp_ in species],
        name=f"water-Gd cluster N={n_spins}, C={concentration_mM:g} mM",
        meta={"positions_A": positions, "concentration_mM": concentration_mM, "r1": r1, "r2": r2},
    )


def lactate(
    field_tesla: float = 3.0, T1: float = 1.5, T2: float = 0.25, carrier_ppm: float | None = None
) -> SpinSystem:
    """4-spin lactate (A3X): CH (4.0974 ppm) + CH3 (1.3142 ppm), 3J = 6.933 Hz.

    Chemical shifts and coupling from Govindaraju, Young & Maudsley,
    NMR Biomed. 13:129 (2000). T1/T2 are representative toy values.
    The carrier defaults to the midpoint of the two resonances.
    """
    nu0_mhz = GAMMA_1H_MHZ_PER_T * field_tesla
    ppm = np.array([4.0974, 1.3142, 1.3142, 1.3142])
    if carrier_ppm is None:
        carrier_ppm = 0.5 * (ppm[0] + ppm[1])
    offsets = TWO_PI * (ppm - carrier_ppm) * nu0_mhz  # ppm * MHz = Hz
    J = np.zeros((4, 4))
    J[0, 1:] = J[1:, 0] = 6.933
    return SpinSystem(
        offsets=offsets,
        J=J,
        D=None,
        T1=T1,
        T2=T2,
        species=("1H",) * 4,
        labels=("CH", "CH3a", "CH3b", "CH3c"),
        name=f"lactate @ {field_tesla:g} T",
        meta={"field_tesla": field_tesla, "carrier_ppm": carrier_ppm, "ppm": ppm},
    )


def heisenberg_chain(n: int, J_hz: float = 10.0, offsets_hz=None, T1: float = np.inf, T2: float = np.inf) -> SpinSystem:
    """Nearest-neighbour isotropic Heisenberg chain: a scalable generic benchmark."""
    J = np.zeros((n, n))
    for i in range(n - 1):
        J[i, i + 1] = J[i + 1, i] = J_hz
    off = np.zeros(n) if offsets_hz is None else TWO_PI * np.asarray(offsets_hz, dtype=float)
    return SpinSystem(offsets=off, J=J, D=None, T1=T1, T2=T2, species=("1H",) * n, name=f"Heisenberg chain N={n}")
