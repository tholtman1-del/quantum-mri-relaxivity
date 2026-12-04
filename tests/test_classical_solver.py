import numpy as np
import pytest

from spin_open.classical_solver import (
    LindbladSolver,
    SpinSystem,
    equilibrium_state,
    fid_spectrum,
    fit_inversion_recovery,
    fit_t2_echo,
    fit_t2_star,
    heisenberg_chain,
    lactate,
    linear_relaxivity,
    magnetization_observables,
    normalized_rmse,
    relaxivity_series,
    simulate_fid,
    simulate_inversion_recovery,
    simulate_spin_echo,
    single_spin,
    water_gd_cluster,
)
from spin_open.classical_solver.operators import apply_pulse, expectation, spin_operators

METHODS = ["propagator", "ode"]
TWO_PI = 2 * np.pi


# ---------------------------------------------------------------- conventions
def test_pulse_conventions():
    rho = equilibrium_state(single_spin())
    ops = spin_operators(1)
    r = apply_pulse(rho, np.pi / 2, np.pi / 2, [0], 1)  # 90_y: +z -> +x
    assert expectation(2 * ops["x"][0], r) == pytest.approx(1.0)
    r = apply_pulse(rho, np.pi / 2, 0.0, [0], 1)  # 90_x: +z -> -y
    assert expectation(2 * ops["y"][0], r) == pytest.approx(-1.0)
    r = apply_pulse(rho, np.pi, 0.0, [0], 1)  # 180: inversion
    assert expectation(2 * ops["z"][0], r) == pytest.approx(-1.0)


def test_pulse_matches_dense_unitary():
    rng = np.random.default_rng(0)
    n = 3
    a = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    from spin_open.classical_solver.operators import rotation_2x2

    u = rotation_2x2(0.7, 1.1)
    U = np.kron(np.kron(u, np.eye(2)), u)  # sites 0 and 2
    np.testing.assert_allclose(apply_pulse(rho, 0.7, 1.1, [0, 2], n), U @ rho @ U.conj().T, atol=1e-13)


# --------------------------------------------------------------- Hamiltonian
def test_two_spin_heisenberg_spectrum():
    # 2 pi J I1.I2: triplet at +pi J/2 (x3), singlet at -3 pi J/2
    J = 7.0
    sys = SpinSystem(offsets=[0, 0], J=[[0, J], [J, 0]], D=None, T1=np.inf, T2=np.inf, species=("1H", "1H"))
    ev = np.sort(np.linalg.eigvalsh(sys.hamiltonian().toarray()))
    np.testing.assert_allclose(ev, np.sort([-1.5 * np.pi * J] + [0.5 * np.pi * J] * 3), atol=1e-12)


def test_dipolar_and_heteronuclear_forms():
    D = 3.0
    homo = SpinSystem([0, 0], None, [[0, D], [D, 0]], np.inf, np.inf, ("1H", "1H")).hamiltonian().toarray()
    het = SpinSystem([0, 0], None, [[0, D], [D, 0]], np.inf, np.inf, ("e", "1H")).hamiltonian().toarray()
    ops = spin_operators(2)
    ix, iy, iz = (ops[a] for a in "xyz")
    dot = (ix[0] @ ix[1] + iy[0] @ iy[1] + iz[0] @ iz[1]).toarray()
    zz = (iz[0] @ iz[1]).toarray()
    np.testing.assert_allclose(homo, D * (3 * zz - dot), atol=1e-14)
    np.testing.assert_allclose(het, 2 * D * zz, atol=1e-14)


def test_invalid_relaxation_rejected():
    with pytest.raises(ValueError):
        single_spin(T1=1.0, T2=2.5)


# ---------------------------------------------- analytic single-spin curves
@pytest.mark.parametrize("method", METHODS)
def test_single_spin_fid_analytic(method):
    nu, T1, T2 = 12.0, 1.3, 0.4
    sys = single_spin(nu, T1, T2)
    t = np.linspace(0, 1.0, 101)
    c = simulate_fid(sys, t, solver=LindbladSolver(sys, method=method))
    env = np.exp(-t / T2)
    np.testing.assert_allclose(c.mx, env * np.cos(TWO_PI * nu * t), atol=1e-7)
    np.testing.assert_allclose(c.my, env * np.sin(TWO_PI * nu * t), atol=1e-7)
    np.testing.assert_allclose(c.mz, 1 - np.exp(-t / T1), atol=1e-7)


@pytest.mark.parametrize("method", METHODS)
def test_single_spin_inversion_recovery_analytic(method):
    sys = single_spin(5.0, T1=0.8, T2=0.3)
    tau = np.linspace(0, 4, 41)
    c = simulate_inversion_recovery(sys, tau, solver=LindbladSolver(sys, method=method))
    np.testing.assert_allclose(c.mz, 1 - 2 * np.exp(-tau / 0.8), atol=1e-7)
    fit = fit_inversion_recovery(c.t, c.mz)
    assert fit["T1"] == pytest.approx(0.8, rel=1e-6)
    assert fit["B"] == pytest.approx(2.0, rel=1e-6)


@pytest.mark.parametrize("method", METHODS)
def test_single_spin_echo_refocuses_offset(method):
    sys = single_spin(37.0, T1=2.0, T2=0.25)
    te = np.linspace(0, 0.8, 17)
    c = simulate_spin_echo(sys, te, solver=LindbladSolver(sys, method=method))
    np.testing.assert_allclose(c.meta["amplitude"], np.exp(-te / 0.25), atol=1e-7)
    np.testing.assert_allclose(c.mx, 0.0, atol=1e-7)
    assert fit_t2_echo(c.t, c.meta["amplitude"])["T"] == pytest.approx(0.25, rel=1e-6)


def test_t2_star_and_spectrum_peak():
    nu, T2 = 20.0, 0.2
    sys = single_spin(nu, 3.0, T2)
    t = np.arange(512) * 2e-3
    c = simulate_fid(sys, t)
    assert fit_t2_star(c.t, c.mx, c.my)["T"] == pytest.approx(T2, rel=1e-6)
    f, s = fid_spectrum(c.t, c.transverse)
    assert f[np.argmax(s.real)] == pytest.approx(nu, abs=0.3)


# ------------------------------------------------- solver cross-validation
def _random_system(n, seed=1):
    rng = np.random.default_rng(seed)
    J = rng.uniform(-8, 8, (n, n))
    D = rng.uniform(-20, 20, (n, n))
    T1 = rng.uniform(0.3, 2.0, n)
    T2 = T1 * rng.uniform(0.1, 1.5, n)
    species = tuple("e" if i == 0 else "1H" for i in range(n))
    return SpinSystem(rng.uniform(-60, 60, n), J + J.T, D + D.T, T1, T2, species)


def _mixed_state(n, seed=2):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(2**n, 2**n)) + 1j * rng.normal(size=(2**n, 2**n))
    rho = a @ a.conj().T
    return rho / np.trace(rho)


def test_propagator_vs_ode_agree():
    sys = _random_system(4)
    rho0 = _mixed_state(4)
    t = np.linspace(0, 0.5, 26)
    obs = magnetization_observables(sys)
    a = LindbladSolver(sys, method="propagator").evolve(rho0, t, obs)
    b = LindbladSolver(sys, method="ode").evolve(rho0, t, obs)
    for k in obs:
        np.testing.assert_allclose(a.expect[k], b.expect[k], atol=1e-8)
    np.testing.assert_allclose(a.final_state, b.final_state, atol=1e-8)


def test_matches_qutip():
    pytest.importorskip("qutip")
    from spin_open.classical_solver.qutip_backend import QutipSolver

    sys = _random_system(4, seed=5).with_updates(polarization=[0.0, 1.0, 0.6, 1.0])
    rho0 = _mixed_state(4, seed=6)
    t = np.linspace(0.05, 0.5, 10)  # also exercises t[0] > 0
    obs = magnetization_observables(sys)
    a = LindbladSolver(sys, method="propagator").evolve(rho0, t, obs)
    b = QutipSolver(sys).evolve(rho0, t, obs)
    for k in obs:
        np.testing.assert_allclose(a.expect[k], b.expect[k], atol=1e-7)
    np.testing.assert_allclose(a.final_state, b.final_state, atol=1e-7)


@pytest.mark.parametrize("method", METHODS)
def test_physicality_preserved(method):
    sys = _random_system(4, seed=9)
    rho = LindbladSolver(sys, method=method).final_state(_mixed_state(4, seed=3), 0.7)
    assert np.trace(rho).real == pytest.approx(1.0, abs=1e-9)
    np.testing.assert_allclose(rho, rho.conj().T, atol=1e-10)
    assert np.linalg.eigvalsh(rho).min() > -1e-9


# -------------------------------------------------------------- physics checks
def test_isotropic_coupling_invisible_in_total_magnetization():
    # [H_J, sum I] = 0 with equal shifts: FID equals the uncoupled one.
    coupled = heisenberg_chain(4, J_hz=9.0, offsets_hz=[5.0] * 4, T1=1.0, T2=0.5)
    free = heisenberg_chain(4, J_hz=0.0, offsets_hz=[5.0] * 4, T1=1.0, T2=0.5)
    t = np.linspace(0, 1, 51)
    a, b = simulate_fid(coupled, t), simulate_fid(free, t)
    np.testing.assert_allclose(a.mx, b.mx, atol=1e-9)
    np.testing.assert_allclose(a.my, b.my, atol=1e-9)


def test_lactate_spectrum_shows_j_splitting():
    sys = lactate(T1=3.0, T2=1.0)
    t = np.arange(4096) * 1e-3
    f, s = fid_spectrum(t, simulate_fid(sys, t).transverse, zero_fill=4)
    # CH3 doublet around -177.6 Hz with 6.93 Hz splitting (weak coupling)
    nu_ch3 = (sys.offsets[1]) / TWO_PI
    window = (f > nu_ch3 - 10) & (f < nu_ch3 + 10)
    fw, sw = f[window], s.real[window]
    peaks = [i for i in range(1, len(sw) - 1) if sw[i] > sw[i - 1] and sw[i] > sw[i + 1] and sw[i] > 0.3 * sw.max()]
    assert len(peaks) == 2
    assert abs(fw[peaks[1]] - fw[peaks[0]]) == pytest.approx(6.933, abs=0.15)


def test_water_cluster_t1_unaffected_by_couplings():
    # Secular couplings commute with total proton Iz -> IR is exactly mono-exponential,
    # even in the interacting (residual H-H dipolar) variant.
    sys = water_gd_cluster(4, concentration_mM=0.5, hh_dipolar_hz=10.0)
    T1 = sys.T1[1]
    tau = np.linspace(0, 4 * T1, 30)
    c = simulate_inversion_recovery(sys, tau)
    np.testing.assert_allclose(c.mz, 1 - 2 * np.exp(-tau / T1), atol=1e-8)


def test_relaxivity_recovers_ground_truth():
    series = relaxivity_series(lambda c: water_gd_cluster(3, c), [0.0, 0.25, 0.5, 1.0], n_points=20)
    assert series.r1.slope == pytest.approx(3.7, rel=1e-4)
    assert series.r1.intercept == pytest.approx(1 / 3.0, rel=1e-3)
    # The fluctuating centre adds an emergent, concentration-independent dephasing:
    # it raises the R2 intercept above 1/T2_0 = 0.5 s^-1 but leaves the slope intact.
    assert series.r2.slope == pytest.approx(5.2, rel=0.01)
    assert series.r2.intercept > 0.5 + 0.3


def test_paramagnetic_centre_bath_is_infinite_temperature():
    sys = water_gd_cluster(3, 0.5)
    eq = sys.equilibrium_state()
    # equilibrium is a fixed point of the full Lindbladian
    np.testing.assert_allclose(LindbladSolver(sys).final_state(eq, 0.3), eq, atol=1e-10)
    # centre (spin 0) is maximally mixed in equilibrium; protons are polarised
    ops = spin_operators(3)
    assert expectation(ops["z"][0], eq) == pytest.approx(0.0)
    assert expectation(ops["z"][1], eq) == pytest.approx(0.5)


def test_generalised_amplitude_damping_rates():
    sys = SpinSystem([0.0], None, None, T1=[0.2], T2=[0.4], species=("e",), polarization=0.3)
    rates = sorted(g for g, _ in sys.collapse_operators())
    np.testing.assert_allclose(rates, sorted([5.0 * 1.3 / 2, 5.0 * 0.7 / 2]))
    # Mz relaxes from +1 toward p = 0.3 with rate 1/T1
    from spin_open.classical_solver.operators import product_state

    res = LindbladSolver(sys).evolve(product_state([0]), [0.1, 0.5], {"mz": 2 * spin_operators(1)["z"][0]})
    np.testing.assert_allclose(res.expect["mz"], 0.3 + 0.7 * np.exp(-np.array([0.1, 0.5]) / 0.2), atol=1e-10)


def test_linear_relaxivity_and_nrmse():
    c = np.array([0, 0.5, 1.0, 2.0])
    r = linear_relaxivity(c, 0.4 + 4.1 * c)
    assert r.slope == pytest.approx(4.1)
    assert r.intercept == pytest.approx(0.4)
    assert normalized_rmse([0, 1, 2], [0, 1, 2]) == 0
    assert normalized_rmse([0, 1, 2], [0.1, 1.1, 2.1]) == pytest.approx(0.05)


@pytest.mark.slow
def test_ode_scales_to_eight_spins():
    sys = water_gd_cluster(8, 0.5)
    t = np.linspace(0, 0.05, 6)
    c = simulate_fid(sys, t)
    assert c.mx[0] == pytest.approx(1.0)
    assert np.all(np.abs(c.transverse) <= 1 + 1e-9)


def test_thermal_regime_normalisation_and_lactate_roof_effect():
    # In the thermal (low-polarisation) limit the normalised curves are unchanged for an
    # isolated spin, and the lactate CH3 doublet only shows the weak roof effect (~J/dv).
    one = single_spin(5.0, 1.0, 0.5)
    t = np.linspace(0, 1, 21)
    a = simulate_inversion_recovery(one, t)
    b = simulate_inversion_recovery(one.with_updates(polarization=1e-3), t)
    np.testing.assert_allclose(a.mz, b.mz, atol=1e-8)

    sys = lactate(T1=1.5, T2=0.25).with_updates(polarization=1e-3)
    t = np.arange(2048) * 1e-3
    f, s = fid_spectrum(t, simulate_fid(sys, t).transverse, zero_fill=4)
    nu = sys.offsets[1] / TWO_PI
    h = [s.real[(f > c - 2) & (f < c + 2)].max() for c in (nu - 3.4665, nu + 3.4665)]
    assert 1.0 < h[1] / h[0] < 1.06
