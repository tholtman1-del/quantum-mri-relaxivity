import warnings

import numpy as np
import pytest

pytest.importorskip("qiskit_aer")
pytest.importorskip("mitiq")

from dataclasses import replace  # noqa: E402

from qiskit import QuantumCircuit  # noqa: E402
from qiskit.quantum_info import DensityMatrix, Operator, SparsePauliOp  # noqa: E402

from spin_open.classical_solver import heisenberg_chain, simulate_fid, single_spin, water_gd_cluster  # noqa: E402
from spin_open.mitigation_bench import (  # noqa: E402
    EAGLE_LIKE,
    DeviceNoise,
    MitigationConfig,
    NoisyExecutor,
    OpenSystemCompiler,
    extrapolate,
    fold_2q_gates,
    magnetization_paulis,
    schedule,
    twirl,
)
from spin_open.mitigation_bench.bench import coherent_time  # noqa: E402
from spin_open.quantum_circuits import TrotterCompiler, trotter_fid  # noqa: E402

warnings.filterwarnings("ignore", category=DeprecationWarning)
IDEAL = DeviceNoise().noiseless()


def _same_up_to_phase(U, V, atol=1e-9):
    k = np.argmax(np.abs(V))
    ph = U.flat[k] / V.flat[k]
    return abs(abs(ph) - 1) < atol and np.allclose(U, ph * V, atol=atol)


def _native_chain(n=3, steps=2):
    comp = TrotterCompiler(heisenberg_chain(n, 10.0, offsets_hz=[3, -2, 4][:n]), order=1)
    ex = NoisyExecutor(IDEAL)
    return ex.prepare(comp.evolution(0.03, steps)).circuit


# ------------------------------------------------------------- collision model
def test_collision_single_step_is_exact():
    sys = single_spin(5.0, T1=0.8, T2=0.3)
    oc, ex = OpenSystemCompiler(sys), NoisyExecutor(IDEAL, n_instances=1)
    obs = magnetization_paulis(sys)
    taus = np.array([0.0, 0.2, 0.8, 2.0])
    ir = ex.expectation_values([ex.prepare(oc.inversion_recovery(t, 1), routed=False) for t in taus], obs)
    np.testing.assert_allclose(ir["mz"], 1 - 2 * np.exp(-taus / 0.8), atol=1e-9)
    echo = ex.expectation_values([ex.prepare(oc.spin_echo(t, 1), routed=False) for t in taus], obs)
    np.testing.assert_allclose(-echo["my"], np.exp(-taus / 0.3), atol=1e-9)


def test_collision_converges_to_lindblad_with_mixed_centre():
    sys = water_gd_cluster(3, 0.5, hh_dipolar_hz=10.0, T1e=0.05, T2e=0.1)
    oc, ex = OpenSystemCompiler(sys), NoisyExecutor(IDEAL, n_instances=1)
    obs = magnetization_paulis(sys)
    t = 0.12
    ref = simulate_fid(sys, [t])
    errs = []
    for n in (8, 32):
        tot = {k: 0.0 for k in obs}
        for br, w in oc.branches():
            ev = ex.expectation_values([ex.prepare(oc.fid(t, n, br), routed=False)], obs)
            for k in obs:
                tot[k] += w * ev[k][0]
        errs.append(abs(tot["mx"] + 1j * tot["my"] - (ref.mx[0] + 1j * ref.my[0])))
    assert errs[1] < 0.01
    assert errs[0] / errs[1] == pytest.approx(4.0, rel=0.3)  # first-order (Lie) splitting


def test_native_mode_restrictions_and_delays():
    with pytest.raises(ValueError):
        OpenSystemCompiler(water_gd_cluster(3, 0.5), mode="native", T1q_assumed=1e-4)
    sys = single_spin(0.0, T1=2.0, T2=1.0)
    qc = OpenSystemCompiler(sys, mode="native", T1q_assumed=1e-4).inversion_recovery(4.0, 1)
    delays = [i.operation for i in qc.data if i.operation.name == "delay"]
    assert len(delays) == 1 and delays[0].duration == pytest.approx(4.0 * 1e-4 / 2.0)


# ------------------------------------------------------------------ scheduling
def test_xy4_refocuses_static_detuning():
    noise = replace(IDEAL, t1q=40e-9, t2q=500e-9)
    qc = QuantumCircuit(2)
    qc.sx(0)
    for _ in range(12):
        qc.x(1)  # q0 idles 480 ns (> 8 t1q, long enough for XY4) while q1 is busy
    qc.cx(0, 1)
    qc.cx(0, 1)
    det = np.array([150e3, 0.0])
    ref = DensityMatrix(QuantumCircuit(2).compose(qc))
    free, _ = schedule(qc, noise, detuning_hz=det)
    dd, _ = schedule(qc, noise, dd="xy4", detuning_hz=det)
    # sx leaves q0 along -Y; a detuning phase phi rotates it into X by sin(phi) ~ 0.43
    x0 = SparsePauliOp.from_sparse_list([("X", [0], 1.0)], 2)
    assert abs(DensityMatrix(free).expectation_value(x0) - ref.expectation_value(x0)) > 0.1
    assert DensityMatrix(dd).expectation_value(x0) == pytest.approx(ref.expectation_value(x0), abs=1e-9)
    assert dd.count_ops().get("y", 0) >= 2


def test_explicit_gate_noise_matches_aer_noise_model():
    from qiskit_aer import AerSimulator

    from spin_open.mitigation_bench.noise import build_noise_model

    noise = replace(EAGLE_LIKE, detuning_sigma_hz=0.0, zz_crosstalk_hz=0.0, zz_overrotation=0.0)
    qc = QuantumCircuit(2)
    qc.sx(0)
    qc.ecr(0, 1)
    qc.x(1)
    qc.ecr(1, 0)
    qc.sx(1)
    a, _ = schedule(qc, noise, gate_noise=True)
    b, _ = schedule(qc, noise, gate_noise=False)
    a.save_density_matrix()
    b.save_density_matrix()
    sim = AerSimulator(method="density_matrix")
    rho_a = sim.run(a).result().data()["density_matrix"]
    rho_b = AerSimulator(method="density_matrix", noise_model=build_noise_model(noise)).run(b).result().data()[
        "density_matrix"]
    assert np.allclose(np.asarray(rho_a), np.asarray(rho_b), atol=1e-10)


def test_xy4_refocuses_zz_with_static_neighbour_but_not_synchronous_dd():
    noise = replace(IDEAL, t1q=40e-9, t2q=500e-9, zz_crosstalk_hz=400e3)
    y0 = SparsePauliOp.from_sparse_list([("Y", [0], 1.0)], 3)
    edges = [(0, 1)]

    # (a) q1 parked in |1> by an explicit delay (never decoupled): ZZ acts as a static detuning on q0,
    # which XY4 on q0 refocuses exactly
    qc = QuantumCircuit(3)
    qc.sx(0)
    qc.x(1)
    qc.delay(960, 1, unit="ns")
    for _ in range(25):
        qc.x(2)
    ref = DensityMatrix(_without_delays(qc)).expectation_value(y0)
    free, _ = schedule(qc, noise, edges=edges)
    dd, _ = schedule(qc, noise, edges=edges, dd="xy4")
    assert abs(DensityMatrix(free).expectation_value(y0) - ref) > 0.3
    assert DensityMatrix(dd).expectation_value(y0) == pytest.approx(ref, abs=1e-9)

    # (b) both coupled qubits idle with identical synchronous XY4: Z0 Z1 commutes with X X and Y Y,
    # so the crosstalk is NOT refocused (the known failure mode of synchronous DD)
    qc = QuantumCircuit(3)
    qc.sx(0)
    qc.sx(1)
    for _ in range(25):
        qc.x(2)
    ref = DensityMatrix(qc).expectation_value(y0)
    dd, _ = schedule(qc, noise, edges=edges, dd="xy4")
    assert dd.count_ops().get("y", 0) == 4  # XY4 on q0 and on q1
    assert abs(DensityMatrix(dd).expectation_value(y0) - ref) > 0.3


def _without_delays(qc):
    out = qc.copy_empty_like()
    for inst in qc.data:
        if inst.operation.name != "delay":
            out.append(inst)
    return out


def test_schedule_duration_accounts_for_gate_times():
    noise = replace(IDEAL, t1q=40e-9, t2q=500e-9)
    qc = QuantumCircuit(2)
    qc.x(0)
    qc.ecr(0, 1)
    qc.rz(0.3, 1)
    _, T = schedule(qc, noise)
    assert T == pytest.approx(540e-9)


# ------------------------------------------------------------------ mitigation
def test_folding_preserves_unitary_and_scales_gate_count():
    qc = _native_chain()
    n2 = sum(1 for i in qc.data if i.operation.num_qubits == 2)
    f3 = fold_2q_gates(qc, 3.0)
    assert sum(1 for i in f3.data if i.operation.num_qubits == 2) == 3 * n2
    assert _same_up_to_phase(Operator(f3).data, Operator(qc).data)
    f2 = fold_2q_gates(qc, 2.0, np.random.default_rng(1))
    assert sum(1 for i in f2.data if i.operation.num_qubits == 2) == pytest.approx(2 * n2, abs=1)


def test_twirl_preserves_unitary():
    qc = _native_chain()
    assert _same_up_to_phase(Operator(twirl(qc, seed=5)).data, Operator(qc).data)


def test_extrapolation_factories():
    s = [1.0, 3.0, 5.0]
    assert extrapolate(s, [0.9 - 0.1 * x for x in s], "linear") == pytest.approx(0.9)
    assert extrapolate(s, [0.8 * np.exp(-0.2 * x) for x in s], "exp") == pytest.approx(0.8, rel=1e-6)
    assert extrapolate(s, [1 - 0.1 * x + 0.01 * x**2 for x in s], "richardson") == pytest.approx(1.0)


def test_zne_guard_rejects_unphysical_exp_fits():
    s = [1.0, 3.0, 5.0]
    # magnitude growing with noise: exp fit would blow up, guard falls back to linear
    assert extrapolate(s, [0.30, 0.35, 0.36], "exp", bound=1.0) == pytest.approx(
        extrapolate(s, [0.30, 0.35, 0.36], "linear"))
    # sign change across scales: not an exponential decay
    assert extrapolate(s, [0.05, -0.02, 0.01], "exp", bound=1.0) == pytest.approx(
        extrapolate(s, [0.05, -0.02, 0.01], "linear"))
    # steep but valid decay whose extrapolation exceeds the bound: linear, then clipped
    r = extrapolate(s, [0.9, 0.3, 0.1], "exp", bound=1.0)
    assert abs(r) <= 1.0
    assert extrapolate(s, [0.9, 0.3, 0.1], "richardson", bound=1.0) == 1.0


def test_readout_correction_is_exact_for_readout_only_noise():
    noise = replace(IDEAL, readout=0.04)
    sys = heisenberg_chain(2, 10.0, offsets_hz=[2, -3])
    comp = TrotterCompiler(sys)
    ex = NoisyExecutor(noise, n_instances=1)
    prep = [ex.prepare(comp.fid_circuit(0.02, 2))]
    obs = magnetization_paulis(sys)
    ref = trotter_fid(comp, 0.02, 2)
    raw = ex.expectation_values(prep, obs, MitigationConfig())
    ro = ex.expectation_values(prep, obs, MitigationConfig(readout=True))
    assert raw["mx"][0] == pytest.approx(0.92 * ref.mx[-1], abs=1e-9)
    assert ro["mx"][0] == pytest.approx(ref.mx[-1], abs=1e-9)


def test_zne_reduces_depolarising_error():
    noise = replace(IDEAL, p2=1e-2, readout=0.0)
    sys = heisenberg_chain(3, 10.0, offsets_hz=[-4, 2, 5])
    comp = TrotterCompiler(sys)
    ex = NoisyExecutor(noise, n_instances=1)
    prep = [ex.prepare(comp.fid_circuit(0.05, 5))]
    obs = magnetization_paulis(sys)
    ideal = trotter_fid(comp, 0.05, 5).transverse[-1]
    raw = ex.expectation_values(prep, obs, MitigationConfig())
    zne = ex.expectation_values(prep, obs, MitigationConfig(zne=True, extrapolation="exp"))
    e_raw = abs(raw["mx"][0] + 1j * raw["my"][0] - ideal)
    e_zne = abs(zne["mx"][0] + 1j * zne["my"][0] - ideal)
    assert e_zne < 0.25 * e_raw


def test_noise_model_presets_and_scaling():
    s = EAGLE_LIKE.scaled(1e-3)
    assert s.p2 == 1e-3 and s.p1 == pytest.approx(EAGLE_LIKE.p1 / 7)
    assert s.T1q == EAGLE_LIKE.T1q
    assert EAGLE_LIKE.noiseless().readout_factor == 1.0


def test_coherent_time_metric():
    t = np.arange(5) * 0.1
    ref = np.ones(5)
    # crossing interpolated between 0.2 (err 0.04) and 0.3 (err 0.06)
    assert coherent_time(t, ref + [0, 0.01, 0.04, 0.06, 0.01], ref) == pytest.approx(0.25)
    assert coherent_time(t, ref, ref) == pytest.approx(0.4)
    assert coherent_time(t, ref + 0.1, ref) == 0.0
