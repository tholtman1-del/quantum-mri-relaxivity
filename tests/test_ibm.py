import warnings

import numpy as np
import pytest

pytest.importorskip("qiskit_ibm_runtime")
pytest.importorskip("qiskit_aer")

from qiskit import QuantumCircuit  # noqa: E402
from qiskit.quantum_info import Operator, Pauli, Statevector, random_statevector  # noqa: E402

from spin_open.classical_solver import heisenberg_chain  # noqa: E402
from spin_open.ibm import (  # noqa: E402
    HW_STACKS,
    DeviceExecutor,
    FidExperiment,
    analyse,
    bit_means,
    decode,
    get_backend,
    replace_y,
    xy4_pass,
)
from spin_open.ibm.runner import _BASIS  # noqa: E402

warnings.filterwarnings("ignore", category=DeprecationWarning)


@pytest.fixture(scope="module")
def backend():
    return get_backend("fake_marrakesh")


def _same_up_to_phase(U, V, atol=1e-9):
    k = np.argmax(np.abs(V))
    ph = U.flat[k] / V.flat[k]
    return abs(abs(ph) - 1) < atol and np.allclose(U, ph * V, atol=atol)


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_basis_change_maps_axis_onto_z(axis):
    sv = random_statevector(2, seed=3)
    expected = sv.expectation_value(Pauli(axis.upper())).real
    rotated = sv.evolve(_BASIS[axis])
    p = rotated.probabilities()
    assert p[0] - p[1] == pytest.approx(expected, abs=1e-10)
    assert set(_BASIS[axis].count_ops()) <= {"rz", "sx", "x"}


def test_replace_y_is_exact():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.y(0)
    qc.cx(0, 1)
    qc.y(1)
    out = replace_y(qc)
    assert "y" not in out.count_ops()
    assert _same_up_to_phase(Operator(out).data, Operator(qc).data)


def test_xy4_padding_is_native_and_preserves_the_circuit(backend):
    qc = QuantumCircuit(4)
    qc.sx(0)
    qc.cx(0, 1)
    for k in range(4):  # 2q work on (1,2), (2,3) that cannot be consolidated, while q0 idles mid-circuit
        qc.cx(1, 2)
        qc.rz(0.3 + 0.1 * k, 2)
        qc.cx(2, 3)
        qc.rz(0.5 + 0.1 * k, 3)
    qc.cx(0, 1)
    ex = DeviceExecutor(backend)
    isa = ex.prepare([qc])[0].circuit
    dd = replace_y(xy4_pass(backend.target).run(isa))
    assert set(dd.count_ops()) <= set(backend.operation_names)
    assert dd.count_ops()["x"] >= isa.count_ops().get("x", 0) + 4  # at least one XY4 block
    active = {q for inst in isa.data for q in inst.qubits}
    assert all(inst.qubits[0] in active for inst in dd.data if inst.operation.name == "delay")
    pos = {q: k for k, q in enumerate(sorted(active, key=lambda q: isa.find_bit(q).index))}

    def restrict(circ):  # scheduling drops the transpile layout, so restrict by the active device qubits
        out = QuantumCircuit(len(pos))
        for inst in circ.data:
            if inst.operation.name not in ("delay", "barrier"):
                out.append(inst.operation, [pos[q] for q in inst.qubits])
        return out

    assert _same_up_to_phase(Operator(restrict(dd)).data, Operator(restrict(isa)).data)


def _small_experiment():
    return FidExperiment("chain2", dt=0.01, ks=(0, 3), system=heisenberg_chain(2, 10.0, offsets_hz=[3, -2]))


def test_decode_inverts_readout_errors_exactly(backend):
    """Synthetic bit means from the ideal state with asymmetric readout errors -> RO recovers it exactly."""
    exp = _small_experiment()
    ex = DeviceExecutor(backend, shots=400, n_twirls=2)
    prep = ex.prepare(exp.circuits())
    plan = ex.build(prep, exp.observables(), HW_STACKS)
    logical = exp.circuits()
    e0 = {p: 0.02 + 0.01 * k for k, p in enumerate(plan.meta["cal_qubits"])}
    e1 = {p: 0.05 - 0.01 * k for k, p in enumerate(plan.meta["cal_qubits"])}
    means = []
    for e in plan.meta["entries"]:
        if "cal" in e:
            means.append([e0[p] if e["cal"] == 0 else 1 - e1[p] for p in plan.meta["cal_qubits"]])
            continue
        sv = Statevector(logical[e["c"]])
        layout = plan.meta["layouts"][e["c"]]
        row = []
        for v in range(sv.num_qubits):
            z = sv.expectation_value(Pauli(e["axis"].upper()), [v]).real
            p1 = (1 - z) / 2
            p = layout[v]
            row.append(e0[p] * (1 - p1) + (1 - e1[p]) * p1)
        means.append(row)
    dec = decode(plan.meta, means)
    ideal = {name: np.array([sum(c * Statevector(lc).expectation_value(Pauli(ax.upper()), [q]).real
                                 for ax, q, c in terms) for lc in logical])
             for name, terms in exp.observables().items()}
    for name in ideal:
        assert dec["RO"][name] == pytest.approx(ideal[name], abs=1e-12)
        # flat in scale; Mitiq's exponential fit is accurate to ~1e-6 on exactly flat data
        assert dec["RO+TW+DD+ZNE"][name] == pytest.approx(ideal[name], abs=1e-5)
        assert not np.allclose(dec["raw"][name], ideal[name], atol=1e-3)


def test_end_to_end_on_fake_backend(backend):
    exp = _small_experiment()
    ex = DeviceExecutor(backend, shots=4000, n_twirls=2)
    plan = ex.build(ex.prepare(exp.circuits()), exp.observables(), {k: HW_STACKS[k] for k in ("raw", "RO")})
    assert plan.summary()["circuits"] == 2 * 2 * 2 + 4  # ks x axes x twirl repeats + calibration
    a = analyse(exp, decode(plan.meta, bit_means(ex.submit(plan).result())))
    # shallow circuits on a ~1e-3-error device: within a few % of the noiseless circuit
    for name in ("raw", "RO"):
        assert max(a["stacks"][name]["err_vs_noiseless"]) < 0.08
    assert a["stacks"]["RO"]["err_vs_noiseless"][0] < 0.04


def test_cli_plan_does_not_submit(backend, capsys):
    from spin_open.cli import main

    main(["hw", "plan", "--backend", "fake_marrakesh", "--ks", "0,1", "--twirls", "2", "--stacks", "raw"])
    out = capsys.readouterr().out
    assert "circuits: 12" in out and "estimated_qpu_seconds" in out


def test_counts_to_bit_means_uses_little_endian_bit_order():
    from spin_open.ibm import means_from_counts

    # bit 0 is the last character: "001" means virtual qubit 0 read 1
    assert means_from_counts([{"001": 3, "100": 1}]) == [[0.75, 0.0, 0.25]]


def test_bootstrap_reports_shot_noise_and_is_reproducible(backend):
    from spin_open.ibm import bit_counts, bootstrap

    exp = _small_experiment()
    ex = DeviceExecutor(backend, shots=2000, n_twirls=2)
    plan = ex.build(ex.prepare(exp.circuits()), exp.observables(), {k: HW_STACKS[k] for k in ("raw", "RO")})
    counts = bit_counts(ex.submit(plan).result())
    b1 = bootstrap(exp, plan.meta, counts, n_boot=30, seed=1)
    b2 = bootstrap(exp, plan.meta, counts, n_boot=30, seed=1)
    assert b1 == b2
    s = b1["stacks"]["RO"]
    # M_x of 2 qubits from 2000 shots: binomial std ~ sqrt(1 - <X>^2) / sqrt(2 * 2000) <= 0.016
    assert 0 < max(np.asarray(s["mplus_std"])[:, 0]) < 0.03
    assert s["t_max_J_p16"] <= s["t_max_J_p84"] and s["t_max_J_std"] >= 0  # t_max is skewed: no mean check


def test_relaxivity_experiment_measures_only_needed_bases_and_recovers_truth(backend):
    from spin_open.ibm import RelaxivityExperiment

    exp = RelaxivityExperiment((0.0, 0.5, 1.0), n_points=5)
    ex = DeviceExecutor(backend, shots=2000, n_twirls=2)
    plan = ex.build(ex.prepare(exp.circuits()), exp.observables(), {"RO": HW_STACKS["RO"]},
                    exp.circuit_observables())
    axes = {(e["c"] % exp.block < exp.n_points, e["axis"]) for e in plan.meta["entries"] if "c" in e}
    assert axes == {(True, "z"), (False, "y")}  # IR measures Z only, echoes Y only
    a = exp.analyse(decode(plan.meta, bit_means(ex.submit(plan).result())))
    s = a["stacks"]["RO"]
    assert abs(s["r1_err_pct"]) < 15 and abs(s["r2_err_pct"]) < 15  # shallow circuits, ~1e-3 device errors


def test_estimator_engine_runs_offline(backend):
    from spin_open.ibm import estimator_options, estimator_pubs, estimator_values, submit_estimator

    exp = _small_experiment()
    prep = DeviceExecutor(backend).prepare(exp.circuits())
    pubs = estimator_pubs(prep, exp.observables(), backend.num_qubits)
    evs, stds = estimator_values(submit_estimator(backend, pubs, estimator_options(4000, 2)).result(), ["mx", "my"])
    a = exp.analyse({"IBM": {k: np.asarray(v) for k, v in evs.items()}})
    assert a["stacks"]["IBM"]["max_err"] < 0.1 and all(s > 0 for s in stds["mx"])
