import numpy as np
import pytest

pytest.importorskip("qiskit")

from qiskit import QuantumCircuit  # noqa: E402
from qiskit.quantum_info import Operator, SparsePauliOp  # noqa: E402
from scipy.linalg import expm  # noqa: E402

from spin_open.classical_solver import SpinSystem, heisenberg_chain, lactate, water_gd_cluster  # noqa: E402
from spin_open.quantum_circuits import (  # noqa: E402
    PairTerm,
    TrotterCompiler,
    append_pair_evolution,
    cheapest_within,
    edge_coloring,
    exact_fid,
    initial_branches,
    pareto_front,
    pauli_hamiltonian,
    reverse_qubit_order,
    route,
    trotter_curve,
    trotter_fid,
    trotter_sweep,
)


def _equal_up_to_phase(U, V, atol=1e-9):
    k = np.argmax(np.abs(V))
    ph = U.flat[k] / V.flat[k]
    return abs(abs(ph) - 1) < atol and np.allclose(U, ph * V, atol=atol)


def _random_system(n, seed=0):
    rng = np.random.default_rng(seed)
    J, D = rng.uniform(-8, 8, (n, n)), rng.uniform(-20, 20, (n, n))
    species = tuple("e" if i == 0 else "1H" for i in range(n))
    return SpinSystem(rng.uniform(-60, 60, n), J + J.T, D + D.T, np.inf, np.inf, species)


def test_pauli_map_matches_classical_hamiltonian():
    sys = _random_system(4)
    op = pauli_hamiltonian(sys).to_sparse_pauli_op().to_matrix()
    H = sys.hamiltonian().toarray()
    np.testing.assert_allclose(op - np.trace(op) / 16 * np.eye(16),
                               reverse_qubit_order(H) - np.trace(H) / 16 * np.eye(16), atol=1e-10)


@pytest.mark.parametrize("coeffs", [(0.3, -1.1, 0.7), (1.0, 1.0, 1.0), (0.4, 0.4, -0.8), (0.0, 0.0, 0.9)])
def test_pair_gate_is_exact(coeffs):
    xx, yy, zz = coeffs
    qc = QuantumCircuit(2)
    append_pair_evolution(qc, PairTerm(0, 1, xx, yy, zz), dt=0.83)
    H = SparsePauliOp.from_list([("XX", xx), ("YY", yy), ("ZZ", zz)]).to_matrix()
    assert _equal_up_to_phase(Operator(qc).data, expm(-1j * 0.83 * H))
    assert qc.count_ops().get("cx", 0) == (2 if xx == yy == 0 else 3)


def test_edge_coloring_layers_are_disjoint_and_complete():
    ham = pauli_hamiltonian(_random_system(6, seed=3))
    layers = edge_coloring(ham.pairs)
    assert sum(len(layer) for layer in layers) == len(ham.pairs) == 15
    for layer in layers:
        qubits = [q for p in layer for q in (p.i, p.j)]
        assert len(qubits) == len(set(qubits))
    assert len(layers) <= 2 * 5 - 1


@pytest.mark.parametrize("order", [1, 2])
def test_merged_evolution_equals_repeated_steps(order):
    comp = TrotterCompiler(_random_system(4, seed=1), order=order)
    t, n = 0.05, 3
    U = Operator(comp.evolution(t, n)).data
    S = Operator(comp.step(t / n)).data
    assert _equal_up_to_phase(U, np.linalg.matrix_power(S, n))


def test_cx_count_second_order_merging():
    comp = TrotterCompiler(_random_system(4, seed=1), order=2)
    per = [b.cx_cost for b in comp.blocks]
    # outer block once per step (+1 at the end), middle once, the rest twice
    expected = lambda n: n * (2 * sum(per) - per[0] - per[-1]) + per[0]  # noqa: E731
    for n in (1, 2, 5):
        assert comp.cx_count(n) == expected(n)


def test_commuting_cluster_matches_classical_engine_exactly():
    # Default water cluster: offsets + heteronuclear ZZ only -> all terms commute, one step is exact.
    # Exercises qubit ordering, pulse convention and mixed-centre branch averaging at once.
    sys = water_gd_cluster(4, 0.5)
    assert len(initial_branches(sys)) == 2
    comp = TrotterCompiler(sys, order=1)
    ref = exact_fid(sys, [0.0, 0.07])
    tr = trotter_fid(comp, 0.07, 1)
    np.testing.assert_allclose(tr.mx, ref.mx, atol=1e-10)
    np.testing.assert_allclose(tr.my, ref.my, atol=1e-10)
    np.testing.assert_allclose(tr.mz, ref.mz, atol=1e-10)


@pytest.mark.parametrize("order,expected_ratio", [(1, 2.0), (2, 4.0)])
def test_trotter_error_scaling(order, expected_ratio):
    sys = heisenberg_chain(4, J_hz=10.0, offsets_hz=[-15, 5, 20, -10])
    comp = TrotterCompiler(sys, order=order)
    ref = exact_fid(sys, np.linspace(0, 0.05, 65))
    errs = []
    for n in (16, 32, 64):
        tr = trotter_fid(comp, 0.05, n)
        errs.append(np.max(np.abs(tr.transverse - ref.transverse[:: 64 // n])))
    ratio = errs[1] / errs[2]
    assert ratio == pytest.approx(expected_ratio, rel=0.15)
    assert errs[-1] < (5e-3 if order == 1 else 3e-4)


def test_secular_truncation_makes_lactate_commuting():
    sys = lactate().with_updates(T1=np.inf, T2=np.inf)
    ham = pauli_hamiltonian(sys, secular_ratio=10.0)
    assert len(ham.truncated) == 3 and all(p.zz_only for p in ham.pairs)
    comp = TrotterCompiler(sys, order=1, secular_ratio=10.0)
    tr = trotter_fid(comp, 0.1, 1)
    ref = exact_fid(sys, [0.0, 0.1])
    # weak-coupling error is O(J / dnu) ~ 2 %
    assert np.max(np.abs(tr.transverse - ref.transverse)) < 0.05


def test_routing_chain_needs_no_swaps():
    comp = TrotterCompiler(heisenberg_chain(5, 10.0, offsets_hz=[1, 2, 3, 4, 5]), order=1)
    qc = comp.evolution(0.1, 2)
    _, m = route(qc, "eagle", seeds=(0, 1))
    assert m.n_2q <= comp.cx_count(2)


def test_routing_all_to_all_costs_swaps():
    sys = water_gd_cluster(5, 0.5, hh_dipolar_hz=10.0, include_center=False)
    comp = TrotterCompiler(sys, order=1)
    _, m = route(comp.evolution(0.1, 1), "heron", seeds=(0,))
    assert m.n_2q > comp.cx_count(1) * 0.9  # K5 is not embeddable in heavy-hex: routing overhead


def test_sweep_and_pareto():
    sys = heisenberg_chain(3, J_hz=10.0, offsets_hz=[-10, 0, 10])
    rows, _ = trotter_sweep(sys, 0.05, steps=(1, 2, 4), route_family="eagle", seeds=(0,))
    assert len(rows) == 6
    front = pareto_front(rows)
    assert front and all(front[k].nrmse > front[k + 1].nrmse for k in range(len(front) - 1))
    best = cheapest_within(rows, 0.05)
    assert best is None or best.nrmse <= 0.05


def test_parametric_circuit_binds_to_numeric_circuit():
    comp = TrotterCompiler(_random_system(3, seed=4), order=2)
    circ, t = comp.parametric_evolution(3)
    bound = circ.assign_parameters({t: 0.07})
    assert _equal_up_to_phase(Operator(bound).data, Operator(comp.evolution(0.07, 3)).data)


def test_structural_cost_ignores_special_angles():
    # At t = 1/J the lactate pair gates are identities; the parametric cost must not see that.
    comp = TrotterCompiler(lactate(), order=1)
    circ, _ = comp.parametric_evolution(1)
    _, m = route(circ, "eagle", seeds=(0,))
    assert m.n_2q == comp.cx_count(1) == 9


def test_fixed_depth_curve_matches_fixed_dt_at_final_time():
    sys = heisenberg_chain(3, J_hz=10.0, offsets_hz=[-10, 0, 10])
    comp = TrotterCompiler(sys, order=2)
    a = trotter_curve(comp, [0.0, 0.05], 8)
    b = trotter_fid(comp, 0.05, 8)
    np.testing.assert_allclose([a.mx[-1], a.my[-1]], [b.mx[-1], b.my[-1]], atol=1e-12)


def test_dense_and_statevector_paths_agree():
    comp = TrotterCompiler(water_gd_cluster(4, 0.5, hh_dipolar_hz=10.0), order=2)
    times = [0.0, 0.03, 0.08]
    a = trotter_curve(comp, times, 5)
    b = trotter_curve(comp, times, 5, dense_max_qubits=0)
    np.testing.assert_allclose(a.to_array(), b.to_array(), atol=1e-10)
