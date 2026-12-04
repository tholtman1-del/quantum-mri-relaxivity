"""Noiseless Trotter-error benchmarks against the exact classical engine (Phase 2).

Trotterised FIDs are simulated by evolving statevectors (one per initial
branch, see :func:`initial_branches`) step by step; the reference is the
Phase 1 Lindblad engine with relaxation switched off (exact unitary dynamics,
mixed initial states handled natively), so the two layers validate each other.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from qiskit.quantum_info import Operator, SparsePauliOp, Statevector

from ..classical_solver.analysis import normalized_rmse
from ..classical_solver.hamiltonian import SpinSystem
from ..classical_solver.sequences import MagnetizationCurve, simulate_fid
from .hardware import route
from .pauli_map import coupling_scale_hz
from .trotter import TrotterCompiler, initial_branches


def unitary_version(system: SpinSystem) -> SpinSystem:
    """Same Hamiltonian and initial state, no relaxation."""
    return system.with_updates(T1=np.inf, T2=np.inf)


def exact_fid(system: SpinSystem, times, species: str = "1H") -> MagnetizationCurve:
    return simulate_fid(unitary_version(system), times, species=species)


def _magnetization_ops(system: SpinSystem, species: str):
    idx = system.indices(species)
    m0 = float(np.mean(system.polarization[idx]))
    norm = 1.0 / (len(idx) * m0)  # 2 I = sigma
    mk = lambda lab: SparsePauliOp.from_sparse_list([(lab, [q], norm) for q in idx], num_qubits=system.n)  # noqa: E731
    return mk("X"), mk("Y"), mk("Z")


def trotter_fid(compiler: TrotterCompiler, t_final: float, n_steps: int, species: str = "1H") -> MagnetizationCurve:
    """Noiseless Trotterised FID sampled after every step (statevector, branch-averaged)."""
    system = compiler.system
    dt = t_final / n_steps
    step = compiler.step(dt)
    ox, oy, oz = _magnetization_ops(system, species)
    mx, my, mz = (np.zeros(n_steps + 1) for _ in range(3))
    for branch, w in initial_branches(system):
        sv = Statevector(compiler.excitation(branch, species))
        for k in range(n_steps + 1):
            if k:
                sv = sv.evolve(step)
            mx[k] += w * sv.expectation_value(ox).real
            my[k] += w * sv.expectation_value(oy).real
            mz[k] += w * sv.expectation_value(oz).real
    t = np.linspace(0, t_final, n_steps + 1)
    return MagnetizationCurve("trotter_fid", t, mx, my, mz, {"order": compiler.order, "n_steps": n_steps})


def trotter_curve(
    compiler: TrotterCompiler, times, n_steps: int, species: str = "1H", dense_max_qubits: int = 8
) -> MagnetizationCurve:
    """Fixed-depth scheme: each time ``t`` is its own circuit of ``n_steps`` steps of size ``t / n_steps``.

    This is how Trotter FIDs are run on hardware: every point of the curve has the
    same gate structure (bind ``t`` into one parametric circuit).
    """
    system = compiler.system
    times = np.asarray(times, dtype=float)
    ox, oy, oz = _magnetization_ops(system, species)
    mx, my, mz = (np.zeros(times.size) for _ in range(3))
    dense = system.n <= dense_max_qubits
    branches = initial_branches(system)
    preps = [(Statevector(compiler.excitation(b, species)), w) for b, w in branches]
    for m, t in enumerate(times):
        if t > 0 and dense:  # small registers: U_step^n by repeated squaring
            un = np.linalg.matrix_power(Operator(compiler.step(t / n_steps)).data, n_steps)
        for prep, w in preps:
            sv = prep
            if t > 0:
                if dense:
                    sv = Statevector(un @ prep.data)
                else:
                    step = compiler.step(t / n_steps)
                    for _ in range(n_steps):
                        sv = sv.evolve(step)
            mx[m] += w * sv.expectation_value(ox).real
            my[m] += w * sv.expectation_value(oy).real
            mz[m] += w * sv.expectation_value(oz).real
    return MagnetizationCurve("trotter_curve", times, mx, my, mz, {"order": compiler.order, "n_steps": n_steps})


@dataclass
class TrotterPoint:
    system: str
    order: int
    n_steps: int
    dt: float  # largest step size (at t_final)
    t_final: float
    scheme: str
    t_J: float  # t_final * coupling scale (dimensionless)
    cutoff: float
    secular_ratio: float | None
    n_pairs: int
    max_abs_error: float  # max_t |M+_trotter - M+_exact|
    nrmse: float  # normalised RMSE over (Mx, My)
    logical_cx: int
    routed_2q: int | None = None
    routed_depth: int | None = None
    routed_depth_2q: int | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def trotter_sweep(
    system: SpinSystem,
    t_final: float,
    steps=(1, 2, 4, 8, 16, 32, 64),
    orders=(1, 2),
    variants=({"cutoff": 0.0, "secular_ratio": None},),
    scheme: str = "fixed_depth",
    n_samples: int = 16,
    route_family: str | None = "eagle",
    route_max_steps: int = 1024,
    seeds=(0, 1, 2),
    species: str = "1H",
    label: str | None = None,
    verbose: bool = False,
) -> tuple[list[TrotterPoint], MagnetizationCurve]:
    """Trotter error and gate cost for every (variant, order, n_steps).

    ``scheme="fixed_depth"`` (default): the FID is sampled at ``n_samples`` equally
    spaced times, each simulated with ``n_steps`` steps; error is over that curve.
    ``scheme="fixed_dt"``: one step size ``t_final / n_steps``, sampled after every
    step; ``steps`` must divide ``max(steps)``.

    Gate cost: the parametric (symbolic-``t``) evolution circuit routed onto
    heavy-hex in the native basis, best of ``seeds`` -> structural two-qubit count.
    """
    steps = sorted(steps)
    if scheme == "fixed_depth":
        times = np.linspace(0, t_final, n_samples + 1)
        ref = exact_fid(system, times, species)
    elif scheme == "fixed_dt":
        n_ref = steps[-1]
        if any(n_ref % s for s in steps):
            raise ValueError("every entry of steps must divide max(steps)")
        ref = exact_fid(system, np.linspace(0, t_final, n_ref + 1), species)
    else:
        raise ValueError(f"unknown scheme {scheme!r}")
    scale = coupling_scale_hz(system)
    rows = []
    for var in variants:
        for order in orders:
            comp = TrotterCompiler(system, order=order, **var)
            for s in steps:
                if scheme == "fixed_depth":
                    tr = trotter_curve(comp, times, s, species)
                    ref_mx, ref_my, ref_tr = ref.mx, ref.my, ref.transverse
                else:
                    tr = trotter_fid(comp, t_final, s, species)
                    stride = steps[-1] // s
                    ref_mx, ref_my, ref_tr = ref.mx[::stride], ref.my[::stride], ref.transverse[::stride]
                err = float(np.max(np.abs(tr.transverse - ref_tr)))
                nr = normalized_rmse(np.concatenate([ref_mx, ref_my]), np.concatenate([tr.mx, tr.my]))
                pt = TrotterPoint(
                    system=label or system.name, order=order, n_steps=s, dt=t_final / s, t_final=t_final,
                    scheme=scheme, t_J=t_final * scale, cutoff=var.get("cutoff", 0.0),
                    secular_ratio=var.get("secular_ratio"), n_pairs=len(comp.ham.pairs),
                    max_abs_error=err, nrmse=nr, logical_cx=comp.cx_count(s),
                )
                if route_family and s <= route_max_steps:
                    circ, _ = comp.parametric_evolution(s)
                    _, m = route(circ, route_family, seeds=seeds)
                    pt.routed_2q, pt.routed_depth, pt.routed_depth_2q = m.n_2q, m.depth, m.depth_2q
                rows.append(pt)
                if verbose:
                    print(f"  {pt.system} var={var} order={order} n={s:4d} err={err:.2e} nrmse={nr:.2e} "
                          f"cx={pt.logical_cx} routed2q={pt.routed_2q}", flush=True)
    return rows, ref


def pareto_front(points, cost=lambda p: p.routed_2q, error=lambda p: p.nrmse) -> list:
    """Non-dominated points (minimise both cost and error), sorted by cost."""
    pts = [p for p in points if cost(p) is not None]
    pts.sort(key=lambda p: (cost(p), error(p)))
    front, best = [], np.inf
    for p in pts:
        if error(p) < best:
            front.append(p)
            best = error(p)
    return front


def cheapest_within(points, threshold: float = 0.05, cost=lambda p: p.routed_2q, error=lambda p: p.nrmse):
    """Lowest-cost point with ``error <= threshold`` (the spec's 5 % NRMSE target), or None."""
    ok = [p for p in points if cost(p) is not None and error(p) <= threshold]
    return min(ok, key=cost) if ok else None
