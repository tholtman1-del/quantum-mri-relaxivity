"""Phase 3 benchmarks: coherent-time extension, threshold atlas, relaxivity estimation under noise."""

from __future__ import annotations

import numpy as np

from ..classical_solver.analysis import fit_inversion_recovery, fit_t2_echo, linear_relaxivity
from ..classical_solver.hamiltonian import SpinSystem
from ..quantum_circuits.benchmark import exact_fid, trotter_fid
from ..quantum_circuits.pauli_map import coupling_scale_hz
from ..quantum_circuits.trotter import TrotterCompiler, initial_branches
from .executor import MitigationConfig, NoisyExecutor
from .noise import DeviceNoise
from .relaxation import OpenSystemCompiler, magnetization_paulis

THRESHOLD = 0.05


def coherent_time(t, estimate, reference, threshold: float = THRESHOLD) -> float:
    """Time at which the pointwise error ``|M+_est - M+_ref|`` first crosses ``threshold``.

    The crossing is linearly interpolated between the last grid point below the
    threshold and the first one above it, so ``t_max`` is resolved below the
    grid spacing. Returns ``t[-1]`` if the threshold is never exceeded and ``0``
    if it is exceeded at the first point.
    """
    t = np.asarray(t, float)
    err = np.abs(np.asarray(estimate) - np.asarray(reference))
    bad = np.flatnonzero(err > threshold)
    if bad.size == 0:
        return float(t[-1])
    b = bad[0]
    if b == 0:
        return 0.0
    e0, e1 = err[b - 1], err[b]
    return float(t[b - 1] + (threshold - e0) / (e1 - e0) * (t[b] - t[b - 1]))


def last_step_within(t_max: float, dt: float) -> int:
    """Index of the last fixed-dt grid point at or before ``t_max`` (for gate counts at ``t_max``)."""
    return int(np.floor(t_max / dt + 1e-9))


def _weighted(executor, prepared_by_branch, observables, config):
    total = None
    for prepared, w in prepared_by_branch:
        ev = executor.expectation_values(prepared, observables, config)
        total = {k: w * v for k, v in ev.items()} if total is None else {k: total[k] + w * v for k, v in ev.items()}
    return total


def prepare_fixed_dt_fid(executor: NoisyExecutor, system: SpinSystem, dt: float, k_max: int, order: int = 1):
    """FID circuits at ``t_k = k dt`` with ``k`` Trotter steps (depth grows with t), routed once per branch."""
    comp = TrotterCompiler(system, order=order)
    out = []
    for branch, w in initial_branches(system):
        circs = [comp.fid_circuit(k * dt, max(k, 1), branch) for k in range(k_max + 1)]
        out.append(([executor.prepare(c) for c in circs], w))
    return comp, out


def coherence_benchmark(system: SpinSystem, dt: float, k_max: int, noise: DeviceNoise, stacks: dict,
                        order: int = 1, family: str = "eagle", n_instances: int = 8, executor=None) -> dict:
    """Max coherent simulation time for each mitigation stack.

    ``t_max`` (primary, G4): last time before ``|M+_noisy - M+_noiseless circuit|`` first exceeds 5 %,
    i.e. the hardware-noise-limited window that mitigation is meant to extend.
    ``t_max_vs_exact``: same against the exact dynamics (includes Trotter error);
    ``t_max_trotter_only`` is the Trotter-error limit of the noiseless circuit.
    """
    ex = executor or NoisyExecutor(noise, family=family, n_instances=n_instances)
    comp, prepared = prepare_fixed_dt_fid(ex, system, dt, k_max, order)
    t = np.arange(k_max + 1) * dt
    ref = exact_fid(system, t)
    noiseless = trotter_fid(comp, k_max * dt, k_max)
    obs = magnetization_paulis(system)
    scale = coupling_scale_hz(system)
    out = {
        "t": t, "tJ": t * scale, "exact": ref.transverse, "trotter_noiseless": noiseless.transverse,
        "n_2q": np.array([p.n_2q for p in prepared[0][0]]), "noise": noise, "curves": {}, "t_max": {},
        "t_max_J": {}, "t_max_vs_exact": {},
        "t_max_trotter_only": coherent_time(t, noiseless.transverse, ref.transverse),
    }
    for name, cfg in stacks.items():
        ev = _weighted(ex, prepared, obs, cfg)
        est = ev["mx"] + 1j * ev["my"]
        out["curves"][name] = est
        out["t_max"][name] = coherent_time(t, est, noiseless.transverse)
        out["t_max_J"][name] = out["t_max"][name] * scale
        out["t_max_vs_exact"][name] = coherent_time(t, est, ref.transverse)
    return out


def threshold_atlas(system: SpinSystem, dt: float, k_max: int, base_noise: DeviceNoise, p2_values,
                    stacks: dict, order: int = 1, family: str = "eagle", n_instances: int = 8) -> list[dict]:
    """``t_max * J`` versus two-qubit error rate (other gate errors scaled alike) per stack."""
    rows = []
    for p2 in p2_values:
        res = coherence_benchmark(system, dt, k_max, base_noise.scaled(p2), stacks, order, family, n_instances)
        k_of = {name: last_step_within(tm, dt) for name, tm in res["t_max"].items()}
        for name in stacks:
            rows.append({"p2": p2, "stack": name, "t_max_J": res["t_max_J"][name],
                         "n_2q_at_t_max": int(res["n_2q"][k_of[name]]),
                         "t_max_J_trotter_limit": res["t_max_trotter_only"] * coupling_scale_hz(system)})
    return rows


# ------------------------------------------------------------------ relaxivity
def relaxivity_under_noise(
    builder,
    concentrations,
    noise: DeviceNoise,
    stacks: dict,
    paradigm: str = "collision",
    scheme: str = "fixed_depth",
    n_points: int = 10,
    steps_per_T1: int = 2,
    T1q_assumed: float | None = None,
    family: str = "eagle",
    n_instances: int = 8,
    measure_t2: bool = True,
) -> dict:
    """Estimate r1 (and r2 in the collision paradigm) from noisy IR / echo circuits.

    ``scheme="fixed_depth"``: one collision step per relaxation interval (exact
    channel), so every circuit of a series has the same structure and noise.
    ``scheme="fixed_dt"``: ``steps_per_T1`` collisions per nominal T1, so deeper
    circuits for longer delays and noise accumulates with tau.
    Native paradigm: delays from ``T1q_assumed``; reports the raw slope and the
    slope after calibrating with the known ``[C] = 0`` relaxation rate.
    """
    ex = NoisyExecutor(noise, family=family, n_instances=n_instances)
    conc = np.asarray(concentrations, float)
    res = {"concentration_mM": conc, "paradigm": paradigm, "scheme": scheme, "stacks": {}}
    R1_true = R2_true = None
    plans = []
    for c in conc:
        sysm = builder(float(c))
        h = sysm.indices("1H")
        T1n, T2n = float(sysm.T1[h][0]), float(sysm.T2[h][0])
        oc = OpenSystemCompiler(sysm, mode=paradigm, T1q_assumed=T1q_assumed)
        taus = np.linspace(0, 4 * T1n, n_points)
        tes = np.linspace(0, 2 * T2n, n_points)

        def nsteps(tau, T=T1n):
            return 1 if scheme == "fixed_depth" else max(1, int(np.ceil(steps_per_T1 * tau / T)))

        ir = [ex.prepare(oc.inversion_recovery(tau, nsteps(tau))) for tau in taus]
        echo = ([ex.prepare(oc.spin_echo(te, nsteps(te / 2))) for te in tes]
                if (measure_t2 and paradigm == "collision") else None)
        plans.append((sysm, taus, tes, ir, echo, T1n, T2n))
    R1_true = np.array([1 / p[5] for p in plans])
    R2_true = np.array([1 / p[6] for p in plans])
    res["r1_true"] = linear_relaxivity(conc, R1_true).slope
    res["r2_true"] = linear_relaxivity(conc, R2_true).slope
    res["n_2q_ir"] = max(p.n_2q for p in plans[-1][3])
    for name, cfg in stacks.items():
        R1, R2 = [], []
        for sysm, taus, tes, ir, echo, _, _ in plans:
            obs = magnetization_paulis(sysm)
            mz = ex.expectation_values(ir, obs, cfg)["mz"]
            R1.append(1 / fit_inversion_recovery(taus, mz)["T1"])
            if echo is not None:
                amp = -ex.expectation_values(echo, obs, cfg)["my"]
                R2.append(1 / fit_t2_echo(tes, amp)["T"])
        R1 = np.array(R1)
        entry = {"R1": R1, "r1": linear_relaxivity(conc, R1)}
        if paradigm == "native":
            # phantom calibration: rescale by the known reference rate at [C] = 0
            k0 = int(np.argmin(np.abs(conc)))
            cal = R1_true[k0] / R1[k0]
            entry["r1_calibrated"] = linear_relaxivity(conc, R1 * cal)
            entry["calibration_factor"] = float(cal)
        if R2:
            entry["R2"] = np.array(R2)
            entry["r2"] = linear_relaxivity(conc, np.array(R2))
        res["stacks"][name] = entry
    res["n_circuits_run"] = ex.n_circuits_run
    return res


def default_stacks(extrapolation: str = "exp") -> dict:
    return {
        "raw": MitigationConfig(label="raw"),
        "RO": MitigationConfig(readout=True, label="RO"),
        "RO+TW": MitigationConfig(readout=True, twirl=True, label="RO+TW"),
        "RO+TW+DD": MitigationConfig(readout=True, twirl=True, dd=True, label="RO+TW+DD"),
        "RO+TW+DD+ZNE": MitigationConfig(readout=True, twirl=True, dd=True, zne=True,
                                         extrapolation=extrapolation, label="RO+TW+DD+ZNE"),
    }
