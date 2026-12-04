"""Hardware experiments, run through :mod:`spin_open.ibm.runner`.

* :class:`FidExperiment`: Trotterised FID of a spin model; error against the noiseless circuit, t_max.
* :class:`RelaxivityExperiment`: water-proton inversion recovery and spin echoes under the collision-model
  relaxation of Phase 3; fitted R1(C), R2(C) and relaxivities r1, r2 against the known truth.

A run is stored as one JSON file holding the experiment definition, the plan
metadata, the job id and, once available, the measured counts. Analysis is a
pure function of that file.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..classical_solver import (
    fit_inversion_recovery,
    fit_t2_echo,
    heisenberg_chain,
    lactate,
    linear_relaxivity,
    water_gd_cluster,
)
from ..mitigation_bench.bench import coherent_time
from ..mitigation_bench.relaxation import OpenSystemCompiler, magnetization_paulis
from ..quantum_circuits import TrotterCompiler, coupling_scale_hz, exact_fid, initial_branches, trotter_fid

MODELS = {
    "chain4": lambda: heisenberg_chain(4, 10.0, offsets_hz=[-4, 2, 5, -3]),
    "chain6": lambda: heisenberg_chain(6, 10.0, offsets_hz=[-4, 2, 5, -3, 1, -2]),
    "chain8": lambda: heisenberg_chain(8, 10.0, offsets_hz=[-4, 2, 5, -3, 1, -2, 3, -1]),
    "lactate": lactate,
}

DEFAULT_KS = (0, 1, 2, 3, 4, 6, 8, 10, 12, 15, 20)


def build_model(name: str):
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    return MODELS[name]()


@dataclass
class FidExperiment:
    """FID at ``t_k = k dt`` with ``k`` first/second-order Trotter steps (``k = 0`` uses one zero-time step)."""

    kind = "fid"
    model: str = "chain4"
    dt: float = 0.01
    ks: tuple[int, ...] = DEFAULT_KS
    order: int = 1
    system: object = field(default=None, repr=False)

    def __post_init__(self):
        self.ks = tuple(int(k) for k in self.ks)
        if self.system is None:
            self.system = build_model(self.model)
        self.comp = TrotterCompiler(self.system, order=self.order)
        self.branches = initial_branches(self.system)

    @property
    def t(self) -> np.ndarray:
        return np.asarray(self.ks) * self.dt

    @property
    def scale_hz(self) -> float:
        return coupling_scale_hz(self.system)

    @property
    def name(self) -> str:
        return self.model

    def circuit_observables(self):
        return None  # every circuit measures every observable

    def circuits(self):
        """Logical circuits, branch-major: index ``b * len(ks) + i``."""
        return [self.comp.fid_circuit(k * self.dt, max(k, 1), branch) for branch, _ in self.branches for k in self.ks]

    def observables(self) -> dict:
        """Transverse magnetisation only (``M+ = Mx + i My``): two measurement bases per circuit."""
        obs = magnetization_paulis(self.system)
        return {"mx": obs["mx"], "my": obs["my"]}

    def combine(self, values: dict) -> dict:
        """Branch-weighted sum of per-circuit values -> arrays over ``ks``."""
        n = len(self.ks)
        return {name: sum(w * np.asarray(v)[b * n:(b + 1) * n] for b, (_, w) in enumerate(self.branches))
                for name, v in values.items()}

    def references(self) -> dict:
        k_max = max(self.ks)
        noiseless = trotter_fid(self.comp, max(k_max, 1) * self.dt, max(k_max, 1)).transverse[list(self.ks)]
        return {"exact": exact_fid(self.system, self.t).transverse, "noiseless": noiseless}

    def to_dict(self) -> dict:
        return {"kind": self.kind, "model": self.model, "dt": self.dt, "ks": list(self.ks), "order": self.order}

    def analyse(self, decoded: dict, refs: dict | None = None) -> dict:
        """Per stack: M+ curve, error vs noiseless circuit / exact dynamics, and t_max (5 % threshold)."""
        ref = refs or self.references()
        scale = self.scale_hz
        out = {"kind": self.kind, "t": self.t.tolist(), "tJ": (self.t * scale).tolist(),
               "noiseless": _cplx(ref["noiseless"]), "exact": _cplx(ref["exact"]), "stacks": {}}
        for name, vals in decoded.items():
            if name.startswith("_"):
                continue
            v = self.combine(vals)
            mplus = v["mx"] + 1j * v["my"]
            t_max = coherent_time(self.t, mplus, ref["noiseless"])
            err = np.abs(mplus - ref["noiseless"])
            out["stacks"][name] = {
                "mplus": _cplx(mplus),
                "err_vs_noiseless": err.tolist(),
                "max_err": float(err.max()),
                "rms_err": float(np.sqrt(np.mean(err**2))),
                "err_vs_exact": np.abs(mplus - ref["exact"]).tolist(),
                "t_max_J": t_max * scale,
                "t_max_J_vs_exact": coherent_time(self.t, mplus, ref["exact"]) * scale,
            }
        return out


@dataclass
class RelaxivityExperiment:
    """r1 and r2 of the toy water–Gd system, with relaxation emulated by the collision model (Phase 3).

    For each concentration ``C``, ``n_spins`` water protons (no explicit Gd centre: its effect enters through the
    fast-exchange rates ``1/T1 = 1/T1_0 + r1 C``) are measured by:

    * inversion recovery at ``tau in [0, 4 T1]``, measuring ``Mz``;
    * Hahn echoes at ``TE in [0, 2 T2]``, measuring ``-My`` (if ``measure_t2``).

    ``fixed_depth`` scheme: one exact collision step per free-evolution interval, so every circuit of a series
    has the same gate structure. Device noise then biases the curves, and the fitted relaxivities show how much
    of that bias survives in the slopes.

    **Fitting rule.** The ``tau = 0`` (``TE = 0``) point has zero-angle collision gates, which the transpiler
    removes. It is therefore a structurally different, gate-free circuit (0 vs 6 or 12 CZ). On hardware it misses
    the constant error that every other point pays, so including it biases the fitted rates (by +11 % to +62 % on
    ``ibm_marrakesh``). R1 and R2 are therefore fitted on the ``tau > 0`` points only, which all share one gate
    structure. The fits including ``tau = 0`` are kept as ``*_incl0`` for transparency.
    """

    kind = "relaxivity"
    concentrations: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    n_points: int = 8
    n_spins: int = 2
    measure_t2: bool = True

    def __post_init__(self):
        self.concentrations = tuple(float(c) for c in self.concentrations)
        self.systems = [water_gd_cluster(self.n_spins, c, include_center=False) for c in self.concentrations]
        h = self.systems[0].indices("1H")
        self.T1 = np.array([float(s.T1[h][0]) for s in self.systems])
        self.T2 = np.array([float(s.T2[h][0]) for s in self.systems])
        self.taus = [np.linspace(0, 4 * t1, self.n_points) for t1 in self.T1]
        self.tes = [np.linspace(0, 2 * t2, self.n_points) for t2 in self.T2]

    @property
    def name(self) -> str:
        return "relaxivity"

    @property
    def block(self) -> int:
        return self.n_points * (2 if self.measure_t2 else 1)

    def circuits(self):
        """Per concentration: ``n_points`` IR circuits, then ``n_points`` echo circuits."""
        out = []
        for sysm, taus, tes in zip(self.systems, self.taus, self.tes):
            oc = OpenSystemCompiler(sysm, mode="collision")
            out += [oc.inversion_recovery(float(t), 1) for t in taus]
            if self.measure_t2:
                out += [oc.spin_echo(float(t), 1) for t in tes]
        return out

    def observables(self) -> dict:
        obs = magnetization_paulis(self.systems[0])
        return {"mz": obs["mz"], "my": obs["my"]} if self.measure_t2 else {"mz": obs["mz"]}

    def circuit_observables(self):
        one = [["mz"]] * self.n_points + ([["my"]] * self.n_points if self.measure_t2 else [])
        return one * len(self.concentrations)

    def references(self) -> dict:
        conc = np.asarray(self.concentrations)
        return {
            "r1_true": linear_relaxivity(conc, 1 / self.T1).slope,
            "r2_true": linear_relaxivity(conc, 1 / self.T2).slope,
            "ir_exact": [(1 - 2 * np.exp(-t / t1)).tolist() for t, t1 in zip(self.taus, self.T1)],
            "echo_exact": [np.exp(-t / t2).tolist() for t, t2 in zip(self.tes, self.T2)],
        }

    def to_dict(self) -> dict:
        return {"kind": self.kind, "concentrations": list(self.concentrations), "n_points": self.n_points,
                "n_spins": self.n_spins, "measure_t2": self.measure_t2}

    def analyse(self, decoded: dict, refs: dict | None = None) -> dict:
        ref = refs or self.references()
        conc = np.asarray(self.concentrations)
        n, b = self.n_points, self.block
        out = {"kind": self.kind, "concentration_mM": conc.tolist(), "taus": [t.tolist() for t in self.taus],
               "tes": [t.tolist() for t in self.tes], "T1_true": self.T1.tolist(), "T2_true": self.T2.tolist(),
               "r1_true": ref["r1_true"], "r2_true": ref["r2_true"], "ir_exact": ref["ir_exact"],
               "echo_exact": ref["echo_exact"], "stacks": {}}
        for name, vals in decoded.items():
            if name.startswith("_"):
                continue
            mz = np.asarray(vals["mz"])
            ir = [mz[k * b:k * b + n] for k in range(len(conc))]
            st = {"ir": [y.tolist() for y in ir]}
            for tag, k0 in (("", 1), ("_incl0", 0)):  # fit tau > 0 (one gate structure); also with tau = 0
                R1 = np.array([_safe(lambda t=t, y=y, k0=k0: 1 / fit_inversion_recovery(t[k0:], y[k0:])["T1"])
                               for t, y in zip(self.taus, ir)])
                st[f"R1{tag}"] = R1.tolist()
                st.update(_slope(conc, R1, ref["r1_true"], f"r1{tag}"))
            if self.measure_t2:
                my = np.asarray(vals["my"])
                echo = [-my[k * b + n:k * b + 2 * n] for k in range(len(conc))]
                st["echo"] = [y.tolist() for y in echo]
                for tag, k0 in (("", 1), ("_incl0", 0)):
                    R2 = np.array([_safe(lambda t=t, y=y, k0=k0: 1 / fit_t2_echo(t[k0:], y[k0:])["T"])
                                   for t, y in zip(self.tes, echo)])
                    st[f"R2{tag}"] = R2.tolist()
                    st.update(_slope(conc, R2, ref["r2_true"], f"r2{tag}"))
            out["stacks"][name] = st
        return out


def _safe(fn) -> float:
    try:
        v = float(fn())
        return v if np.isfinite(v) else float("nan")
    except Exception:  # noqa: BLE001  (fit failure on bad data)
        return float("nan")


def _slope(conc, rates, truth: float, key: str) -> dict:
    ok = np.isfinite(rates)
    if ok.sum() < 2:
        return {key: float("nan"), f"{key}_err_pct": float("nan"), f"{key}_intercept": float("nan")}
    fit = linear_relaxivity(conc[ok], rates[ok])
    return {key: fit.slope, f"{key}_err_pct": 100 * (fit.slope / truth - 1), f"{key}_intercept": fit.intercept}


EXPERIMENTS = {"fid": FidExperiment, "relaxivity": RelaxivityExperiment}


def experiment_from_dict(d: dict):
    d = dict(d)
    return EXPERIMENTS[d.pop("kind", "fid")](**d)


def analyse(exp, decoded: dict, refs: dict | None = None) -> dict:
    return exp.analyse(decoded, refs)


def bootstrap(exp, meta: dict, counts: list[dict], n_boot: int = 200, seed: int = 0) -> dict:
    """Shot-noise uncertainty by parametric bootstrap.

    Every circuit's counts, including the readout calibration, are resampled
    from a multinomial with the observed frequencies. The resampled data are
    decoded and analysed exactly like the measured data. For every numeric
    result of every stack this reports ``<key>_std``. Scalars also get
    ``<key>_mean``, ``<key>_p16`` and ``<key>_p84``.
    """
    from .runner import counts_matrix, decode

    rng = np.random.default_rng(seed)
    refs = exp.references()
    mats = [counts_matrix(c) for c in counts]
    analyses = []
    for _ in range(n_boot):
        means = []
        for bits, n in mats:
            k = rng.multinomial(int(n.sum()), n / n.sum())
            means.append(k @ bits / n.sum())
        analyses.append(exp.analyse(decode(meta, means), refs))
    return _aggregate(analyses, n_boot, seed)


def bootstrap_gaussian(exp, name: str, values: dict, stds: dict, n_boot: int = 200, seed: int = 0) -> dict:
    """Same as :func:`bootstrap` for results that come with standard errors (IBM Estimator)."""
    rng = np.random.default_rng(seed)
    refs = exp.references()
    analyses = []
    for _ in range(n_boot):
        sample = {k: np.asarray(v) + rng.normal(size=len(v)) * np.asarray(stds[k]) for k, v in values.items()}
        analyses.append(exp.analyse({name: sample}, refs))
    return _aggregate(analyses, n_boot, seed)


def _aggregate(analyses: list[dict], n_boot: int, seed: int) -> dict:
    out = {"n_boot": n_boot, "seed": seed, "stacks": {}}
    for name in analyses[0]["stacks"]:
        d = {}
        for key in analyses[0]["stacks"][name]:
            arr = np.asarray([a["stacks"][name][key] for a in analyses], float)
            d[f"{key}_std"] = (float(np.nanstd(arr, ddof=1)) if arr.ndim == 1
                               else np.nanstd(arr, axis=0, ddof=1).tolist())
            if arr.ndim == 1:
                d[f"{key}_mean"] = float(np.nanmean(arr))
                d[f"{key}_p16"], d[f"{key}_p84"] = (float(x) for x in np.nanpercentile(arr, [16, 84]))
        out["stacks"][name] = d
    if "RO" in out["stacks"] and "t_max_J" in analyses[0]["stacks"]["RO"]:
        base = np.asarray([a["stacks"]["RO"]["t_max_J"] for a in analyses])
        for name in out["stacks"]:
            t = np.asarray([a["stacks"][name]["t_max_J"] for a in analyses])
            out["stacks"][name]["t_max_ratio_vs_RO_p16_50_84"] = np.percentile(
                t / np.maximum(base, 1e-9), [16, 50, 84]).tolist()
    return out


def _cplx(z) -> list:
    z = np.asarray(z)
    return [[float(a), float(b)] for a, b in zip(z.real, z.imag)]


# ------------------------------------------------------------------ run files
def new_run_path(out_dir: Path, backend: str, name: str) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_{backend}_{name}.json"


def save_run(path: Path, record: dict) -> None:
    Path(path).write_text(json.dumps(record, indent=1, default=_json_default))


def load_run(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
