"""Phase 3: noise models, mitigation stack, relaxation paradigms -> comparative error-reduction report.

A. Coherent-time extension (G4): 4-spin Heisenberg chain, fixed Δt Trotter FID on
   Eagle-like and Heron-like noise; t_max (pointwise |ΔM+| < 5 % vs the noiseless
   circuit) per mitigation stack.
B. Threshold atlas: t_max·J vs two-qubit error rate p2 in [1e-4, 1e-2] (Heron timing).
C. Relaxivity under noise (G3): r1/r2 from noisy IR / spin-echo circuits for the
   collision paradigm (fixed depth and fixed Δt) and the native-T1 paradigm with a
   15 % miscalibrated T1q, before/after phantom calibration.

Usage:  python scripts/phase3_mitigation.py [--out results/phase3] [--quick]
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from spin_open.classical_solver import heisenberg_chain, water_gd_cluster
from spin_open.mitigation_bench import EAGLE_LIKE, HERON_LIKE, MitigationConfig
from spin_open.mitigation_bench.bench import (
    THRESHOLD,
    coherence_benchmark,
    default_stacks,
    last_step_within,
    relaxivity_under_noise,
    threshold_atlas,
)

warnings.filterwarnings("ignore", category=DeprecationWarning)
CHAIN = heisenberg_chain(4, J_hz=10.0, offsets_hz=[-4, 2, 5, -3])
DT = 0.01  # s; noiseless Trotter error < 5 % up to t·J = 3 (order 1, 9 ECR per step)


def part_a(out: Path, k_max: int, n_inst: int) -> dict:
    stacks = default_stacks("exp")
    res = {}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for col, noise in enumerate((EAGLE_LIKE, HERON_LIKE)):
        t0 = time.perf_counter()
        r = coherence_benchmark(CHAIN, DT, k_max, noise, stacks, n_instances=n_inst)
        print(f"A {noise.name}: {time.perf_counter() - t0:.0f}s  t_max·J = {r['t_max_J']}", flush=True)
        raw_ref = max(r["t_max_J"]["RO"], DT * 10)  # 1-step floor so ratios are finite
        res[noise.name] = {
            "t_max_J": r["t_max_J"],
            "t_max_J_vs_exact": {k: v * 10 for k, v in r["t_max_vs_exact"].items()},
            "trotter_limit_tJ": r["t_max_trotter_only"] * 10,
            "ecr_at_t_max": {k: int(r["n_2q"][last_step_within(v, DT)]) for k, v in r["t_max"].items()},
            "extension_vs_RO": {k: v / raw_ref for k, v in r["t_max_J"].items()},
            "ecr_per_step": int(r["n_2q"][1]),
        }
        ax_e, ax_m = axes[0, col], axes[1, col]
        ax_m.plot(r["tJ"], r["trotter_noiseless"].real, "k-", lw=2, label="noiseless circuit")
        for name, est in r["curves"].items():
            err = np.abs(est - r["trotter_noiseless"])
            ax_e.plot(r["tJ"], err, "o-", ms=3, label=f"{name}  (t_max·J={r['t_max_J'][name]:.1f})")
            ax_m.plot(r["tJ"], est.real, ".--", lw=0.8, label=name)
        ax_e.axhline(THRESHOLD, color="r", ls="--", lw=0.8)
        ax_e.set(yscale="log", ylim=(1e-3, 1.5), xlabel="t·J", ylabel="|M+ − M+ (noiseless)|",
                 title=f"{noise.name}: magnetisation error (4-spin chain, {res[noise.name]['ecr_per_step']} ECR/step)")
        ax_m.set(xlabel="t·J", ylabel="Mx / M0", title="FID")
        for a in (ax_e, ax_m):
            a.grid(alpha=0.3, which="both")
            a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "A_coherence_extension.png", dpi=140)
    plt.close(fig)
    return res


def part_b(out: Path, k_max: int, n_inst: int, p2_values) -> list:
    stacks = {
        "RO": MitigationConfig(readout=True, label="RO"),
        "RO+TW+DD": MitigationConfig(readout=True, twirl=True, dd=True, label="RO+TW+DD"),
        "RO+TW+DD+ZNE": MitigationConfig(readout=True, twirl=True, dd=True, zne=True, extrapolation="exp",
                                         label="RO+TW+DD+ZNE"),
    }
    t0 = time.perf_counter()
    rows = threshold_atlas(CHAIN, DT, k_max, HERON_LIKE, p2_values, stacks, n_instances=n_inst)
    print(f"B atlas: {time.perf_counter() - t0:.0f}s", flush=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name in stacks:
        pts = [r for r in rows if r["stack"] == name]
        ax[0].semilogx([r["p2"] for r in pts], [r["t_max_J"] for r in pts], "o-", label=name)
        ax[1].loglog([r["p2"] for r in pts], [max(r["n_2q_at_t_max"], 1) for r in pts], "o-", label=name)
    ax[0].axhline(k_max * DT * 10, color="gray", ls=":", lw=0.8, label="window limit")
    ax[0].set(xlabel="2-qubit error p2", ylabel="t_max · J  (|ΔM| < 5 %)", title="Threshold atlas (Heron timing)")
    ax[1].set(xlabel="2-qubit error p2", ylabel="CZ gates at t_max", title="Usable circuit size")
    for a in ax:
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "B_threshold_atlas.png", dpi=140)
    plt.close(fig)
    return rows


def part_c(out: Path, n_inst: int) -> dict:
    builder = lambda c: water_gd_cluster(2, c, include_center=False)  # noqa: E731  2 water protons
    conc = [0.0, 0.25, 0.5, 0.75, 1.0]
    stacks = {
        "raw": MitigationConfig(label="raw"),
        "RO": MitigationConfig(readout=True, label="RO"),
        "RO+TW+ZNE": MitigationConfig(readout=True, twirl=True, zne=True, extrapolation="exp", label="RO+TW+ZNE"),
    }
    cases = [
        ("collision / fixed depth", dict(paradigm="collision", scheme="fixed_depth")),
        ("collision / fixed Δt", dict(paradigm="collision", scheme="fixed_dt", steps_per_T1=2)),
        ("native T1 (T1q +15 %)", dict(paradigm="native", T1q_assumed=EAGLE_LIKE.T1q * 1.15, measure_t2=False)),
    ]
    res = {}
    for label, kw in cases:
        t0 = time.perf_counter()
        r = relaxivity_under_noise(builder, conc, EAGLE_LIKE, stacks, n_instances=n_inst, **kw)
        entry = {"n_2q_ir_max": r["n_2q_ir"], "r1_true": r["r1_true"], "r2_true": r["r2_true"], "stacks": {}}
        for name, e in r["stacks"].items():
            d = {"r1": e["r1"].slope, "r1_err_pct": 100 * (e["r1"].slope / r["r1_true"] - 1),
                 "R1_0": e["r1"].intercept}
            if "r1_calibrated" in e:
                d["r1_calibrated"] = e["r1_calibrated"].slope
                d["r1_calibrated_err_pct"] = 100 * (e["r1_calibrated"].slope / r["r1_true"] - 1)
            if "r2" in e:
                d["r2"] = e["r2"].slope
                d["r2_err_pct"] = 100 * (e["r2"].slope / r["r2_true"] - 1)
            entry["stacks"][name] = d
        res[label] = entry
        print(f"C {label}: {time.perf_counter() - t0:.0f}s", flush=True)

    fig, ax = plt.subplots(figsize=(10, 4))
    labels, vals, colors = [], [], []
    for case, e in res.items():
        for name, d in e["stacks"].items():
            labels.append(f"{case}\n{name}")
            vals.append(d["r1_err_pct"])
            colors.append("C0")
            if "r1_calibrated_err_pct" in d:
                labels.append(f"{case}\n{name} + cal.")
                vals.append(d["r1_calibrated_err_pct"])
                colors.append("C2")
            if "r2_err_pct" in d:
                labels.append(f"{case}\n{name} (r2)")
                vals.append(d["r2_err_pct"])
                colors.append("C1")
    ax.bar(range(len(vals)), vals, color=colors)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(vals)), labels, rotation=75, fontsize=6)
    ax.set(ylabel="relaxivity error (%)", title="r1 (blue), calibrated r1 (green), r2 (orange) under Eagle-like noise")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out / "C_relaxivity_under_noise.png", dpi=140)
    plt.close(fig)
    return res


def write_report(out: Path, a: dict, b: list, c: dict) -> None:
    L = ["# Phase 3 comparative error-reduction report", ""]
    L += ["## A. Coherent simulation time (|ΔM+| < 5 % vs noiseless circuit), 4-spin chain", ""]
    stacks = list(next(iter(a.values()))["t_max_J"])
    L += ["| device | " + " | ".join(stacks) + " |", "|---|" + "---|" * len(stacks)]
    for dev, r in a.items():
        L.append(f"| {dev} t_max·J | " + " | ".join(f"{r['t_max_J'][s]:.2f}" for s in stacks) + " |")
        L.append(f"| {dev} 2q gates at t_max | " + " | ".join(str(r["ecr_at_t_max"][s]) for s in stacks) + " |")
    L += ["", "## B. Threshold atlas (Heron timing): t_max·J", ""]
    p2s = sorted({r["p2"] for r in b})
    names = list(dict.fromkeys(r["stack"] for r in b))
    L += ["| p2 | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for p in p2s:
        row = {r["stack"]: r for r in b if r["p2"] == p}
        L.append(f"| {p:.0e} | " + " | ".join(f"{row[n]['t_max_J']:.2f} ({row[n]['n_2q_at_t_max']} CZ)" for n in names)
                 + " |")
    L += ["", "## C. Relaxivity under Eagle-like noise (truth r1 = 3.7, r2 = 5.2 mM⁻¹s⁻¹)", "",
          "| paradigm | stack | r1 err % | calibrated r1 err % | r2 err % | max 2q gates |",
          "|---|---|---|---|---|---|"]
    for case, e in c.items():
        for name, d in e["stacks"].items():
            cal = f"{d['r1_calibrated_err_pct']:+.2f}" if "r1_calibrated_err_pct" in d else "–"
            r2 = f"{d['r2_err_pct']:+.2f}" if "r2_err_pct" in d else "–"
            L.append(f"| {case} | {name} | {d['r1_err_pct']:+.2f} | {cal} | {r2} | {e['n_2q_ir_max']} |")
    (out / "report.md").write_text("\n".join(L) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("results/phase3"))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    k_max = 15 if args.quick else 30
    n_inst = 3 if args.quick else 6
    p2_values = (1e-3, 1e-2) if args.quick else (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)

    a = part_a(out, k_max, n_inst)
    b = part_b(out, 2 * k_max if not args.quick else k_max, n_inst, p2_values)
    c = part_c(out, n_inst)
    summary = {"A_coherence": a, "B_atlas": b, "C_relaxivity": c, "threshold": THRESHOLD, "dt": DT}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    write_report(out, a, b, c)
    print((out / "report.md").read_text())


if __name__ == "__main__":
    main()
