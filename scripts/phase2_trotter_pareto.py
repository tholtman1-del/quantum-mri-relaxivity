"""Phase 2: Trotter error vs. step size and the gate-count / Trotter-error Pareto frontier.

For each benchmark system, sweeps Trotter order (1, 2), step count and term-pruning
variants; simulates the noiseless Trotterised FID (statevector) against the exact
Phase 1 engine; routes every circuit onto a heavy-hex lattice in the IBM Eagle native
basis (ECR) and records two-qubit gate counts and depths.

Usage:  python scripts/phase2_trotter_pareto.py [--out results/phase2] [--quick]
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from spin_open.classical_solver import heisenberg_chain, lactate, water_gd_cluster
from spin_open.quantum_circuits import (
    TrotterCompiler,
    cheapest_within,
    coupling_scale_hz,
    exact_fid,
    pareto_front,
    trotter_curve,
    trotter_sweep,
)

TWO_PI = 2 * np.pi
THRESHOLD = 0.05  # spec: < 5 % normalised RMSE
CHAIN_OFFSETS = [-15, 5, 20, -10, 0, 12, -7, 9, -18, 3, 14, -4]


def benchmark_systems(quick: bool):
    p2 = (1, 2, 4, 8, 16, 32, 64) if quick else (1, 2, 4, 8, 16, 32, 64, 128)
    return [
        {
            "key": "chain6",
            "system": heisenberg_chain(6, J_hz=10.0, offsets_hz=CHAIN_OFFSETS[:6]),
            "t_final": 0.2,
            "n_samples": 32,
            "steps": p2,
            "variants": [{"cutoff": 0.0, "secular_ratio": None}],
            "about": "6-spin Heisenberg chain, J = 10 Hz, random offsets; line topology (no SWAPs)",
        },
        {
            "key": "lactate",
            "system": lactate(),
            "t_final": 1 / 6.933,
            "n_samples": 64,  # dwell 2.25 ms < 1/(354 Hz spectral width)
            "steps": (1, 2, 4, 8, 16, 32, 64, 128, 256) if quick else (1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
            "variants": [{"cutoff": 0.0, "secular_ratio": None}, {"cutoff": 0.0, "secular_ratio": 10.0}],
            "about": "lactate A3X at 3 T over TE = 1/J (144 ms): large offsets (±177 Hz) vs J = 6.9 Hz",
        },
        {
            "key": "water5_dipolar",
            "system": water_gd_cluster(5, 0.5, hh_dipolar_hz=10.0),
            "t_final": 0.3,
            "n_samples": 32,
            "steps": p2,
            "variants": [{"cutoff": 0.0, "secular_ratio": None}, {"cutoff": TWO_PI * 1.0, "secular_ratio": None}],
            "about": "Gd* centre (mixed) + 4 water 1H, all-to-all residual dipolar (interacting variant)",
        },
    ]


def variant_label(p) -> str:
    s = f"order {p.order}"
    if p.secular_ratio:
        s += f", secular(ratio {p.secular_ratio:g})"
    if p.cutoff:
        s += f", cutoff {p.cutoff / TWO_PI:g} Hz"
    return s


def plot_system(spec, rows, ref, out: Path):
    sys, key = spec["system"], spec["key"]
    groups: dict[str, list] = {}
    for r in rows:
        groups.setdefault(variant_label(r), []).append(r)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for lab, pts in groups.items():
        pts = sorted(pts, key=lambda p: p.dt)
        ax[0].loglog([p.dt for p in pts], [max(p.nrmse, 1e-12) for p in pts], "o-", ms=4, label=lab)
        ax[1].semilogy([p.routed_2q for p in pts], [max(p.nrmse, 1e-12) for p in pts], "o", ms=4, alpha=0.6, label=lab)
    dts = np.array(sorted({r.dt for r in rows}))
    for k, ls in ((1, ":"), (2, "--")):
        base = [r for r in rows if r.order == k and not r.cutoff and not r.secular_ratio]
        if base:
            p0 = min(base, key=lambda p: p.dt)
            ax[0].loglog(dts, p0.nrmse * (dts / p0.dt) ** k, "k" + ls, lw=0.8, label=f"∝ Δt^{k}")
    front = pareto_front(rows)
    front_err = [max(p.nrmse, 1e-12) for p in front]
    ax[1].semilogy([p.routed_2q for p in front], front_err, "k-", lw=1.2, label="Pareto front")
    for a in ax[:2]:
        a.axhline(THRESHOLD, color="r", lw=0.8, ls="--")
    ax[0].set(xlabel="Δt (s)", ylabel="NRMSE vs exact", title="Trotter error vs step size", ylim=(1e-7, 2))
    ax[1].set(xlabel="routed 2-qubit gates (ECR, heavy-hex)", ylabel="NRMSE vs exact", title="Gate cost / error Pareto")
    ax[1].set_xscale("log")
    # FID: exact (fine grid) vs fixed-depth Trotter curves at the benchmark sample times
    fine = exact_fid(sys, np.linspace(0, spec["t_final"], 300))
    ax[2].plot(fine.t, fine.mx, "k-", lw=2, label="exact")
    show = sorted({r.n_steps for r in rows if r.order == 1})
    comp = TrotterCompiler(sys, order=1)
    for n in [show[len(show) // 3], show[2 * len(show) // 3]]:
        tr = trotter_curve(comp, ref.t, n)
        ax[2].plot(tr.t, tr.mx, "o--", ms=3, lw=0.8, label=f"order 1, {n} steps/circuit")
    ax[2].set(xlabel="t (s)", ylabel="Mx / M0", title="FID: exact vs Trotter (noiseless)")
    for a in ax:
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=7)
    fig.suptitle(f"{key}: {spec['about']}   (t·J = {spec['t_final'] * coupling_scale_hz(sys):.2f})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"{key}_pareto.png", dpi=140)
    plt.close(fig)


def chain_size_scan(out: Path, sizes, tJ: float = 2.0):
    """Cheapest routed circuit reaching NRMSE < 5 % vs chain length (seed of the threshold atlas)."""
    rows_all, table = [], []
    for n in sizes:
        sys = heisenberg_chain(n, J_hz=10.0, offsets_hz=CHAIN_OFFSETS[:n])
        t0 = time.perf_counter()
        rows, _ = trotter_sweep(sys, tJ / 10.0, steps=(1, 2, 4, 8, 16, 32), n_samples=32, label=f"chain{n}",
                                seeds=(0, 1))
        rows_all += rows
        entry = {"n_spins": n, "seconds": round(time.perf_counter() - t0, 1)}
        for order in (1, 2):
            best = cheapest_within([r for r in rows if r.order == order], THRESHOLD)
            entry[f"order{order}"] = (
                {"n_steps": best.n_steps, "routed_2q": best.routed_2q, "depth_2q": best.routed_depth_2q,
                 "nrmse": best.nrmse} if best else None
            )
        table.append(entry)
        print(f"chain N={n}: {entry}", flush=True)
    return rows_all, table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("results/phase2"))
    ap.add_argument("--quick", action="store_true", help="fewer step counts, smaller size scan")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    all_rows, summary = [], {"threshold_nrmse": THRESHOLD, "systems": {}}
    for spec in benchmark_systems(args.quick):
        print(f"== {spec['key']}", flush=True)
        t0 = time.perf_counter()
        rows, ref = trotter_sweep(spec["system"], spec["t_final"], steps=spec["steps"], variants=spec["variants"],
                                  n_samples=spec["n_samples"], label=spec["key"], verbose=True)
        all_rows += rows
        plot_system(spec, rows, ref, out)
        s = {"about": spec["about"], "t_J": rows[0].t_J, "seconds": round(time.perf_counter() - t0, 1),
             "cheapest_within_threshold": {}}
        groups: dict[str, list] = {}
        for r in rows:
            groups.setdefault(variant_label(r), []).append(r)
        for lab, pts in groups.items():
            b = cheapest_within(pts, THRESHOLD)
            s["cheapest_within_threshold"][lab] = (
                {"n_steps": b.n_steps, "routed_2q": b.routed_2q, "depth_2q": b.routed_depth_2q, "nrmse": b.nrmse}
                if b else None
            )
        summary["systems"][spec["key"]] = s

    sizes = (4, 6, 8) if args.quick else (4, 6, 8, 10)
    scan_rows, scan = chain_size_scan(out, sizes)
    all_rows += scan_rows
    summary["chain_size_scan_tJ2"] = scan

    with open(out / "trotter_points.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].as_dict()))
        w.writeheader()
        w.writerows(r.as_dict() for r in all_rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
