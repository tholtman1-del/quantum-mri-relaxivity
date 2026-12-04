"""Phase 1 validated baselines: FID / T1 inversion-recovery / T2 spin-echo curves and relaxivity.

Generates, for the 2-, 4- and 6-spin water-Gd toy clusters (spin 0 = paramagnetic
centre), the ground-truth curves the quantum circuits of later phases are
benchmarked against, plus a lactate spectrum as a J-coupling sanity check.

Usage:  python scripts/phase1_baselines.py [--out results/phase1]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from spin_open.classical_solver import (
    fid_spectrum,
    fit_inversion_recovery,
    fit_t2_echo,
    fit_t2_star,
    lactate,
    make_solver,
    relaxivity_series,
    simulate_fid,
    simulate_inversion_recovery,
    simulate_spin_echo,
    water_gd_cluster,
)
from spin_open.classical_solver.analysis import exp_decay_model, ir_model

CLUSTER_SIZES = (2, 4, 6)
CONC_DEMO = 0.5
CONCENTRATIONS = (0.0, 0.25, 0.5, 0.75, 1.0)


def cluster_curves(n: int, out: Path) -> dict:
    sys = water_gd_cluster(n, CONC_DEMO)
    solver = make_solver(sys)
    h = sys.indices("1H")
    T1n, T2n = float(sys.T1[h][0]), float(sys.T2[h][0])

    t_fid = np.arange(400) * 2.5e-3
    fid = simulate_fid(sys, t_fid, solver=solver)
    taus = np.linspace(0, 4 * T1n, 30)
    ir = simulate_inversion_recovery(sys, taus, solver=solver)
    tes = np.linspace(0, 2 * T2n, 24)
    echo = simulate_spin_echo(sys, tes, solver=solver)

    f_ir = fit_inversion_recovery(ir.t, ir.mz)
    f_t2 = fit_t2_echo(echo.t, echo.meta["amplitude"])
    f_t2s = fit_t2_star(fid.t, fid.mx, fid.my)
    freq, spec = fid_spectrum(fid.t, fid.transverse, zero_fill=8)

    for c, name in ((fid, "fid"), (ir, "ir"), (echo, "echo")):
        c.save_csv(out / f"N{n}_{name}.csv")

    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    ax[0, 0].plot(fid.t, fid.mx, label="Mx")
    ax[0, 0].plot(fid.t, fid.my, label="My", alpha=0.8)
    ax[0, 0].plot(fid.t, np.abs(fid.transverse), "k", lw=1, label="|M⊥|")
    t2s_label = f"T2* fit = {f_t2s['T']:.3f} s"
    ax[0, 0].plot(fid.t, exp_decay_model(fid.t, f_t2s["A"], f_t2s["T"]), "r--", lw=1, label=t2s_label)
    ax[0, 0].set(title="FID (90ᵧ)", xlabel="t (s)", ylabel="M / M0")
    sel = np.abs(freq) < 60
    ax[0, 1].plot(freq[sel], spec.real[sel] / np.max(np.abs(spec.real)))
    ax[0, 1].set(title="Spectrum (Re, zero-filled)", xlabel="offset (Hz)")
    ax[1, 0].plot(ir.t, ir.mz, "o", ms=4, label="exact")
    tt = np.linspace(0, ir.t[-1], 300)
    ax[1, 0].plot(tt, ir_model(tt, **f_ir.params), "r-", lw=1, label=f"fit T1 = {f_ir['T1']:.4f} s (input {T1n:.4f})")
    ax[1, 0].set(title="T1 inversion recovery", xlabel="τ (s)", ylabel="Mz / M0")
    ax[1, 1].plot(echo.t, echo.meta["amplitude"], "o", ms=4, label="echo amplitude")
    tt = np.linspace(0, echo.t[-1], 300)
    ax[1, 1].plot(tt, exp_decay_model(tt, f_t2["A"], f_t2["T"]), "r-", lw=1,
                  label=f"fit T2 = {f_t2['T']:.4f} s (proton input {T2n:.4f})")
    ax[1, 1].set(title="T2 Hahn echo (90ₓ–TE/2–180ᵧ–TE/2)", xlabel="TE (s)")
    for a in ax.flat:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle(f"{sys.name}   (spin 0 = paramagnetic centre, {len(h)} water protons)")
    fig.tight_layout()
    fig.savefig(out / f"N{n}_curves.png", dpi=140)
    plt.close(fig)

    return {
        "system": sys.name,
        "method": solver.method,
        "T1_input": T1n,
        "T1_fit": f_ir["T1"],
        "T2_proton_input": T2n,
        "T2_echo_fit": f_t2["T"],
        "T2_echo_fit_rmse": f_t2.rmse,
        "T2star_fit": f_t2s["T"],
    }


def relaxivity_figure(results: dict, out: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for n, s in results.items():
        ax[0].plot(s.concentration_mM, s.R1, "o-", label=f"N={n}: r1={s.r1.slope:.3f}")
        ax[1].plot(s.concentration_mM, s.R2, "o-", label=f"N={n}: r2={s.r2.slope:.3f}")
    ax[0].set(title="R1 = 1/T1 vs [C]  (input r1 = 3.7)", xlabel="[C] (mM)", ylabel="R1 (s⁻¹)")
    ax[1].set(title="R2 = 1/T2 vs [C]  (input r2 = 5.2)", xlabel="[C] (mM)", ylabel="R2 (s⁻¹)")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "relaxivity.png", dpi=140)
    plt.close(fig)


def lactate_figure(out: Path) -> dict:
    # thermal-polarisation regime, as in a clinical MRS acquisition
    sys = lactate(field_tesla=3.0, T1=1.5, T2=0.25).with_updates(polarization=1e-3)
    t = np.arange(2048) * 1e-3
    fid = simulate_fid(sys, t)
    freq, spec = fid_spectrum(fid.t, fid.transverse, zero_fill=4)
    fig, ax = plt.subplots(figsize=(9, 3.5))
    nu0 = 42.577478 * 3.0
    ppm = sys.meta["carrier_ppm"] + freq / nu0
    ax.plot(ppm, spec.real / np.max(spec.real))
    title = "Lactate @ 3 T, thermal polarisation (CH q 4.10, CH3 d 1.31 ppm, J = 6.93 Hz)"
    ax.set(xlim=(4.4, 1.0), xlabel="δ (ppm)", title=title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "lactate_spectrum.png", dpi=140)
    plt.close(fig)
    fid.save_csv(out / "lactate_fid.csv")
    return {"system": sys.name}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("results/phase1"))
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    summary = {"curves": {}, "relaxivity": {}}
    for n in CLUSTER_SIZES:
        print(f"curves N={n} ...", flush=True)
        summary["curves"][n] = cluster_curves(n, out)

    series = {}
    for n in CLUSTER_SIZES:
        print(f"relaxivity N={n} ...", flush=True)
        s = relaxivity_series(lambda c, n=n: water_gd_cluster(n, c), CONCENTRATIONS)
        series[n] = s
        summary["relaxivity"][n] = {
            "concentration_mM": list(map(float, s.concentration_mM)),
            "T1_fit": list(map(float, s.T1)),
            "T2_fit": list(map(float, s.T2)),
            "r1": s.r1.slope, "r1_stderr": s.r1.slope_stderr, "R1_0": s.r1.intercept, "r1_R2": s.r1.r_squared,
            "r2": s.r2.slope, "r2_stderr": s.r2.slope_stderr, "R2_0": s.r2.intercept, "r2_R2": s.r2.r_squared,
        }
        (out / f"N{n}_relaxivity.md").write_text(s.table() + "\n")
    relaxivity_figure(series, out)
    summary["lactate"] = lactate_figure(out)

    (out / "baselines_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
