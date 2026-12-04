"""``spin-open`` command-line interface.

    spin-open models
    spin-open simulate chain4 --sequence fid --t-max 0.3 --out fid.csv --plot fid.png
    spin-open compile chain4 --t 0.1 --steps 10 --family heron
    spin-open noisy chain4 --device heron --dt 0.01 --k-max 20
    spin-open hw backends
    spin-open hw plan --backend ibm_marrakesh --model chain4
    spin-open hw run  --backend fake_marrakesh --model chain4          # offline, runs immediately
    spin-open hw run  --backend ibm_marrakesh  --model chain4 --yes    # real device: needs --yes
    spin-open hw fetch results/phase4/runs/<run>.json

Hardware commands use the IBM Quantum account saved in ``~/.qiskit``
(``QiskitRuntimeService.save_account``). No credentials are read or written here.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np

RUNS_DIR = Path("results/phase4/runs")


# ------------------------------------------------------------------ helpers
def _ks(text: str) -> tuple[int, ...]:
    return tuple(sorted({int(x) for x in text.split(",") if x.strip()}))


def _print_table(rows: list[dict]) -> None:
    if not rows:
        return
    cols = list(rows[0])
    w = {c: max(len(str(c)), *(len(str(r[c])) for r in rows)) for c in cols}
    print("  ".join(str(c).ljust(w[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r[c]).ljust(w[c]) for c in cols))


# ---------------------------------------------------------- classical / sim
def cmd_models(args) -> None:
    from .ibm.experiments import MODELS, build_model

    rows = []
    for name in MODELS:
        s = build_model(name)
        rows.append({"model": name, "spins": s.n, "label": s.name})
    _print_table(rows)


def cmd_simulate(args) -> None:
    from .classical_solver.sequences import simulate_fid, simulate_inversion_recovery, simulate_spin_echo
    from .ibm.experiments import build_model

    system = build_model(args.model)
    t = np.linspace(0.0 if args.sequence == "fid" else args.t_max / args.points, args.t_max, args.points)
    fn = {"fid": simulate_fid, "ir": simulate_inversion_recovery, "echo": simulate_spin_echo}[args.sequence]
    curve = fn(system, t)
    if args.out:
        curve.save_csv(args.out)
        print(f"wrote {args.out}")
    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 3.5))
        for a in ("mx", "my", "mz"):
            ax.plot(curve.t, getattr(curve, a), label=a)
        ax.set(xlabel="t (s)", ylabel="M / M0", title=f"{args.model}: {args.sequence}")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=140)
        print(f"wrote {args.plot}")
    if not (args.out or args.plot):
        _print_table([{"t_s": f"{a:.4g}", "mx": f"{b:+.4f}", "my": f"{c:+.4f}", "mz": f"{d:+.4f}"}
                      for a, b, c, d in curve.to_array()])


def cmd_compile(args) -> None:
    from .ibm.experiments import build_model
    from .quantum_circuits import TrotterCompiler, route

    comp = TrotterCompiler(build_model(args.model), order=args.order)
    logical = comp.evolution(args.t, args.steps)
    _, m = route(logical, args.family)
    _print_table([{"model": args.model, "order": args.order, "steps": args.steps,
                   "logical_cx": comp.cx_count(args.steps), f"routed_2q ({args.family})": m.n_2q,
                   "depth_2q": m.depth_2q, "depth": m.depth}])


def cmd_noisy(args) -> None:
    from .ibm.experiments import build_model
    from .mitigation_bench import EAGLE_LIKE, HERON_LIKE
    from .mitigation_bench.bench import coherence_benchmark, default_stacks

    noise = {"heron": HERON_LIKE, "eagle": EAGLE_LIKE}[args.device]
    if args.p2:
        noise = noise.scaled(args.p2)
    t0 = time.perf_counter()
    r = coherence_benchmark(build_model(args.model), args.dt, args.k_max, noise, default_stacks("exp"),
                            n_instances=args.instances)
    print(f"{noise.name}, {time.perf_counter() - t0:.0f}s; window t·J ≤ {r['tJ'][-1]:.2f}")
    _print_table([{"stack": k, "t_max·J": f"{v:.2f}"} for k, v in r["t_max_J"].items()])


# ------------------------------------------------------------------ hardware
def _experiment(args):
    from .ibm import FidExperiment, RelaxivityExperiment

    if args.experiment == "relaxivity":
        conc = tuple(float(x) for x in args.conc.split(","))
        return RelaxivityExperiment(conc, n_points=args.points, measure_t2=not args.no_t2)
    return FidExperiment(args.model, args.dt, _ks(args.ks), args.order)


def _describe(exp) -> str:
    if exp.kind == "relaxivity":
        return (f"relaxivity (collision model, fixed depth): [C] = {list(exp.concentrations)} mM, "
                f"{exp.n_points} IR{' + echo' if exp.measure_t2 else ''} points each")
    return (f"{exp.model} FID, dt={exp.dt}s, order {exp.order}, t·J points "
            f"{[round(float(x), 2) for x in exp.t * exp.scale_hz]}")


def _plan(args):
    """Build everything for a run without submitting: ``(backend, exp, payload, summary)``."""
    from .ibm import (
        HW_STACKS,
        DeviceExecutor,
        estimator_cost,
        estimator_options,
        estimator_pubs,
        get_backend,
    )

    backend = get_backend(args.backend)
    exp = _experiment(args)
    ex = DeviceExecutor(backend, shots=args.shots, n_twirls=args.twirls, seed=args.seed)
    prepared = ex.prepare(exp.circuits())
    if args.engine == "estimator":
        if exp.kind != "fid":
            raise SystemExit("--engine estimator is only implemented for the FID experiment")
        opts = estimator_options(args.shots, args.twirls)
        pubs = estimator_pubs(prepared, exp.observables(), backend.num_qubits)
        summary = {"backend": backend.name, "engine": "IBM EstimatorV2 (TREX + twirling + XY4 + ZNE)",
                   "circuits (pubs)": len(pubs), "shots per pub and noise factor": args.shots,
                   "max_2q_gates": max(p.n_2q for p in prepared), "layout": prepared[0].layout,
                   "estimated_qpu_seconds": round(estimator_cost(prepared, exp.observables(), opts, backend), 1)}
        payload = {"engine": "estimator", "pubs": pubs, "options": opts, "prepared": prepared}
        return backend, exp, payload, summary
    stacks = {k: HW_STACKS[k] for k in args.stacks.split(",")} if args.stacks else HW_STACKS
    plan = ex.build(prepared, exp.observables(), stacks, exp.circuit_observables())
    return backend, exp, {"engine": "sampler", "executor": ex, "plan": plan}, plan.summary()


def _print_plan(exp, summary) -> None:
    print(f"experiment: {_describe(exp)}")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print("  (QPU time is a rough estimate: shots x (repetition delay + circuit time) + overhead)")


def cmd_hw_backends(args) -> None:
    from qiskit_ibm_runtime import QiskitRuntimeService

    svc = QiskitRuntimeService()
    rows = []
    for b in svc.backends(simulator=False):
        st = b.status()
        rows.append({"backend": b.name, "qubits": b.num_qubits, "operational": st.operational,
                     "pending_jobs": st.pending_jobs})
    _print_table(rows)
    try:
        u = svc.usage()
        print(f"\nQPU usage this period: {u['usage_consumed_seconds']} s of {u['usage_limit_seconds']} s "
              f"({u['usage_remaining_seconds']} s left)")
    except Exception:  # noqa: BLE001
        pass


def cmd_hw_plan(args) -> None:
    _, exp, _, summary = _plan(args)
    _print_plan(exp, summary)


def cmd_hw_run(args) -> None:
    from .ibm import is_fake, new_run_path, provenance, save_run, submit_estimator

    backend, exp, payload, summary = _plan(args)
    _print_plan(exp, summary)
    if not is_fake(backend) and not args.yes:
        print("\nNot submitted: this uses QPU time on a real device. Re-run with --yes to submit.")
        return
    record = {"experiment": exp.to_dict(), "engine": payload["engine"], "summary": summary,
              "submitted": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if payload["engine"] == "estimator":
        prepared = payload["prepared"]
        record["options"] = payload["options"]
        record["layouts"] = [p.layout for p in prepared]
        record["observable_names"] = list(exp.observables())
        record["provenance"] = provenance(backend, sorted({q for p in prepared for q in p.layout}))
        job = submit_estimator(backend, payload["pubs"], payload["options"])
    else:
        plan = payload["plan"]
        record["plan"] = plan.meta
        record["provenance"] = provenance(backend, plan.meta["cal_qubits"])
        job = payload["executor"].submit(plan)
    tag = exp.name + ("-ibm-estimator" if payload["engine"] == "estimator" else "")
    path = new_run_path(args.out, backend.name, tag)
    record["job_id"] = None if is_fake(backend) else job.job_id()
    save_run(path, record)
    print(f"\nrun file: {path}")
    if is_fake(backend) or args.wait:
        _finish(path, record, job.result(), exp, job, n_boot=args.bootstrap)
    else:
        print(f"job {record['job_id']} submitted. Fetch later with:  spin-open hw fetch {path}")


def cmd_hw_fetch(args) -> None:
    from .ibm import experiment_from_dict, load_run

    path = Path(args.run)
    record = load_run(path)
    exp = experiment_from_dict(record["experiment"])
    job_id = record.get("job_id")
    have_data = any(k in record for k in ("counts", "bit_means", "estimator_values"))
    if job_id and (not have_data or "bit_means" in record and "counts" not in record or args.redownload):
        from qiskit_ibm_runtime import QiskitRuntimeService

        job = QiskitRuntimeService().job(job_id)
        status = str(job.status())
        if "DONE" not in status.upper():
            print(f"job {job_id}: {status}")
            return
        _add_provenance(record, job.backend())
        _finish(path, record, job.result(), exp, job, n_boot=args.bootstrap)
    elif have_data:
        _finish(path, record, None, exp, n_boot=args.bootstrap)
    else:
        print("run file has neither data nor a job id")


def _add_provenance(record: dict, backend) -> None:
    """Calibration valid at submission time, for run files written before provenance was recorded."""
    if "qubits" in record.get("provenance", {}):
        return
    import datetime

    from .ibm import provenance

    when = datetime.datetime.fromisoformat(record["submitted"])
    qubits = record["plan"]["cal_qubits"] if "plan" in record else sorted({q for lay in record["layouts"] for q in lay})
    record["provenance"] = provenance(backend, qubits, when=when)
    record["provenance"]["note"] = "recorded at fetch time; calibration requested for the submission time"


def _finish(path: Path, record: dict, result, exp, job=None, n_boot: int = 200) -> None:
    from .ibm import bit_counts, bootstrap, bootstrap_gaussian, decode, estimator_values, means_from_counts, save_run

    if result is not None and job is not None and record.get("job_id"):
        try:
            record["qpu_seconds"] = float(job.usage())
        except Exception:  # noqa: BLE001
            pass
    t0 = time.perf_counter()
    if record.get("engine") == "estimator":
        name = "IBM Estimator (TREX+TW+DD+ZNE)"
        if result is not None:
            record["estimator_values"], record["estimator_stds"] = estimator_values(result, record["observable_names"])
        vals = {k: np.asarray(v) for k, v in record["estimator_values"].items()}
        record["analysis"] = analysis = exp.analyse({name: vals})
        unc = None
        if n_boot > 1:
            record["uncertainty"] = unc = bootstrap_gaussian(exp, name, record["estimator_values"],
                                                             record["estimator_stds"], n_boot=n_boot)
    else:
        if result is not None:
            record["counts"] = bit_counts(result)
        if "counts" in record:
            record["bit_means"] = means_from_counts(record["counts"])
        decoded = decode(record["plan"], record["bit_means"])
        record["analysis"] = analysis = exp.analyse(decoded)
        record["readout"] = {k: {str(q): float(e) for q, e in v.items()} for k, v in decoded["_readout"].items()}
        unc = None
        if "counts" in record and n_boot > 1:
            record["uncertainty"] = unc = bootstrap(exp, record["plan"], record["counts"], n_boot=n_boot)
    if unc:
        print(f"bootstrap ({n_boot} resamples): {time.perf_counter() - t0:.0f}s")
    save_run(path, record)
    print(f"\nresults ({record['summary']['backend']}):")
    _print_table(_result_rows(analysis, unc))
    if "qpu_seconds" in record:
        print(f"QPU usage: {record['qpu_seconds']:.1f} s")
    png = path.with_suffix(".png")
    plot_run(record, png)
    print(f"wrote {path} and {png}")


def _pm(unc, stack: str, key: str, fmt: str) -> str:
    if not unc:
        return ""
    v = unc["stacks"][stack].get(f"{key}_std")
    return f" ± {v:{fmt}}" if v is not None and np.isfinite(v) else ""


def _result_rows(analysis: dict, unc) -> list[dict]:
    rows = []
    for k, s in analysis["stacks"].items():
        if analysis.get("kind") == "relaxivity":
            row = {"stack": k, "r1": f"{s['r1']:.3f}" + _pm(unc, k, "r1", ".3f"),
                   "r1 err %": f"{s['r1_err_pct']:+.1f}" + _pm(unc, k, "r1_err_pct", ".1f")}
            if "r2" in s:
                row["r2"] = f"{s['r2']:.3f}" + _pm(unc, k, "r2", ".3f")
                row["r2 err %"] = f"{s['r2_err_pct']:+.1f}" + _pm(unc, k, "r2_err_pct", ".1f")
        else:
            row = {"stack": k, "t_max·J": f"{s['t_max_J']:.2f}" + _pm(unc, k, "t_max_J", ".2f")}
            if unc:
                u = unc["stacks"][k]
                row["16–84 %"] = f"{u['t_max_J_p16']:.2f}–{u['t_max_J_p84']:.2f}"
            row["max |ΔM+|"] = f"{s['max_err']:.3f}" + _pm(unc, k, "max_err", ".3f")
            row["rms |ΔM+|"] = f"{s['rms_err']:.3f}" + _pm(unc, k, "rms_err", ".3f")
        rows.append(row)
    if analysis.get("kind") == "relaxivity":
        rows.append({k: "" for k in rows[0]} | {"stack": "truth", "r1": f"{analysis['r1_true']:.3f}"}
                    | ({"r2": f"{analysis['r2_true']:.3f}"} if "r2" in rows[0] else {}))
    return rows


def plot_run(record: dict, png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .mitigation_bench.bench import THRESHOLD

    a = record["analysis"]
    unc = record.get("uncertainty", {}).get("stacks", {})
    title = f"{record['summary']['backend']}"
    if a.get("kind") == "relaxivity":
        conc = np.asarray(a["concentration_mM"])
        has_r2 = "R2" in next(iter(a["stacks"].values()))
        keys = [("R1", "T1_true", "r1")] + ([("R2", "T2_true", "r2")] if has_r2 else [])
        fig, axes = plt.subplots(1, len(keys), figsize=(6 * len(keys), 4), squeeze=False)
        for ax, (rk, tk, sk) in zip(axes[0], keys):
            ax.plot(conc, 1 / np.asarray(a[tk]), "k-", lw=2, label=f"truth ({sk} = {a[sk + '_true']:.2f})")
            for name, s in a["stacks"].items():
                yerr = unc.get(name, {}).get(f"{rk}_std")
                ax.errorbar(conc, s[rk], yerr=yerr, fmt="o--", ms=4, capsize=2, label=f"{name} ({sk} = {s[sk]:.2f})")
            ax.set(xlabel="[Gd] (mM)", ylabel=f"{rk} (1/s)", title=f"{rk} vs concentration, {title}")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(png, dpi=140)
        plt.close(fig)
        return
    tJ = np.asarray(a["tJ"])
    fig, (ax_m, ax_e) = plt.subplots(1, 2, figsize=(12, 4))
    ax_m.plot(tJ, [z[0] for z in a["noiseless"]], "k-", lw=2, label="noiseless circuit")
    ax_m.plot(tJ, [z[0] for z in a["exact"]], "k:", lw=1, label="exact")
    for name, s in a["stacks"].items():
        u = unc.get(name)
        mx = [z[0] for z in s["mplus"]]
        lbl = f"{name} (t_max·J={s['t_max_J']:.2f}" + (f" ± {u['t_max_J_std']:.2f})" if u else ")")
        if u:
            ax_m.errorbar(tJ, mx, yerr=np.asarray(u["mplus_std"])[:, 0], fmt="o--", ms=4, lw=0.8, capsize=2,
                          label=name)
            ax_e.errorbar(tJ, s["err_vs_noiseless"], yerr=u["err_vs_noiseless_std"], fmt="o-", ms=4, capsize=2,
                          label=lbl)
        else:
            ax_m.plot(tJ, mx, "o--", ms=4, lw=0.8, label=name)
            ax_e.plot(tJ, s["err_vs_noiseless"], "o-", ms=4, label=lbl)
    ax_e.axhline(THRESHOLD, color="r", ls="--", lw=0.8)
    ax_m.set(xlabel="t·J", ylabel="Mx / M0", title=f"{record['experiment'].get('model', '')} FID on {title}")
    ax_e.set(xlabel="t·J", ylabel="|M+ − M+ (noiseless)|", yscale="log", title="error vs noiseless circuit")
    for ax in (ax_m, ax_e):
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(png, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="spin-open", description="Quantum spin dynamics & MRI contrast benchmark")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("models", help="list built-in spin models").set_defaults(func=cmd_models)

    p = sub.add_parser("simulate", help="exact classical (Lindblad) FID / inversion recovery / spin echo")
    p.add_argument("model")
    p.add_argument("--sequence", choices=("fid", "ir", "echo"), default="fid")
    p.add_argument("--t-max", type=float, default=0.3, help="s")
    p.add_argument("--points", type=int, default=31)
    p.add_argument("--out", help="CSV file")
    p.add_argument("--plot", help="PNG file")
    p.set_defaults(func=cmd_simulate)

    p = sub.add_parser("compile", help="Trotter circuit cost after heavy-hex routing")
    p.add_argument("model")
    p.add_argument("--t", type=float, required=True, help="evolution time (s)")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--order", type=int, default=1, choices=(1, 2))
    p.add_argument("--family", default="heron", choices=("heron", "eagle"))
    p.set_defaults(func=cmd_compile)

    p = sub.add_parser("noisy", help="coherent-time benchmark under a synthetic device noise model")
    p.add_argument("model")
    p.add_argument("--device", default="heron", choices=("heron", "eagle"))
    p.add_argument("--p2", type=float, help="override the 2q error rate (other errors scaled alike)")
    p.add_argument("--dt", type=float, default=0.01)
    p.add_argument("--k-max", type=int, default=20)
    p.add_argument("--instances", type=int, default=3)
    p.set_defaults(func=cmd_noisy)

    hw = sub.add_parser("hw", help="IBM Quantum runs (fake_* backends run offline)")
    hsub = hw.add_subparsers(dest="hwcmd", required=True)
    hsub.add_parser("backends", help="list devices of the saved account").set_defaults(func=cmd_hw_backends)
    for name, func, hlp in (("plan", cmd_hw_plan, "build circuits and show cost; submits nothing"),
                            ("run", cmd_hw_run, "submit (real devices need --yes)")):
        p = hsub.add_parser(name, help=hlp)
        p.add_argument("--backend", default="fake_marrakesh", help="device name or fake_marrakesh/fake_fez/...")
        p.add_argument("--experiment", choices=("fid", "relaxivity"), default="fid")
        p.add_argument("--engine", choices=("sampler", "estimator"), default="sampler",
                       help="sampler: our client-side mitigation stacks; estimator: IBM's built-in mitigation")
        p.add_argument("--model", default="chain4", help="FID: spin model")
        p.add_argument("--dt", type=float, default=0.01, help="FID: Trotter step (s)")
        p.add_argument("--ks", default="0,1,2,3,4,6,8,10,12,15,20", help="FID: Trotter steps k (t = k dt)")
        p.add_argument("--order", type=int, default=1, choices=(1, 2))
        p.add_argument("--conc", default="0,0.25,0.5,0.75,1.0", help="relaxivity: concentrations (mM)")
        p.add_argument("--points", type=int, default=8, help="relaxivity: points per IR / echo curve")
        p.add_argument("--no-t2", action="store_true", help="relaxivity: skip spin echoes (r1 only)")
        p.add_argument("--shots", type=int, default=4000, help="per measured setting (split over twirls)")
        p.add_argument("--twirls", type=int, default=4)
        p.add_argument("--stacks", help="comma list from raw,RO,RO+TW+DD,RO+TW+DD+ZNE (default all)")
        p.add_argument("--seed", type=int, default=1234)
        p.set_defaults(func=func)
        if name == "run":
            p.add_argument("--bootstrap", type=int, default=200, help="resamples for shot-noise error bars")
            p.add_argument("--yes", action="store_true", help="confirm QPU usage on a real device")
            p.add_argument("--wait", action="store_true", help="block until a real-device job finishes")
            p.add_argument("--out", type=Path, default=RUNS_DIR)
    p = hsub.add_parser("fetch", help="collect a submitted job, analyse and plot")
    p.add_argument("run", help="run file written by 'hw run'")
    p.add_argument("--redownload", action="store_true", help="download the job result again (no QPU time)")
    p.add_argument("--bootstrap", type=int, default=200, help="resamples for shot-noise error bars (0: skip)")
    p.set_defaults(func=cmd_hw_fetch)
    return ap


def main(argv=None) -> int:
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
