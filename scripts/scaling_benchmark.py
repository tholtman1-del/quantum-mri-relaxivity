"""Phase 1 scaling table: runtime & memory of the exact solvers vs. spin count (N = 2..10).

Usage:  python scripts/scaling_benchmark.py [--max-n 10] [--out results/phase1]
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from spin_open.classical_solver.benchmark import rows_to_markdown, scaling_benchmark


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--min-n", type=int, default=2)
    ap.add_argument("--max-n", type=int, default=10)
    ap.add_argument("--max-propagator-n", type=int, default=6)
    ap.add_argument("--t-final", type=float, default=0.25)
    ap.add_argument("--samples", type=int, default=50)
    ap.add_argument("--out", type=Path, default=Path("results/phase1"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = scaling_benchmark(
        ns=range(args.min_n, args.max_n + 1),
        t_final=args.t_final,
        n_samples=args.samples,
        max_propagator_spins=args.max_propagator_n,
    )
    with open(args.out / "scaling.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].as_dict()))
        w.writeheader()
        w.writerows(r.as_dict() for r in rows)
    env = {"python": platform.python_version(), "machine": platform.machine(), "platform": platform.platform()}
    md = (
        f"FID of the water-Gd toy cluster, {args.samples} samples over {args.t_final} s, [C] = 0.5 mM.\n"
        f"Environment: {json.dumps(env)}\n\n" + rows_to_markdown(rows) + "\n"
    )
    (args.out / "scaling.md").write_text(md)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for method, marker in (("propagator", "s"), ("ode", "o")):
        sel = [r for r in rows if r.method == method]
        if not sel:
            continue
        n = [r.n_spins for r in sel]
        axes[0].semilogy(n, [r.wall_s for r in sel], marker=marker, label=method)
        axes[1].semilogy(n, [r.peak_mem_mb for r in sel], marker=marker, label=f"{method} (peak heap)")
    n_all = sorted({r.n_spins for r in rows})
    axes[1].semilogy(n_all, [16 * 4**n / 2**20 for n in n_all], "k--", lw=1, label="one ρ (16·4ᴺ B)")
    axes[0].set(xlabel="spins N", ylabel="wall time (s)", title="Runtime")
    axes[1].set(xlabel="spins N", ylabel="memory (MB)", title="Memory")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.out / "scaling.png", dpi=150)
    print(md)


if __name__ == "__main__":
    main()
