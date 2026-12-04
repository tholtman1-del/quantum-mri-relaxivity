"""Runtime and memory scaling of the exact classical solvers versus spin count."""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import asdict, dataclass

import numpy as np

from .lindblad import LindbladSolver
from .models import water_gd_cluster
from .sequences import simulate_fid

COMPLEX_BYTES = 16


@dataclass
class ScalingRow:
    n_spins: int
    dim: int
    method: str
    wall_s: float
    peak_mem_mb: float
    rho_mb: float
    liouvillian_dense_mb: float
    rhs_evals: int

    def as_dict(self) -> dict:
        return asdict(self)


def scaling_benchmark(
    ns=range(2, 11),
    methods=("propagator", "ode"),
    t_final: float = 0.25,
    n_samples: int = 50,
    concentration_mM: float = 0.5,
    max_propagator_spins: int = 6,
    builder=None,
    verbose: bool = True,
) -> list[ScalingRow]:
    """Time an FID simulation of the water-Gd toy cluster for each N and method.

    ``peak_mem_mb`` is the Python-heap peak (tracemalloc, includes NumPy/SciPy
    buffers) during the run, including operator construction.
    """
    builder = builder or (lambda n: water_gd_cluster(n, concentration_mM))
    times = np.linspace(0, t_final, n_samples)
    rows = []
    for n in ns:
        for method in methods:
            if method == "propagator" and n > max_propagator_spins:
                continue
            system = builder(n)
            tracemalloc.start()
            t0 = time.perf_counter()
            solver = LindbladSolver(system, method=method, max_propagator_spins=max_propagator_spins)
            simulate_fid(system, times, solver=solver)
            wall = time.perf_counter() - t0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            d = system.dim
            row = ScalingRow(
                n_spins=n,
                dim=d,
                method=method,
                wall_s=wall,
                peak_mem_mb=peak / 2**20,
                rho_mb=d * d * COMPLEX_BYTES / 2**20,
                liouvillian_dense_mb=d**4 * COMPLEX_BYTES / 2**20,
                rhs_evals=solver.n_rhs_evals,
            )
            rows.append(row)
            if verbose:
                print(f"N={n:2d} {method:10s} {wall:9.3f} s  peak {row.peak_mem_mb:9.1f} MB", flush=True)
    return rows


def rows_to_markdown(rows: list[ScalingRow]) -> str:
    out = [
        "| N | dim | method | wall (s) | peak heap (MB) | ρ (MB) | dense Liouvillian (MB) | RHS evals |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        out.append(
            f"| {r.n_spins} | {r.dim} | {r.method} | {r.wall_s:.3f} | {r.peak_mem_mb:.1f} | "
            f"{r.rho_mb:.3g} | {r.liouvillian_dense_mb:.3g} | {r.rhs_evals} |"
        )
    return "\n".join(out)
