# quantum-mri-relaxivity

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24839978.svg)](https://doi.org/10.5281/zenodo.24839978)

[![Watch the 95-second explainer video](media/explainer-poster.jpg)](media/quantum-mri-relaxivity-explainer.mp4)

**[▶ Watch the explainer video (1 min 35 s)](media/quantum-mri-relaxivity-explainer.mp4)**. It explains the project
for people with no physics background. The video's source is in [`media/explainer/`](media/explainer/).

A personal research project. Not affiliated with or endorsed by any company or institution.

**Quantum spin dynamics & contrast-agent simulation for MRI.** This is an open benchmark of how well today's noisy
quantum computers can reproduce the magnetisation dynamics of small coupled nuclear-spin systems: free induction
decay (FID), T1 and T2 relaxation, and contrast-agent relaxivity. Each run is measured against an exact classical
(Lindblad master-equation) reference.

Error mitigation is part of the benchmark: readout correction, Pauli twirling, XY4 dynamical decoupling and
zero-noise extrapolation (ZNE).

What is included:

- an exact classical engine for 2–10 spins, with toy water–Gd(III) contrast-agent clusters and a lactate model;
- a Trotter compiler for IBM heavy-hex devices, with gate-cost versus accuracy trade-offs;
- a noise-and-mitigation benchmark with synthetic device noise models;
- a runner for IBM Quantum hardware, with uncertainty estimates and full run provenance.

## Key results

**On real hardware** (IBM Heron r2, 4-spin chain FID up to 180 CZ gates; RMS error of M+ against the ideal
circuit over t·J ≤ 2, ± 1σ shot noise):

| | ibm_marrakesh, run 1 | ibm_marrakesh, run 2 | ibm_fez |
|---|---|---|---|
| raw | 0.181 ± 0.002 | 0.175 ± 0.003 | 0.104 ± 0.002 |
| full stack (readout + twirling + DD + ZNE) | **0.062 ± 0.004** | **0.051 ± 0.004** | 0.082 ± 0.004 |
| IBM's built-in mitigation (same circuits) | 0.065 ± 0.020 | | |

- **Mitigation gains depend on the device.** The 3× reduction reproduced on `ibm_marrakesh` but not on
  `ibm_fez`, where dynamical decoupling added more error than it removed.
- **Relaxivity measured on hardware** (collision-model relaxation, 2 water protons, 4 concentrations) is
  consistent with the truth: mitigated r1 is +0.2 ± 8.7 % and r2 is −2.9 ± 9.0 %. This holds only once the fit
  excludes the structurally different τ = 0 circuits; see [Phase 4](docs/phase4-hardware.md).

Other findings:

- **Problem-aware compilation beats Trotter refinement.** The weak-coupling form of lactate needs 6 two-qubit gates
  instead of 387, for 1.2 % model error. See [Phase 2](docs/phase2-trotter.md).
- **A synthetic noise model with idle and coherent errors predicted the unmitigated hardware limit.** IBM's
  offline fake backend was 4–5× too optimistic. See [Phase 3](docs/phase3-mitigation.md) and
  [Phase 4](docs/phase4-hardware.md).

## Install

The project is `quantum-mri-relaxivity`. Its Python package is `spin_open` and its command is `spin-open`.

```bash
uv venv --python 3.12 && source .venv/bin/activate     # or python -m venv .venv
uv pip install -e ".[dev]"                             # core + QuTiP + Qiskit/Aer/Mitiq/IBM runtime + pytest/ruff
# notebooks: uv pip install -e ".[notebooks]"
pytest -q
```

For real IBM devices, save your account once. It is stored in `~/.qiskit`; never put the key in this
repository.

```python
from qiskit_ibm_runtime import QiskitRuntimeService
QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token="<your API key>", set_as_default=True)
```

## Command line

```bash
spin-open models                                           # built-in spin systems
spin-open simulate lactate --sequence fid --plot fid.png   # exact Lindblad reference (fid | ir | echo)
spin-open compile chain4 --t 0.05 --steps 5                # Trotter circuit cost after heavy-hex routing
spin-open noisy chain4 --device heron --k-max 20           # coherent-time benchmark, synthetic noise
spin-open hw backends                                      # devices on your saved IBM account
spin-open hw plan --backend ibm_marrakesh                  # circuits + estimated QPU seconds; submits nothing
spin-open hw run  --backend fake_marrakesh                 # offline: runs now, writes results/phase4/runs/*
spin-open hw run  --backend ibm_marrakesh --yes            # real device: uses QPU time, needs --yes
spin-open hw fetch results/phase4/runs/<run>.json          # collect a submitted job, analyse, plot
```

## Notebooks

The notebooks in `notebooks/` are saved with their outputs.

- `01_classical_reference`: FID, T1/T2 and relaxivity, plus the lactate spectrum.
- `02_trotter_and_noise`: circuit cost, and coherent time under Heron-like noise.
- `03_ibm_hardware`: the hardware pipeline on an offline fake device.

## Python quick start

```python
import numpy as np
from spin_open.classical_solver import (
    water_gd_cluster, simulate_inversion_recovery, fit_inversion_recovery, relaxivity_series,
)

sys = water_gd_cluster(4, concentration_mM=0.5)    # spin 0 = Gd centre, spins 1-3 = water 1H
ir = simulate_inversion_recovery(sys, np.linspace(0, 2, 30))
print(fit_inversion_recovery(ir.t, ir.mz)["T1"])    # 0.4580 s  (= 1/(1/3.0 + 3.7*0.5))

series = relaxivity_series(lambda c: water_gd_cluster(4, c), [0, 0.25, 0.5, 1.0])
print(series.table())                               # r1 = 3.700, r2 ≈ 5.24 mM⁻¹s⁻¹

from spin_open.quantum_circuits import TrotterCompiler, route
comp = TrotterCompiler(water_gd_cluster(5, 0.5, hh_dipolar_hz=10.0), order=2)
circ, t = comp.parametric_evolution(n_steps=4)      # symbolic total time t
hw, metrics = route(circ, "heron")                  # heavy-hex, CZ basis, best Sabre seed
```

## Reproducing the results

```bash
python scripts/phase1_baselines.py       # curves, fits, relaxivity, lactate spectrum (~1.5 min)
python scripts/scaling_benchmark.py      # runtime/memory table N = 2..10 (~3 min)
python scripts/phase2_trotter_pareto.py  # Trotter error vs Δt, gate-count Pareto fronts (~2 min)
python scripts/phase3_mitigation.py      # noise and mitigation report (~20 min; --quick ~1.5 min)
spin-open hw run --backend ibm_marrakesh --yes   # hardware FID (~100 s of QPU time)
```

## Documentation

- [Physics model and conventions](docs/physics.md): read this before writing circuits. It covers spin ordering vs
  Qiskit, pulse phases and polarisation.
- [Phase 1: classical engine](docs/phase1-classical.md): validation, relaxivity, scaling.
- [Phase 2: Trotter compiler](docs/phase2-trotter.md): compiler design and Pareto fronts.
- [Phase 3: noise and mitigation](docs/phase3-mitigation.md): noise model, mitigation stack, relaxation paradigms.
- [Phase 4: IBM hardware](docs/phase4-hardware.md): pipeline, provenance, hardware results.

## Package layout

| module | contents |
|---|---|
| `spin_open.classical_solver` | spin systems, Lindblad solver (dense propagator / ODE / QuTiP), pulse sequences, fits, relaxivity |
| `spin_open.quantum_circuits` | Pauli mapping, Trotter compiler (1st/2nd order), heavy-hex routing, Trotter benchmarks |
| `spin_open.mitigation_bench` | synthetic device noise, timeline scheduler, twirling / folding / ZNE, collision-model relaxation |
| `spin_open.ibm` | IBM Quantum execution: plans, client-side mitigation, decoding, bootstrap uncertainties |
| `spin_open.cli` | the `spin-open` command |

## Limitations

- **Few hardware runs.** There are four FID runs and one relaxivity run, on two devices in one afternoon. Mitigation
  gains differed between the devices. Relaxivity uncertainties are ±7–9 %.
- **Probabilistic error cancellation (PEC)** is in the original project plan but not implemented.
- **All spin-system parameters are synthetic or representative literature values.** There is no clinical or vendor
  data. The water–Gd cluster is a toy model built to have a known ground truth.

## Citing

Archived on Zenodo: [doi:10.5281/zenodo.24839978](https://doi.org/10.5281/zenodo.24839978). This DOI covers all
versions and resolves to the latest one. Version 1.0.0 is
[doi:10.5281/zenodo.24839981](https://doi.org/10.5281/zenodo.24839981). Citation metadata is in `CITATION.cff`;
GitHub's "Cite this repository" button uses it.

## License

Apache-2.0 (see `LICENSE`).
