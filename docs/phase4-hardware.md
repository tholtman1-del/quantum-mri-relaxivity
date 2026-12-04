# Phase 4: IBM Quantum runs (goal G5)

Code: `src/spin_open/ibm/` and the `spin-open hw …` commands. Run files: `results/phase4/runs/`.

## Pipeline

The pipeline is the same mitigation stack as Phase 3, executed on a device. All mitigation is client-side, so the
offline fake backends (`fake_marrakesh`, `fake_fez`, …) exercise exactly the hardware code path:

1. Transpile to the device ISA (`rz`, `sx`, `x`, `cz`) with one noise-aware layout shared by all time points.
2. Pauli-twirl the circuit, once per instance.
3. Fold the CZ gates for zero-noise extrapolation (ZNE), at scales 1/3/5.
4. Pad with XY4 dynamical decoupling (DD) at the device's own gate durations. Heron has no native Y, so each Y is
   emitted as `rz(π)·x`.
5. Measure in the X and Y bases.
6. Run everything as one SamplerV2 job (job mode; the Open Plan has no sessions). A job needs one shot count for
   all circuits, so untwirled circuits are repeated once per twirl instance.
7. Apply per-qubit readout correction from |0…0⟩ and |1…1⟩ calibration circuits.
8. Average over twirl instances, then extrapolate with the guarded ZNE from Phase 3.

## Run files and reproducibility

Each run is one JSON file. It holds:
- the experiment definition and the plan metadata (layout, stacks, circuit index);
- the job id and the measured bitstring counts of every circuit;
- the QPU usage;
- the provenance: package versions, and the device calibration of the used qubits at submission time (T1, T2,
  readout, single-qubit and CZ errors).

Analysis is a pure function of that file (`spin-open hw fetch <file>`). Older files can be completed with
`--redownload`, which uses no QPU time.

**Uncertainties.** These come from a parametric bootstrap. Every circuit's counts, including the readout
calibration, are resampled 200 times, and each resample is decoded and analysed like the measured data. This
captures shot noise only. Device drift between runs is not included; it needs repeated runs.

## Default experiment

The 4-spin Heisenberg chain FID at t·J = 0–2: 11 points, first-order Trotter, Δt·J = 0.1, up to 180 CZ.
It uses 360 circuits and 360k shots. The estimated cost is about 1.6 QPU-minutes; the measured cost was 101 s.

## Results

### Offline validation (`fake_marrakesh`, 7 points to t·J = 1.5)

| stack | raw | RO | RO+TW+DD | RO+TW+DD+ZNE |
|---|---|---|---|---|
| t_max·J | 0.72 | 0.81 | 0.48 | **1.38** |

The fake noise models have no ZZ crosstalk or quasi-static detuning, so DD can only add pulse errors offline.

### Hardware runs, 2026-12-04 (Heron r2 devices, 4-spin chain FID unless noted)

Five runs used 490 s of QPU time in total. Run files and plots are in `results/phase4/runs/`, and every file
records the device calibration of its qubits.

| run | device, qubits | CZ error (10⁻³) | QPU s |
|---|---|---|---|
| A | `ibm_marrakesh` 52–55, 14:46 | 1.2–1.5 | 101 |
| B | `ibm_fez` 101/116/120/121, 15:18 | 1.6–2.0 | 99 |
| C | `ibm_marrakesh` 52–55, 15:28 (repeat of A) | 1.2–1.5 | 101 |
| D | `ibm_marrakesh` 52–55, IBM EstimatorV2 built-in mitigation | 1.2–1.5 | 80 |
| E | `ibm_marrakesh` 53/54/135/139, relaxivity | 0.9–1.2 | 109 |

#### FID: RMS error of M+ against the noiseless circuit over t·J ≤ 2 (± 1σ shot noise)

| stack | A marrakesh | C marrakesh (repeat) | B fez |
|---|---|---|---|
| raw | 0.181 ± 0.002 | 0.175 ± 0.003 | 0.104 ± 0.002 |
| RO | 0.181 ± 0.003 | 0.172 ± 0.003 | 0.088 ± 0.003 |
| RO + TW + DD | 0.128 ± 0.003 | 0.113 ± 0.003 | 0.125 ± 0.003 |
| RO + TW + DD + ZNE | **0.062 ± 0.004** | **0.051 ± 0.004** | 0.082 ± 0.004 |
| IBM Estimator (TREX + TW + DD + ZNE), run D | 0.065 ± 0.020 | | |

The max errors follow the same pattern: 0.31 → 0.10 (A), 0.31 → 0.08 (C) and 0.13 → 0.12 (B). t_max·J with
the full stack was 0.60 (A) and 0.50 (C), against 0.16 and 0.11 raw. The 16–84 % ranges are wide (0.20–0.61 and
0.17–0.48), because the error curve runs close to the 5 % threshold.

#### Relaxivity (run E): collision model, 4 concentrations × 6 IR + 6 echo points, 2 water protons

| stack | r1 (truth 3.700) | r1 error | r2 (truth 5.200) | r2 error |
|---|---|---|---|---|
| raw | 3.58 ± 0.24 | −3.3 ± 6.5 % | 4.47 ± 0.33 | −14.0 ± 6.4 % |
| RO | 3.58 ± 0.24 | −3.4 ± 6.5 % | 4.27 ± 0.31 | −17.9 ± 6.0 % |
| RO + TW + DD | 3.86 ± 0.27 | +4.2 ± 7.4 % | 5.01 ± 0.38 | −3.6 ± 7.3 % |
| RO + TW + DD + ZNE | 3.71 ± 0.32 | +0.2 ± 8.7 % | 5.05 ± 0.47 | −2.9 ± 9.0 % |

These fits use the τ > 0 points only (see the fitting rule in `RelaxivityExperiment`). The first analysis also
included the τ = 0 points and gave r1 +11 to +17 % and r2 +41 to +62 %, with mitigation making it worse. The
τ = 0 circuits compile to 0 CZ, while every other point has 6 (IR) or 12 (echo). On hardware they therefore
miss a constant error that all other points pay. That error does not change with ZNE noise scale, so it does
not come from the CZ gates; the mid-circuit ancilla reset is the likely source. The design assumption (one
gate structure per series) was broken by the transpiler, and the rule restores it. Both analyses are kept in
the run file.

### Findings

1. **Our mitigation stack reproduces on the same device but does not generalise.** On `ibm_marrakesh` it
   reduced the RMS error 2.9× and 3.4× in two runs 40 min apart (0.181 → 0.062, 0.175 → 0.051). On `ibm_fez`
   it gave only 0.104 → 0.082. Twirling + DD made fez worse (0.088 → 0.125 against RO alone): the extra DD
   pulses cost more than they correct on those qubits. ZNE then extrapolates from that worse start. DD should
   be selected per device; this needs a TW-only/DD-only ablation.
2. **The raw quality of a device does not predict the mitigated quality.** Fez was better unmitigated (0.104
   vs 0.18), and marrakesh was better mitigated (0.05–0.06 vs 0.08).
3. **IBM's built-in mitigation matches ours on marrakesh.** Its RMS was 0.065 ± 0.020 against 0.062 ± 0.004
   and 0.051 ± 0.004, at slightly lower QPU cost (80 s vs 101 s). Its reported uncertainties are about 5×
   larger.
4. **Hardware relaxivity is consistent with the truth once the fit respects the fixed-depth design.** All stacks
   recover r1 within 1σ (about ±7–9 %). For r2, raw is 2σ low (−14 ± 6 %) and mitigated is consistent with the
   truth (−3 ± 9 %). One run with 2,000 shots per setting cannot show that mitigation improves r1; that needs
   about 4× more shots.
5. **The coherent-time metric t_max is too noisy to be a headline number.** Its 16–84 % ranges span a factor
   of 2–3. RMS and max errors are reproducible to ± 0.004 and ± 0.01.
6. **The synthetic Heron-like noise model (Phase 3) predicted marrakesh's unmitigated limit** (t·J 0.17 vs
   0.11–0.16 measured). IBM's fake backend was 4–5× too optimistic.
7. **Readout correction barely matters on marrakesh** (under 1 % effect). On fez, one qubit had 6.8 % readout
   error and RO helped (0.104 → 0.088).

## Not yet done

- A TW-only/DD-only ablation, to choose DD per device.
- More shots for relaxivity (about 4×), to resolve the effect of mitigation on r1.
- 6–8 spin chains.
- Probabilistic error cancellation. IBM's runtime offers it (`resilience.pec_mitigation`), but its
  noise-learning step needs more QPU time than the Open Plan's 10 min/month.
