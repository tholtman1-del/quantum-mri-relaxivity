# Changelog

## 1.0.0 (2026-12-04): first release

The first citable release. It contains the code, data and results described in the README and the explainer video.

- **Explainer video:** a 95-second explainer for non-specialists (`media/quantum-mri-relaxivity-explainer.mp4`),
  with its HTML/SVG source and renderer in `media/explainer/`.
- **Metadata:** project URLs in `pyproject.toml`; repository URL in `CITATION.cff`.

No changes to the code or results since 0.9.0.

## 0.9.0 (2026-12-04): first public pre-release

- **Classical engine:** exact Lindblad engine (dense propagator, ODE, QuTiP back-ends) with FID, inversion
  recovery and spin echo. Includes water–Gd toy clusters, lactate and Heisenberg chains, relaxivity series and a
  scaling benchmark.
- **Trotter compiler:** first- and second-order Trotter with an exact 3-CNOT pair gate, edge-coloured layers,
  heavy-hex routing (ECR/CZ) and gate-cost vs Trotter-error Pareto fronts.
- **Noise and mitigation bench:** synthetic device noise with gate errors, idle relaxation, detuning and ZZ
  crosstalk. Mitigation covers readout correction, Pauli twirling, XY4 DD and guarded ZNE. Relaxation can be
  emulated by a collision model or by native qubit T1, with a threshold atlas.
- **IBM Quantum runner:** client-side mitigation on real or fake devices, run files with provenance and
  bootstrap uncertainties, and the `spin-open` CLI. Includes an IBM EstimatorV2 engine for comparison with
  IBM's built-in mitigation.
- **Hardware results:** five runs on `ibm_marrakesh` and `ibm_fez` covering FID repeats, IBM built-in mitigation
  and collision-model relaxivity. See `docs/phase4-hardware.md`.

Not yet included: probabilistic error cancellation (PEC), and a DD ablation for choosing DD per device.
