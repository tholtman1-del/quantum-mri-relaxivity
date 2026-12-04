# Phase 2: Trotter compiler (goal G2)

Code: `src/spin_open/quantum_circuits/`. Artefacts: `results/phase2/` (`python scripts/phase2_trotter_pareto.py`).

**Validation** (`tests/test_quantum_circuits.py`, 20 tests):
- The Pauli map equals the classical Hamiltonian after endianness reversal.
- The pair gate matches `expm` exactly.
- Merged second-order circuits equal repeated steps.
- Parametric circuits bind to their numeric counterparts.
- A commuting cluster reproduces the Phase 1 engine to 1e-10 (ordering, pulses and branch averaging).
- The error-convergence ratios are 2 and 4.
- Structural costs ignore special angles.

**Compiler design.**
- Each pair coupling `xx·XX + yy·YY + zz·ZZ` has three mutually commuting terms, so it is implemented
  **exactly** as one two-qubit gate. That gate costs 3 CNOTs (KAK-optimal; Vatan–Williams template), or 2 when
  only ZZ remains (heteronuclear pairs and weak-coupling truncation).
- Pair terms are edge-coloured into parallel layers.
- Second-order Strang steps put the most expensive layer outermost, where it merges across steps, and the
  second most expensive in the middle.
- Optional problem-aware reductions: prune pairs below a coupling `cutoff`; truncate pairs with
  |Δω| ≫ coupling to ZZ (`secular_ratio`, the NMR weak-coupling approximation).
- Circuits are built with a **symbolic time `Parameter`**, so gate counts are structural: one transpile per
  structure, then bind each time point. Routing uses Qiskit Sabre on a heavy-hex lattice in the Eagle (ECR)
  or Heron (CZ) basis, keeping the best of several seeds.

**Benchmark protocol (fixed depth).** Each FID sample time `t` is its own circuit of `n` steps of size `t/n`,
sampled faster than the spectral width. The error is the NRMSE of (Mx, My) against the exact Phase 1 engine.
The mixed Gd* centre is handled by branch-averaging computational basis states. Results are noiseless, ECR
counts are routed on heavy-hex, and the threshold is NRMSE < 5 %.

| system | t·J | cheapest within 5 % (exact Hamiltonian) | with problem-aware compilation |
|---|---|---|---|
| Heisenberg chain, N = 6 | 2.0 | order 1, 8 steps: **120 ECR**, 2q-depth 48 | — |
| lactate A3X (3 T) | 1.0 | order 2, 32 steps: **387 ECR** | secular truncation, 1 step: **6 ECR** (1.2 %) |
| water–Gd*, 5 spins, all-to-all dipolar | 1.5 | order 1, 1 step: **39 ECR** (4.8 %) | 1 Hz cutoff: 9 % floor (fails) |

Chain-size scan at t·J = 2 (line topology, no SWAPs): 144 / 120 / 336 / 231–432 ECR for N = 4 / 6 / 8 / 10.
The offsets differ per N, so the step count needed is not monotonic. All points are in
`results/phase2/trotter_points.csv`, with plots `results/phase2/*_pareto.png`.

## Findings

1. **Second order is not automatically better at NISQ tolerances.** The asymptotic slopes are confirmed
   (∝Δt and ∝Δt², also unit-tested). But at the 5 % target, first order reaches the threshold with equal or
   fewer gates on most systems (chain N = 4, 6, 8 and water5). Lactate and the N = 10 chain are the exceptions. Second order dominates the Pareto front only below about
   10⁻³ NRMSE (about 2,000 ECR on water5), which is deeper than any current QPU can run coherently.
2. **Problem-aware compilation beats Trotter refinement.** For lactate, chemical-shift dispersion (±177 Hz)
   against J = 6.9 Hz makes the exact dynamics expensive to Trotterise. The weak-coupling Hamiltonian
   commutes, so it is exact in one step: **6 ECR vs 387 (65× fewer)** for 1.2 % model error. That error is
   below the threshold and below expected hardware noise.
3. **Pruning has a time-dependent cost.** Dropping sub-1 Hz dipolar pairs saves 3–4× in gates but
   accumulates error ∝ t, giving a 9 % floor at t·J = 1.5. The cutoff must be chosen per `t_max`.
4. **Topology.** Chains and the lactate star (degree 3) embed in heavy-hex with **zero SWAP overhead**
   (routed ECR = logical CNOT). The all-to-all 5-spin cluster costs about 50 % extra (26 → 39 two-qubit gates
   per step). Interaction graphs of contrast-agent clusters should be designed or pruned towards degree ≤ 3.
5. **Hardware implication for Phase 3.** At typical two-qubit error rates of about 10⁻³–10⁻², circuits
   with 40–400 ECR sit right at the edge of the noisy regime. This is the window where error mitigation has to deliver
   the targeted 2–3× extension.
