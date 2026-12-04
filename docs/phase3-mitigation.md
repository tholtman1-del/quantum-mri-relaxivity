# Phase 3: noise models, mitigation and relaxation paradigms (goals G3, G4)

Code: `src/spin_open/mitigation_bench/`. Artefacts: `results/phase3/` (`python scripts/phase3_mitigation.py`, about 20 min; `--quick` about 1.5 min).

**Noise model (qiskit-aer, density matrix, exact expectation values).**
- Gate noise: 2q and 1q depolarising, plus thermal relaxation during gates.
- Coherent errors: ZZ over-rotation after each 2q gate (the target of twirling). Quasi-static qubit detuning
  and always-on ZZ crosstalk between coupled qubits accrue on explicitly scheduled idle windows (the targets of
  XY4 DD).
- The scheduler emits every noise term explicitly, in time order. So it reproduces both XY4 refocusing ZZ
  against a static neighbour and the failure of synchronous XY4 on two coupled idle qubits (both tested).
- Idle T1/T2, and symmetric readout error.
- Presets `EAGLE_LIKE` (ECR 600 ns) and `HERON_LIKE` (CZ 70 ns). All values are synthetic and representative.

**Mitigation stack.**
- Readout correction (RO).
- Pauli twirling (TW), using Qiskit `pauli_twirl_2q_gates`.
- XY4 DD inserted by an ASAP scheduler.
- ZNE: local 2q-gate folding, scales 1/3/5, Mitiq `ExpFactory`/`RichardsonFactory`. The exponential fit is
  guarded. It is used only on data consistent with a decay to 0 (one sign, magnitude decreasing with scale).
  Otherwise the linear fit is used, and results are clipped to the observable's bound.
- Circuits are routed on heavy-hex and compacted to their active qubits.

**Relaxation paradigms (G3).**
- (b) *Collision model*: ancilla-reset circuits implement amplitude damping, generalised amplitude damping and
  dephasing. They are exact per step and converge to the Lindblad engine at first order (tested).
- (a) *Native*: the qubit's own T1 plays the spin's T1 via rescaled delays.

Full tables are in `results/phase3/report.md`; plots are `results/phase3/{A,B,C}_*.png`. t_max is the
interpolated time at which the error crosses 5 %, so it resolves below the Δt·J = 0.1 grid.

| result | number |
|---|---|
| Coherent time t_max·J (\|ΔM\| < 5 % vs the noiseless circuit), Heron-like | RO 0.28 → **full stack 1.21** (4.2×) |
| Same, Eagle-like | RO 0.05 → **full stack 0.63** |
| Atlas: extension from ZNE at p2 = 1e-3 / 3e-3 / 1e-2 | 0.59→5.00 (8.5×) / 0.28→1.21 (4.3×) / 0.09→0.44 (4.9×) |
| Atlas: p2 ≤ 3e-4 | unmitigated plateau t·J ≈ 1.1–1.3; ZNE 6.0 (hits the window) |
| r1 / r2 error, collision paradigm, fixed depth (6 ECR) | raw +4.1 % / +10.6 % → mitigated **+1.5 % / +3.6 %** |
| r1 / r2 error, collision paradigm, fixed Δt (≤48 ECR) | raw +15.7 % / +7.6 % → mitigated +6.5 % / +4.5 % |
| r1, native paradigm, T1q miscalibrated by 15 % | raw +15 % → **0.0 %** after [C] = 0 calibration |

## Findings

1. **The G4 target (2–3×) is met, almost entirely by ZNE** (4.2× on Heron-like noise, 4.3–8.5× across the atlas
   for p2 ≥ 1e-3). TW and DD add ≤ 0.05 t·J even with ZZ crosstalk modelled. In this compact 4-qubit layout, coupled
   neighbours are either busy together or idle together. Synchronous XY4 cannot refocus ZZ between two idle
   neighbours, so staggered DD is the obvious follow-up.
2. **The ZNE guard matters more than the extrapolation model.** Unguarded, one bad exponential fit at t·J = 1.7
   (p2 = 1e-3) cut t_max from 5.0 to 1.6. Mx and My components are often not a clean decay across noise scales,
   so about two thirds of exponential extrapolations in that run fell back to linear.
3. **On Eagle-class timing, decoherence during gates sets the limit.** One Trotter step (9 ECR × 600 ns ≈ 5 µs)
   costs about 3.5 % transverse coherence against T2q = 150 µs, so the 5 % threshold is crossed within the first
   step whatever the gate fidelity. The unmitigated atlas plateau at low p2 (t·J ≈ 1.2) is the same floor.
   Below p2 ≈ 1e-3, better T2 or faster gates matter more than gate fidelity.
4. **Relaxivity slopes are more robust than the curves themselves** (spec novelty 2). Fixed-depth circuits share
   the same noise at every τ and [C], so the bias mostly cancels in the slope. Readout correction has no effect
   on relaxivity, because the 3-parameter IR fit absorbs it.
5. **Native relaxation reproduces r1 only by construction, and cannot emulate r2.** In the native paradigm each
   concentration's T1 is encoded in the delay lengths (`tau·T1q/T1_spin`). A device can therefore only return its
   own qubit T1, and the zero-concentration ("phantom") calibration rescales that out exactly. The near-perfect
   r1 is a consistency check of the delay schedule, not a test of the hardware. On a device it would only measure
   qubit-T1 stability, so it is not run on hardware. The emulated T2/T1 ratio is fixed by the hardware. The
   collision model is fully programmable, at a cost of about 4 two-qubit gates per spin per step; it is the
   paradigm tested on hardware.

## Open items

1. **Probabilistic error cancellation (PEC), listed in the project plan, is not implemented.** It needs a learned
   sparse Pauli-Lindblad noise model per layer.
2. **Staggered DD** (offset XY4 on neighbouring idle qubits) is needed to show DD's benefit against ZZ crosstalk.
3. **ZNE on |M+| instead of on Mx and My separately** would keep the exponential model valid more often.
