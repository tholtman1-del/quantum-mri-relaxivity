# Phase 1: classical reference engine (goal G1)

Code: `src/spin_open/classical_solver/`. Artefacts: `results/phase1/` (`python scripts/phase1_baselines.py`, `python scripts/scaling_benchmark.py`).

**Validation** (`tests/test_classical_solver.py`, 25 tests): analytic single-spin FID/IR/echo to 1e-7; the propagator and ODE
back-ends agree to 1e-8; agreement with QuTiP `mesolve` to 1e-7 on random 4-spin systems with mixed
baths; trace, Hermiticity and positivity preserved; Heisenberg singlet–triplet spectrum; dipolar and
heteronuclear forms; the lactate doublet resolves J = 6.93 Hz; relaxivity ground truth is recovered.

**Relaxivity** (input r1 = 3.7, r2 = 5.2 mM⁻¹s⁻¹, [C] = 0–1 mM):

| cluster N | fitted r1 | fitted r2 | R2 intercept (input 1/T2₀ = 0.5 s⁻¹) |
|---|---|---|---|
| 2 | 3.700 | 5.197 | 0.958 |
| 4 | 3.700 | 5.239 | 0.774 |
| 6 | 3.700 | 5.240 | 0.652 |

The raised R2 intercept is **emergent**: the infinite-temperature Gd* centre flips randomly, and its
telegraph-noise dipolar field dephases nearby protons (`~D²·T1e`, motional narrowing). It is
concentration-independent, so it shifts the intercept but leaves the slope almost unchanged. It is
diluted as more outer-sphere waters are added.

**Scaling** (FID, 50 samples, Apple-silicon laptop). `auto` uses the propagator for N ≤ 5 and the ODE above that:

| N | dim | propagator | ODE | ODE peak heap |
|---|---|---|---|---|
| 4 | 16 | 0.04 s | 0.20 s | 0.2 MB |
| 6 | 64 | 16.1 s / 512 MB | 0.56 s | 3 MB |
| 8 | 256 | — | 5.4 s | 48 MB |
| 10 | 1024 | — | 126 s | 755 MB |

The full table is in `results/phase1/scaling.md`. Runtime grows about 4–6× per added spin.

## Findings that matter for later phases

1. **Polarisation regime.** The qubit-native equilibrium is fully polarised (`p = 1`), while clinical MRI is
   thermal (`p ~ 1e-5`). The two agree for observables linear in polarisation. Nonlinear effects differ: in
   lactate at `p = 1`, T1 recovery during acquisition distorts the doublet ratio to 1.26, against 1.04 (the
   roof effect only) at `p = 1e-3`. Quantum-vs-classical comparisons must use the same `p`.
2. **Hahn echoes of homonuclearly coupled spins are not single-exponential.** In the interacting variant
   (`hh_dipolar_hz > 0`), J/dipolar modulation makes mono-exponential T2 fits meaningless. The default
   water model therefore sets the residual H–H coupling to 0 (isotropic liquid). Robust T2/r2 estimation
   for coupled networks (initial-rate or ratio estimators) is open work for Phase 3.
3. **Total-Iz symmetry.** The secular Hamiltonian commutes with total proton Iz, so inversion recovery is
   exactly mono-exponential whatever the couplings. This is a useful exact check for noisy hardware data.
