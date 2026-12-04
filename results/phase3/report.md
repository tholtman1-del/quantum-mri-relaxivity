# Phase 3 comparative error-reduction report

## A. Coherent simulation time (|ΔM+| < 5 % vs noiseless circuit), 4-spin chain

| device | raw | RO | RO+TW | RO+TW+DD | RO+TW+DD+ZNE |
|---|---|---|---|---|---|
| eagle-like t_max·J | 0.02 | 0.05 | 0.07 | 0.08 | 0.63 |
| eagle-like 2q gates at t_max | 0 | 0 | 0 | 0 | 54 |
| heron-like t_max·J | 0.17 | 0.28 | 0.29 | 0.29 | 1.21 |
| heron-like 2q gates at t_max | 9 | 18 | 18 | 18 | 108 |

## B. Threshold atlas (Heron timing): t_max·J

| p2 | RO | RO+TW+DD | RO+TW+DD+ZNE |
|---|---|---|---|
| 1e-04 | 1.26 (108 CZ) | 1.27 (108 CZ) | 6.00 (540 CZ) |
| 3e-04 | 1.09 (90 CZ) | 1.11 (99 CZ) | 6.00 (540 CZ) |
| 1e-03 | 0.59 (45 CZ) | 0.64 (54 CZ) | 5.00 (441 CZ) |
| 3e-03 | 0.28 (18 CZ) | 0.29 (18 CZ) | 1.21 (108 CZ) |
| 1e-02 | 0.09 (0 CZ) | 0.08 (0 CZ) | 0.44 (36 CZ) |

## C. Relaxivity under Eagle-like noise (truth r1 = 3.7, r2 = 5.2 mM⁻¹s⁻¹)

| paradigm | stack | r1 err % | calibrated r1 err % | r2 err % | max 2q gates |
|---|---|---|---|---|---|
| collision / fixed depth | raw | +4.07 | – | +10.63 | 6 |
| collision / fixed depth | RO | +4.07 | – | +10.63 | 6 |
| collision / fixed depth | RO+TW+ZNE | +1.53 | – | +3.63 | 6 |
| collision / fixed Δt | raw | +15.67 | – | +7.56 | 48 |
| collision / fixed Δt | RO | +15.67 | – | +7.56 | 48 |
| collision / fixed Δt | RO+TW+ZNE | +6.48 | – | +4.52 | 48 |
| native T1 (T1q +15 %) | raw | +15.00 | +0.00 | – | 0 |
| native T1 (T1q +15 %) | RO | +15.00 | +0.00 | – | 0 |
| native T1 (T1q +15 %) | RO+TW+ZNE | +15.00 | +0.00 | – | 0 |
