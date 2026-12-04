# Physics model and conventions

Rotating-frame Heisenberg–Zeeman–dipolar Hamiltonian (`ω`, `D` in rad/s; `J` in Hz):

```
H = Σ_i ω_i Iz_i + Σ_{i<j} 2π J_ij (I_i·I_j) + Σ_{i<j} D_ij (3 Iz_i Iz_j − I_i·I_j)
```

For heteronuclear pairs (proton–paramagnetic centre) the flip-flop terms are non-secular and dropped:
`2πJ IzIz + 2D IzIz`.

Relaxation is a local Lindblad master equation:

| channel | jump operator | rate |
|---|---|---|
| T1 (toward equilibrium polarisation `p`) | `|0⟩⟨1|` and `|1⟩⟨0|` | `(1+p)/2T1`, `(1−p)/2T1` |
| pure dephasing | `σz` | `(1/T2 − 1/2T1)/2` (requires `T2 ≤ 2T1`) |

## Conventions (read these before writing circuits)

- **Ordering:** spin 0 is the most-significant tensor factor. **Qiskit is little-endian**, so reverse
  the order when comparing states.
- `|0⟩` = spin-up = equilibrium for `p = 1`.
- **Pulses:** `R = exp(−iθ(cosφ Ix + sinφ Iy))`. `90_y` takes +z to +x; `90_x` takes +z to −y.
  Signal `M+ = Mx + iMy`; offset `+ν` appears at `+ν` in the spectrum.
- **Magnetisation** is reported as `M/M0`, normalised per observed spin by the equilibrium polarisation.

## Toy systems (`classical_solver.models`)

| model | spins | what it is for |
|---|---|---|
| `single_spin` | 1 | analytic reference (Bloch equations) |
| `water_gd_cluster(n, C)` | 1 Gd* centre + n−1 water ¹H | contrast-agent physics; fast-exchange `1/T1 = 1/T1₀ + r1[C]` with known ground truth, geometry-derived dipolar couplings (∝ P2(cosθ)/r³), pseudo-contact shifts |
| `lactate()` | 4 (A3X) | metabolite J-network; shifts/J from Govindaraju et al., *NMR Biomed.* 2000 |
| `heisenberg_chain(n)` | n | scalable, generic interacting benchmark |

All parameters are synthetic or representative public-literature values (clean-room, no clinical or vendor data).
