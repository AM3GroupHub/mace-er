# Phase 1 measurements (2026-09-18, GB10 sm_121, mace-lr env)

Numbers behind the Phase 1 gates, measured with `pytest tests/test_lr_term.py
tests/test_isolated_term.py tests/test_pme_physics.py --runslow` and the
`scripts`-free probes in the session log. float64 unless stated; "oracle" is
the NumPy k-sum in `mace_lr/lr/reference/ewald_numpy.py`.

| Gate | Quantity | Measured |
|---|---|---|
| T1.1 | PME 32³ order 6 vs oracle, 16 random charges, 12 Å, α 0.5 | rel 1.0e-7 |
| T1.1 | explicit Ewald (accuracy 1e-8) vs oracle | rel 5.7e-14 |
| T1.1 | pure-torch `reference` (accuracy 1e-8) vs oracle | rel 2.1e-9 |
| T1.3 | Madelung constant from real (erfc) + reciprocal, NaCl 64 atoms, α 0.5 | PME rel 4.8e-15, reference 2.7e-13 |
| T1.4 | single ion in 10 Å cube vs oracle with background (PME / Ewald) | rel 1.6e-7 / 8.7e-13; without background the oracle is 4.4 % off |
| T1.8 | charge-response force (attached vs detached charges), toy head | 0.75 eV/Å (gate > 0.1) |
| T1.9 | strain derivative −∂E/∂D vs FD, triclinic 8 atoms | reference 9e-10, Ewald 2.4e-9, PME 1.4e-7 eV |
| T1.9 | stress-loss d/dq vs FD (PME 32³ / 64³ / Ewald) | rel 3.3e-10 / 1.7e-10 / 5.8e-10 |
| T1.12 | periodic − isolated, 8-charge cluster, Ewald accuracy 1e-10 | −2.384e-3 eV (L 80), −2.968e-4 eV (L 160): ratio 8.03 |
| T1.16 | PME + Yeh–Berkowitz over L_open 40/80/160 Å, 14 Å in-plane dipolar slab | spread 1.6e-5 eV; uncorrected drifts 10 % |
| T1.16 | charged slab (Ballenegger form), rigid 5 Å normal shift / wrapped-slab unwrap | 4.6e-13 / 4.6e-13 eV |
| T1.17 | 10×192 atoms, 10³ mesh, E + F(create_graph) + force-loss backward | PME f64 20.0 ms, f32 9.4 ms; Ewald (accuracy 1e-6) f64 13.8 ms |
| T1.17 | same with the strain derivative (stress training) | PME f64 26.4 ms, f32 15.8 ms; Ewald 19.0 ms |
| T1.18 | max\|F_analytic − F_FD\| PME 24³ order 6, 64 unit-variance charges (culling defect) | in [1e-6, 1e-3] eV/Å band (pinned); Ewald ≤ 1e-8 |
| T1.14 | torch-pme full Coulomb − our erfc sum vs our term (λ = π/k_cut) | Ewald rel ≤ 1e-6, PME 32³ ≤ 1e-5 (pass); at λ = 2π/k_cut torch-pme is 3.4e-4 eV short |

Deviations from PLAN.md thresholds, all documented in the tests:

* T1.8 at a 10³ mesh on 10–11 Å cells (h ≈ 1/(2α)) the force-loss gradient
  differs from the exact reference by 1.1e-3 relative (plan assumed 1e-4);
  self-consistency with its own finite differences is 1e-6 for every method.
* T1.7 PME second derivatives are exact only with the cell fixed; with a cell
  that requires grad, `d/d(cell)` of the PME *charge gradient* is ~3e-5 off
  (pinned in `[1e-8, 1e-3]`). The training directions — `d/dq` of the force
  and of the strain gradient — are exact to 1e-10 (rows T1.9 above).
