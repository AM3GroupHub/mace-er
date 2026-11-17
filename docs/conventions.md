# Conventions

The physics and numerical conventions mace-lr fixes, and the test suite assumes.
Units: eV, Å, e. Cell rows are lattice vectors. Per graph g with N atoms,
head h.

## Energy decomposition

```
E_total = Σ_i E0_h(Z_i) + Σ_i ScaleShift_h( Σ_layers readout_l(h_i) [+ ZBL] ) + E_lr

q_i   = q̃_i + (Q_g − Σ_j q̃_j)/N          q̃ = charge head output × charge_scale
                                          Q_g = data["total_charge"][g]  (default 0)

E_lr^{3D}   = k_e [ (2π/V) Σ_{k≠0} e^{−k²/4α²}/k² |S(k)|²  −  (α/√π) Σ_i q_i²  −  π Q_g²/(2α²V) ]
              S(k) = Σ_i q_i e^{ik·r_i}
E_lr^{slab} = E_lr^{3D} + k_e · YB(M_z, Q_g)      (2π M_z²/V for Q_g = 0; Ballenegger form otherwise)
E_lr^{iso}  = k_e · ½ Σ_{i≠j} q_i q_j erf(α r_ij)/r_ij      (no self term, no background, no cutoff)

k_e = 14.399645351950541 eV·Å/e²    (= ase.units.Hartree * ase.units.Bohr, CODATA 2014)
```

* `E_lr` is the **reciprocal-space sum minus the Gaussian self term minus the
  neutralising background**, exactly what `nvalchemiops` returns, times `k_e`.
  No real-space part: the short-range network learns
  `Σ_{i<j} q_i q_j erfc(α r_ij)/r_ij` inside its cutoff. Same convention as
  deepmd-lr after its 2026-09-07 change (`deepmd_lr/lr/term.py`, module
  docstring): the bare k-sum counts each Gaussian interacting with itself, a
  smearing artefact that is positive-definite in `q²` and biases charges toward
  zero if left in.
* `E_lr` is added **after** `ScaleShiftBlock` and outside `E0`, in eV, so the
  charges are in e and the short-range remainder is `erfc(αr)/r` with unit
  prefactor.
* Charges are **projected exactly** to `Q_g`; the background term is left on,
  so `Q_g ≠ 0` is handled consistently and the conditionally convergent k-sum
  is well defined. No neutrality penalty **by default**; `--charge_shift_weight`
  adds `w · mean_g δ_g²` (or `|δ_g|`) on the projection shift
  `δ_g = (Q_g − Σ_i q̃_i)/N_g` (deepmd-lr's `ener_lr`), which pins each
  material's otherwise free raw offset (the C/Si interface lesson).
* An optional **trained charge filter** `long_range.charge_filter: [c_t, δ]`
  is applied after the projection, inside the force graph: weight
  `y = u⁴(35 − 84u + 70u² − 20u³)`, `u = clamp((|q| − c_t + δ)/(2δ), 0, 1)`
  (C³), `q'_i = y_i q_i + y_i (Q − Σ_j y_j q_j)/Σ_j y_j`; charges below
  `c_t − δ` are exactly zero and totals are kept. It is part of the model
  (buffer `lr_charge_filter`, refused on a mismatched restart); a runtime
  override (`set_charge_filter`, the calculator's `charge_filter=`) is refused
  in training.
* `α` is a model hyperparameter: stored in the checkpoint, immutable,
  identical across heads. `method` (pme | ewald | reference), mesh, spline
  order, slab and isolated settings are runtime choices (the term has no
  parameters and no buffers).
* Per-atom `E_lr` (`energy_reduction="atom"`) is folded into `node_energy`
  (decided 2026-09-18; a departure from upstream `MACELES`, whose
  `node_energy` excludes it).
* The global sign of `q` is unobservable (`E` is bilinear in `q`); report `|q|`
  and relative signs only.

## Coulomb constant

| source | value (eV·Å/e²) | rel. difference to ours |
|---|---|---|
| ours = `ase.units` default (CODATA 2014) | 14.399645351950541 | 0 |
| deepmd `ELECTROSTATIC_CONVERSION` | 14.39964535475697 | 2.0e-10 |
| torch-pme `eV_A` = ASE CODATA 2018 | 14.399645478425667 | 8.8e-9 |

Physically immaterial; fixed for comparability with deepmd-lr. The literal in
`mace_lr/units.py` is tested against `ase.units` at 1e-12 relative; the NumPy
and Madelung oracles keep an independent literal; torch-pme cross-checks pass
our `prefactor`.

## Choosing α and the mesh

* **Constraint 1 (α).** `erfc(α · r_max) ≲ 1e-3` with MACE's **per-layer
  `r_max`**, not `num_interactions × r_max`: every interaction layer shares one
  edge set, and a pair tail between atoms 1–2 cutoffs apart is representable
  only through intermediate atoms, which need not exist (a model with local
  blocks at layers 2+ sees exactly `r_max`; `mace_lr.model.receptive_hops`).
  Default
  `alpha: auto = round(2.4 / r_max, 2)` → r_max 6 → 0.40, 5 → 0.48, 4 → 0.60.
  Above 1e-3 a warning is issued, above 1e-2 the setting is refused (override
  with `allow_unsafe_alpha: true`).
* **Constraint 2 (mesh).** `h ≤ 1/(2α)` is the ceiling (1.25 Å at α = 0.4);
  the default is `mesh_spacing = min(1.0 Å, 1/(2α))`. When all training cells
  are identical, fix **`mesh_dimensions`** to `ceil(L / h)` instead, e.g. 10³
  for a 12.43 Å water box at α = 0.4. A spacing-derived
  mesh is a step function of the cell (deepmd-lr measured a 2 % virial jump);
  prefer fixed dimensions, always for NPT/stress. In simulation the
  calculator and the MD engine enlarge a fixed mesh for bigger cells
  automatically (never coarser than `1/(2α)`). Models with latent dipoles or
  induced terms use `h ≤ 1/(2.7α)` throughout ([multipoles.md](multipoles.md)).
* Expected PME accuracy at the default spacing (order 6): PME − Ewald ≈
  1e-5..1e-4 relative, **non-monotonic in mesh size**. A mesh is validated only
  by the explicit k-sum on that very mesh (`|E_pme − E_ewald|/|E_ewald| ≤ 1e-4`):
  `mace_lr_diagnose --check-mesh` ([evaluation.md](evaluation.md)).
* Spline order 6 default, hard range 3..6: `nvalchemiops` silently returns
  `−E_self` alone for order ≥ 7 (and for orders 5–6 in the 0.3.x releases).

## PME energy/gradient culling caveat (nvalchemiops 0.4.1)

Every spread/gather **energy** kernel drops stencil contributions whose 3-D
B-spline weight is ≤ 1e-8 (`nvalchemiops/math/spline.py:1293, 1355, 1450, 1843,
1908`), while the **gradient** path uses `grad_mag > 0` (`spline.py:1455-1461`).
Consequence: PME forces are the exact gradient of a function that differs from
the returned PME energy at the ~1e-7-relative level. Measured (float64, 64 unit
charges, L 12 Å, α 0.5, mesh 24³): `max|F_analytic − F_FD|` = 5e-5 (order 6) to
4e-4 (order 3) e²/Å², not vanishing as the FD step shrinks; explicit Ewald
8.9e-10. In eV/Å that is up to ~4e-4 max / ~3e-5 rms for unit charges —
negligible for training, ~10× below the PME-vs-Ewald discretisation error at
the same mesh — but:

* tight finite-difference gates use `method="reference"` (pure torch) or
  `"ewald"`; PME gets looser, documented gates;
* `tests/test_pme_physics.py::test_pme_energy_gradient_consistency_pinned` pins the
  residual in `[1e-6, 1e-3]` eV/Å as a *negative expectation*, so an upstream
  fix is noticed and nobody chases it as a mace_lr bug;
* NVE drift has a small floor; the conservation gate allows
  `|drift(0.25 fs)| < 0.02 meV/atom/ps` as an alternative to the 0.3× scaling.

Second derivatives: every training direction is
exact for PME as well as Ewald — `d/dq` of the position gradient (force loss)
and `d/dq` of the strain gradient (stress loss) match finite differences to
~1e-10 even when the cell requires grad. Only the reverse order, `d/d(cell)` or
`d/d(positions)` of the PME *charge gradient* `dE/dq` with a cell that requires
grad, is ~3e-5 relative off; training never differentiates in that order, and
`tests/test_lr_term.py` pins it in a `[1e-8, 1e-3]` band so an upstream fix is
noticed.

Other verified traps: `int64 batch_idx` raises in PME; a **zero cell gives
NaN silently**; `mesh_spacing=` sizes the mesh from `cell[0]` only; Ewald with
*detached* k-vectors gives an unphysical virial; Ewald double backward with a
non-uniform per-atom cotangent was wrong in 0.4.1 and is right since 0.5.0
(`tests/test_lr_term.py` checks it; MACE's per-system path was exact
throughout); `compute_slab_correction` uses raw unwrapped z; PME is
translation-variant at the discretisation level (rel ~6e-5 at a 10³ mesh);
`torch.jit.script` of the call fails; `torch.compile` cannot double-backward.

## torch-pme as a cross-check

`torchpme.EwaldCalculator` takes `lr_wavelength` and derives
`ns = ceil(|a_i| · (2π/λ) / 2π)` grid points per axis, then uses the FFT
frequencies of that grid, which span only ±ns/2. Its effective |k| cutoff is
therefore **half** of 2π/λ: at λ = 2π/k_cut the k-sum was 3.4e-4 eV short on a
16-charge, 12 Å cell; at λ = π/k_cut it agrees with our explicit Ewald sum to
1e-14. `tests/oracles/torchpme_ref.py` passes π/k_cut. Its real-space
part with `smearing = 1/(√2 α)` matches our `erfc(αr)/r` lattice sum to 3e-15.

## "LR share" metrics

Two different normalisations are used and must not be confused:

* `lr_share_inter = |Σ E_lr| / |Σ inter_e|` — the training metric; a sanity check at initialisation and after adding charges to a trained model;
* `lr_share_total = |mean E_lr| / |mean E_total|` — deepmd-lr parity
  (deepmd-lr's `experiments/compare_models.py`; 10.4 % for its water model), reported by `mace_lr_diagnose`.

## Stress and virial sign

MACE (`mace/modules/utils.py:41-69`) differentiates the per-graph energy with
respect to a symmetric displacement `D` applied to positions and cell and
returns

```
virials = −∂E/∂D          stress = +(1/V) ∂E/∂D
```

(division by `|det cell|` happens before the sign flip). Every
finite-difference stress gate compares **signed** components against exactly
this. The long-range term must consume `data["positions"]` (strained) and
`cell + cell @ sym(D)`; upstream `MACELES` feeds the unstrained
`GraphContext.positions/cell` and therefore has an identically zero long-range
virial.

## Dtype

float64 is the reference dtype for every test; float32 is permitted for
training (PME returns the input dtype; explicit Ewald always returns float64).
