# Latent dipoles, quadrupoles, induced charges and induced dipoles

mace-lr can add four terms to the latent charges, after Kim, King, Park,
Savoj, Hamel, Wang and Cheng, *Polarizable atomic multipoles for learning
long-range electrostatics*, arXiv:2605.05746 (2026). Each is optional and off
by default; a model without them is a charge-only model, unchanged.

| suffix | term | block | what it adds |
|---|---|---|---|
| `-u` | latent dipoles | `dipole_net` | a dipole `u_i` per atom, read from the l = 1 features |
| `-Q` | latent quadrupoles | `quadrupole_net` | a traceless quadrupole `Q_i` per atom, read from the l = 1 features (and the l = 2 features when the model has them) |
| `-iq` | induced charges | `induced_charge` | `Δq_i = −κ_i (Φ_i − μ_g)`, with a learned inverse hardness `κ_i ≥ 0` |
| `-iu` | induced dipoles | `induced_dipole` | `Δu_i = α_i E_i`, with a learned polarizability `α_i`: one number per atom (isotropic) or a symmetric 3 × 3 tensor (anisotropic) |

The paper's names combine them: `-uiu` is dipoles plus induced dipoles,
`-uiqiu` dipoles and both induced terms, `-uQ` dipoles and quadrupoles. With
a polarizability the model gives the system's electronic polarizability
frame by frame, and from it Raman spectra; with dipoles or induced terms its
Born charges gain a dipole part.

## The model

The long-range energy is the Ewald sum of the charges and the point dipoles
together, with the same `α`, mesh, slab correction and isolated sum as the
charge-only term. `Φ_i = ∂E_lr/∂q_i` (V) and `E_i = −∂E_lr/∂u_i` (V/Å) are
the potential and field of the fixed `q` and `u` at each atom, smooth part
only (the `erf(αr)/r` kernel; the rest lies inside the short-range network,
as for the energy). With quadrupoles the sum also takes a point quadrupole
`Q_i` per atom. `Q` is the paper's traceless second moment, `Q = ∫ (r r −
r²/3 I) ρ` (its Eq. 6, without Buckingham's factor 3/2). The field gradient
`∇E_i = −2 ∂E_lr/∂Q_i` (V/Å²) is reported as its traceless part, the only
part a traceless `Q` couples to. Quadrupoles carry no dipole moment, so they
enter the polarization and the Born charges only through the `Φ` and `E`
that drive the induced terms. The induced terms are the paper's linear
response, not self-consistent: the induced moments feel the fixed moments
only and do not enter the sum.

```
E_total = E_sr + E_lr(q, u, Q) + U_iq + U_iu
U_iq = −½ Σ_i κ_i (Φ_i − μ_g)²,   μ_g = Σ_{j∈g} κ_j Φ_j / Σ_{j∈g} κ_j
U_iu = −½ Σ_i E_i · α_i E_i
```

`μ_g` makes the induced charges of each structure `g` sum to zero, so
`Σ (q + Δq)` equals the total charge in every frame, and `Δq` does not
depend on where the potential's zero is. It is the minimum of the paper's
own energy under that constraint and needs `κ ≥ 0`, which the model ensures
by squaring its readout. `induced_charge.neutral: false` gives the paper's
`Δq = −κΦ` instead.

Where mace-lr departs from the paper's code: the latent charges are
projected onto the total charge (as in every mace-lr model); `Δq` is neutral
by default; the reciprocal sum is converged (PME, or the explicit sum) rather
than truncated at `|k| ≤ π Å⁻¹`; and the `u`, `κ` and `α` readouts are
trained. (The paper's code, `ChengUCB/mace` at `0e868db`, leaves them out
of the optimiser, so they keep their initial weights.
`--lr_params_factors '{"multipoles_lr_factor": 0.0}'` freezes them here for
a like-for-like comparison.)

## Configuration

Four blocks in the `long_range` block ([training.md](training.md)), shown
with their defaults; an empty mapping `{}` switches a term on with them:

```yaml
dipole_net:     {dipole_scale: 0.1}
quadrupole_net: {quadrupole_scale: 0.1, quadrupole_irreps: auto}
induced_charge: {kappa_scale: 0.01, neutral: true, positive: true}
induced_dipole: {alpha_scale: 0.01, anisotropic: true, alpha_irreps: 0e+1o+2e,
                 alpha_1o_weights_positive: false, positive: false}
```

| key | meaning |
|---|---|
| `dipole_scale`, `quadrupole_scale`, `kappa_scale`, `alpha_scale` | multiply the readouts, like `charge_scale`; fixed for the life of the model |
| `quadrupole_irreps` | the parts of `Q`: `1o` (`Σ_c w_c v_c ⊗ v_c` over vector channels, the paper's code's linear block) and `2e` (one `1x2e` readout, needs `2e` in the hidden irreps). `auto` takes every part the features allow; `1o`, `2e` or `1o+2e` fixes them. The sum is made traceless |
| `neutral` | the constrained `Δq` above; `false` is the paper's `−κΦ` |
| `positive` (κ) | `κ = κ̃²`; `neutral: true` requires it |
| `anisotropic` | a 3 × 3 `α`; `false`: one number per atom |
| `alpha_irreps` | the parts of an anisotropic `α`: `0e` (a scalar times the identity), `1o` (`Σ_c w_c v_c ⊗ v_c` over vector channels), `2e` (needs `max_L ≥ 2`) |
| `alpha_1o_weights_positive` | square the weights `w_c` of the `1o` part |
| `positive` (α) | `α → α²`, or `A Aᵀ` for a tensor; off by default, as in the paper's water runs |

Dipoles and an anisotropic `α` read l > 0 features, which mace-torch 0.3.15
drops from the last interaction layer; mace-lr then rebuilds that layer with
the full `hidden_irreps`. The model needs `max_L ≥ 1` for dipoles and the `1o`
part, and `max_L ≥ 2` for the `2e` part. The reciprocal `method` must be
`pme` or `reference`. A new PME model's default mesh is finer than for
charges, `h ≤ 1/(2.7α)` rather than `1/(2α)`: in a water model at
α = 0.71 Å⁻¹ the charge rule leaves 2.0 meV/Å of mesh error in the forces,
the finer one 0.4 meV/Å. A model with quadrupoles takes `h ≤ 1/(3.8α)`,
because its term weighs the mesh error by `k²`. On water at α = 0.71 Å⁻¹
with quadrupoles of rms norm 0.3 e·Å², the 2.7 rule leaves 1.6 meV/Å of
force error and the 3.8 rule about 0.4 meV/Å. The calculator and the MD
engine apply the same rules to every cell they meet. Quadrupole forces use
the third B-spline derivative, so quadrupoles need `spline_order ≥ 5`; the
default 6 works.

An anisotropic `-uiu` model with one interaction layer, `r_max` 4.5 Å and
α = 0.71 Å⁻¹ (the paper's σ = 1 Å), as `--config` file:

```yaml
# water-uiu.yaml
name: water-uiu
model: MACELR
train_file: train.xyz
valid_fraction: 0.05
test_file: test.xyz
E0s: average
r_max: 4.5
num_interactions: 1
num_channels: 128
max_L: 2
correlation: 3
batch_size: 4
max_num_epochs: 1000
ema: true
ema_decay: 0.99
default_dtype: float32
lr_arguments:
  charge_net: {type: copy_readouts, charge_scale: 0.1}
  reciprocal: {alpha: 0.71, method: pme, mesh_dimensions: [24, 24, 24], spline_order: 6}
  dipole_net: {dipole_scale: 0.1}
  induced_dipole: {alpha_scale: 0.01, anisotropic: true}
```

```bash
mace_lr_run_train --config water-uiu.yaml --device cuda --seed 1
```

The 24³ mesh suits a 12.4 Å cell (0.52 Å). Add `induced_charge: {}` for
`-uiqiu`, or drop `induced_dipole` for `-u`. For the paper's `-uQ`, replace
`induced_dipole` with `quadrupole_net: {quadrupole_scale: 0.1}` and the mesh
with 34³ (0.37 Å, the quadrupole rule). The paper's code trains its water
`-uQ` and `-uQiqiu` with `hidden_irreps: '128x0e + 128x1o'`, so their
quadrupoles come from the `1o` part alone. Its `-uQiqiu` takes
`induced_dipole: {alpha_irreps: 0e+1o, alpha_1o_weights_positive: true}`.
[examples/03-water-multipoles](../examples/03-water-multipoles/README.md) runs
this model end to end, from the paper's data to the IR and Raman spectra, with
our results.

## Outputs

The model's forward pass, `LongRangeCalculator` and `mace_lr_eval_configs`
(as `MACE_<key>`) return, besides energy, forces, stress and `charges`:

| key | shape | unit | |
|---|---|---|---|
| `dipoles` | (N, 3) | e·Å | `u` |
| `quadrupoles` | (N, 3, 3) | e·Å² | `Q`, traceless; 9 columns in `eval_configs` |
| `kappa` | (N,) | e/V | `κ` |
| `atomic_polarizability` | (N,) or (N, 3, 3) | e·Å²/V | `α_i`; times `k_e` = 14.3996 eV·Å/e² for Å³. Not MACE's `polarizability`, which is the system's tensor (below) |
| `potential`, `field` | (N,), (N, 3) | V, V/Å | `Φ_i`, `E_i` |
| `field_gradient` | (N, 3, 3) | V/Å² | `∇E_i`, traceless; models with quadrupoles only |
| `induced_charges`, `induced_dipoles` | (N,), (N, 3) | e, e·Å | `Δq`, `Δu` |
| `polarization` | (3,) per frame | e·Å | `Σ (u + Δu)`, plus the charges' moment `Σ (q + Δq) r` along open axes (all of it for a molecule, the normal component for a slab); not in `eval_configs` |

All of these, and `charges`, are latent quantities. The paper relates them
to physical ones through the susceptibility of the frame's `α`:

```
χ   = Σ_i tr(α_i)/3 / (ε0 V)          ε0 = 1/(4π k_e)
ε_e = ε∞ / (1 + χ)                    (1 for a frame with no periodic axis)
α_sys = ε_e k_e Σ_i α_i  (Å³)         Z_phys = √ε_e Z        P_phys = √ε_e P
```

Given `eps_inf=` (the calculator) or `--eps_inf` (`mace_lr_eval_configs`):

- a model with a polarizability adds `chi`, `eps_e` and the physical system
  `polarizability` (3 × 3, Å³) per frame; its per-atom outputs stay latent,
  to be scaled by `√eps_e` frame by frame;
- a model without one (`-u`, `-uiq`, and a charge-only model) has `χ = 0` and
  `ε_e = ε∞`: its `charges`, `dipoles`, `quadrupoles`, `induced_charges` and
  `polarization` are reported times `√ε∞`. `kappa`, `potential`, `field` and
  `field_gradient` stay latent.

`eps_inf` changes no energy or force. It is fitted after training, by least
squares to DFT Born charges (next section).

## Born charges

```python
from mace_lr.model.born import born_charges_multipole

z = born_charges_multipole(model, atoms)  # dict of (N, 3, 3), raw (ε∞ = 1)
z["Z"]  # Z_q + Z_dq + Z_u
```

| key | part |
|---|---|
| `Z_q` | the latent charges in the form that `form` selects. The default since 2026-11-24 is the pair form (B), `main`'s symmetrised form (Eq. 28 of qNEP, Fan et al., arXiv:2601.19034), as the MD engine reports it. It keeps the acoustic sum rule exactly. `form="moment"` gives form (A), `∂P/∂r` of `P = Σ_j q_j r_j` in its local form. Form (A) leaves out the moment of the total-charge projection along every axis, and so misses the sum rule (below). |
| `Z_q_pair`, `Z_q_moment` | the same charges in each form, raw (without the shift below), whatever `form` is |
| `Z_dq` | the induced charges, which depend on every atom: the Berry phase at the smallest reciprocal vector per periodic axis (Eq. 28 of the latent-multipole paper), the plain moment along open axes |
| `Z_u` | `∂ Σ_j (u_j + Δu_j) / ∂r_i`, exact under periodic boundaries |
| `Z_les` | the paper's code's form: the Berry phase of `q + Δq`, plus `Z_u` |

By default (`sum_rule=True`) the mean of `Z_q`, `Z_dq` and `Z_u` is shifted
so that `Σ_i Z_i = Q I` (with `Δq`'s own total on the open directions when
`Δq` is not neutral). The shift is a correction applied after the
derivative, not part of it. For the pair form it is round-off.

Simulations use the pair form, because the moment form misses the acoustic
sum rule before the shift. The moment form is kept for tests and
comparisons. The rest of this section explains its miss.

The exact derivative of `Σ_j q_j r_j` has one more term than the moment
form. That term is the moment of the projection, `(r_i − r̄) ⊗ ∇_i Q̃`, with `Q̃ = Σ_j q̃_j`
the raw total charge and `r̄` the atoms' mean position. Along a periodic
axis it has no value of its own, because it depends on the image taken for
every atom. Along an open axis it has a value, but the value grows with the
system: in a water slab its normal row grows linearly with the thickness
(hopper job 713771). An atom's Born charge would then depend on its
distance from the slab's middle. So the moment form leaves the term out
along every axis (the user's decision of 2026-11-16).

Without the term, the moment form misses the rule by exactly `−(∂Q̃/∂ε)ᵀ`, the
response of `Q̃` to a uniform strain `ε`. This holds for a cell, a slab and
a molecule alike. The reason is that `q̃_j` depends only on relative vectors,
so a strain changes `Q̃` by the same double sum that `Σ_i Z_q,i` holds.
Training on cells of one size leaves that response free, and the miss per
atom does not fall with the system's size. It is 0.0007–0.0064 e per atom in
bulk water, and 0.0090 e per atom on a one-layer test model for a cell and
for its 2×2×2 repeat alike. On charge-only water models the shift leaves the
fitted `ε∞` and the test error unchanged (PR #11). Along an open axis the
current `Σ_i Z_i v_i` is therefore not the time derivative of the model's
`polarization`; spectra are taken from the current.

`born_charges_reference` takes the same `form` (the pair form by default)
and applies the same shift. `sum_rule=False` gives the raw tensors. The MD
engine assembles either form per edge (`born_form`, the pair form by
default) and applies the same shift ([md.md](md.md)). For a one-layer model (a receptive field of one
`r_max`) the charge part comes from one backward pass over the edges
(`method="auto"`); deeper models take the per-atom Jacobian, one backward
pass per atom. Either way a periodic cell must be wider than twice the
receptive field (use a supercell otherwise), and a charge filter must be off
(`model.set_charge_filter(False)`).

To fit `ε∞`, `scripts/dipole_water_eval.py predict --born` writes these parts
for a set of frames with DFT Born charges (a `BEC` array), and
`scripts/dipole_born_eps.py --valid-frames N --sum-rule` fits `√ε∞` on the
first N frames, each frame scaled by `√(1/(1 + χ))` when the model has `α`,
and reports the error on the rest (with `--ref-alpha` and the model's `α`
predictions, also the `α` each `ε∞` gives). On
water (100 DFT frames of 64 molecules, fitted on 50, scored on 50), seven
mace-lr models reach test RMSEs of 0.018–0.021 e in the `∂P/∂r` form, at
`ε∞` = 1.46–1.69 against experiment's 1.78. `dipole_water_eval.py` still
writes `Z_q` in that form (`form="moment"`), so these numbers stay
reproducible.

Both forms of the charge part read only minimum-image vectors to neighbours
inside the cutoff, so neither jumps when an atom crosses the cell boundary.
`scripts/dipole_born_continuity.py` checks this on an MD run, against a
control built on absolute positions that must jump. On 2 × 1 ps of 64-molecule
water (anisotropic `-uiu`, 976 boundary crossings), the largest per-step change
of any atom's `Z_q` or `Z_q_pair` was the same at crossing steps as elsewhere
(at most 0.005 e), while the control jumped by up to 0.33 e.

`scripts/dipole_water_md.py` runs NVT water through the calculator and records
per step the charge part of the current `Σ_i Z_i v_i` in both forms, `Σ (u +
Δu)`, `Σ α_i` and `χ`; `scripts/dipole_water_spectra.py` turns them into IR
and reduced Raman spectra, as the paper's notebooks do. The IR spectrum takes
the charge part in the pair form (B), the form simulations use, since
2026-11-26. The spectrum in the moment form (A) is stored beside it as
`ir_moment`. The current needs a one-layer model without induced charges.

## The MD engine

The GPU MD engine (`mace_lr.nvalchemi`, [md.md](md.md)) runs these models on
one GPU or several. Several GPUs need one interaction layer. Each partition
returns its atoms' raw charges and local readouts (`u`, `Q`, `κ`, `α`). The
first GPU then evaluates the long-range term with the induced terms for the
whole system. `ev.results` holds the per-atom outputs above under the same
keys, except `charges`, which the engine calls `charge`. With
`compute_born=True` the results add `born_charge_q`, `born_charge_dq` and
`born_charge_u` beside their total `born_charge`, as `born_charges_multipole`
defines them. `Z_dq` and `Z_u` depend on every atom, so each tensor row
costs one more backward pass through every partition (up to nine).
`eps_inf` must stay 1 in the engine: these models scale latent quantities by
`√(ε∞/(1 + χ))` per frame, which the engine does not apply. With Born charges
the engine also refuses `response_mode="recompute"`.

## cuEquivariance and memory

These models convert to NVIDIA's cuEquivariance kernels, the last layer with
its l > 0 channels included. The calculator, `load_model` and
`build_evaluator` do it by default whenever the model runs on a CUDA device
and cuEquivariance is installed (`enable_cueq=None`); `enable_cueq=True`
requires it and `False` keeps e3nn. Under the default, a model the converter
refuses runs in e3nn with a warning. Training stays opt-in (`--enable_cueq
True`). Without the packages (`cuequivariance`, `cuequivariance-torch` and
`cuequivariance-ops-torch-cu12` or `-cu13`, 0.12) the default quietly stays
e3nn; `mace_lr.cueq.wanted(None, "cuda")` says which applies.

The results are e3nn's to within float precision, not bit for bit:
`scripts/dipole_cueq_parity.py` finds, on four trained water models, forces
within 4.4 × 10⁻⁸ eV/Å and every Born part within 4 × 10⁻⁸ e in float64, and
forces within 1.7 × 10⁻⁶ eV/Å in float32. On one H200 in float32, a `-u`
NVT step through the calculator takes 34 ms at 12,288 atoms (123 ms in e3nn)
and 89 ms at 41,472 atoms (409 ms), at a peak of 9.8 GiB (58 GiB).

In e3nn the last layer's l > 0 symmetric contraction sets the peak memory.
`LongRangeCalculator(product_chunk=N)` or `model.set_product_chunk(N)` runs
the product blocks over `N` atoms at a time, at the same results: 8,192-atom
chunks lower the `-u` peak at 41,472 atoms from 58 to 33 GiB. Under
cuEquivariance they gain nothing.

## Limits

- **`method: ewald`** and the chunked isolated kernel take charges only.
- **The energy is unbounded through the readouts.** Nothing caps `u`, `κ`
  or `α` (the short-contact envelope acts on `q` only), and `α` is not
  positive unless `positive: true`. In the water tests, MD from training
  frames was stable (100 ps runs). From a structure with one O–O pair at
  1.56 Å, against 2.37 Å in the training data, a relaxation pulled that pair
  below 0.9 Å in every model tried, and three of the mace-lr models then
  ran away. Do not trust these models at contacts the training data do not
  cover, and check short contacts before MD ([training.md](training.md)).
- **Slabs.** `χ` uses the cell volume, vacuum included, so `eps_e` and the
  physical `α` of a slab depend on the vacuum and are not well defined. The
  calculator's `mesh_follow_cell="once"` needs `slab_open_axis_length` for a
  slab ([systems.md](systems.md)).
- **`Z_dq`** has a finite-size error that falls with the cell size; use a
  supercell for small cells.
- **Tested on CPU only:** the latest changes to the calculator's stress
  rule, the merge with the charge-only `eps_inf`, and this branch as merged
  with `main`. Its multipole code, the cuEquivariance conversion and default,
  the product chunks, the Born charges (both paths), the PME route, training
  and the water runs have run on a GPU (H200) on the development branch.
- **Not implemented:** the paper's external field on the induced dipoles.
