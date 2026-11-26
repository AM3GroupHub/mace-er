# 03-water-multipoles: dipoles, induced dipoles and the IR and Raman spectra of water

This example trains the `-uiu` model of Kim … Cheng (arXiv:2605.05746) on
liquid water: latent charges, a latent dipole `u_i` on every atom, and induced
dipoles `Δu_i = α_i E_i` with a learned anisotropic polarizability `α_i`. Like
the charges, all of it is learned from energies and forces alone. The model
then gives, frame by frame, the system's electronic polarizability (hence
Raman spectra) and Born charges with a dipole part (hence IR spectra). The
terms are described in [docs/multipoles.md](../../docs/multipoles.md).

There are two runs. A **smoke run** on the 20 frames of
[01-bulk](../01-bulk/README.md) checks the whole path in a few minutes; it does
not give a useful model. The **production run** uses the paper's data and
settings; its results on our side are under [Outcomes](#outcomes).

| file | |
|---|---|
| `train.yaml`, `train.sh` | the smoke run |
| `water-uiu.yaml` | the production run |
| `get_data.sh` | downloads the paper's water data (`ChengUCB/extended_les_fit`, d407ec5) |
| `inspect_model.py` | prints what a trained model gives for one frame |
| `figures/` | the outcomes below |

## 1. Smoke run

```bash
./train.sh                                    # mace_lr_run_train --config train.yaml --device cuda
python inspect_model.py water_uiu_smoke.model ../01-bulk/water_20frames.xyz --eps-inf 1.78
```

`train.yaml` is a one-layer model with 16 channels for each of l = 0, 1 and 2:
dipoles read the l = 1 features and an anisotropic `α` the l = 1 and 2 ones, so
the layer keeps them (`hidden_irreps`). The `long_range` block adds the two
terms to the charges:

```yaml
lr_arguments:
  charge_net: {type: copy_readouts, charge_scale: 0.1}
  reciprocal: {alpha: 0.71, method: pme, mesh_dimensions: [24, 24, 24], spline_order: 6}
  dipole_net: {dipole_scale: 0.1}                          # -u
  induced_dipole: {alpha_scale: 0.01, anisotropic: true}   # -iu
```

α = 0.71 Å⁻¹ is the paper's Gaussian width σ = 1 Å; the 24³ mesh (0.52 Å on
the 12.43 Å cube) is the finer mesh rule that models with dipoles need. Add
`induced_charge: {}` for `-uiqiu`, or drop `induced_dipole` for `-u`.

`inspect_model.py` prints the latent charges, dipoles and atomic
polarizabilities, the system polarizability at the given ε∞ and the Born
charges, split into the charge part (`∂P/∂r`) and the dipole part, with the
acoustic sum rule. A smoke model's numbers mean nothing beyond showing that
every output is there (its polarizability can even come out negative), and it
is not fit for MD: within a few hundred steps two atoms run onto each other
and `dipole_water_md.py` stops. Run MD with the production model.

## 2. Production run

```bash
./get_data.sh                                 # train/test frames, DFT Born charges and α
mace_lr_run_train --config water-uiu.yaml --device cuda
```

604 training frames of 64 molecules (RPBE-D3, a 12.429 Å cube), 50 test
frames, and the paper's MACE settings: one layer, `r_max` 4.5 Å, 128 channels
for each l up to 2, batch 4, 1,000 epochs, EMA 0.99, AMSGrad, float32. The
paper's code trains no `u`, `κ` or `α` readouts (they keep their initial
weights); uncomment `lr_params_factors` in `water-uiu.yaml` to freeze them here
too. The model behind the spectra below was trained that way.

**Against DFT.** `scripts/dipole_water_eval.py predict` writes a model's Born
charges (with `--born`, every part) on `h2o_bec.xyz` and its polarizabilities
on `water_bulk_alpha.xyz`; `scripts/dipole_born_eps.py` fits ε∞ to the DFT Born
charges on the first frames and scores the rest:

```bash
python ../../scripts/dipole_water_eval.py predict --model water_uiu.model --configs h2o_bec.xyz --output bec.xyz --born
python ../../scripts/dipole_water_eval.py predict --model water_uiu.model --configs water_bulk_alpha.xyz --output alpha.xyz
python ../../scripts/dipole_born_eps.py --ref-alpha water_bulk_alpha.xyz uiu=bec.xyz,alpha.xyz \
    --valid-frames 50 --sum-rule --json eps_fit.json
```

**MD and spectra.** `scripts/dipole_water_md.py` takes the first frame of
`--init`, scales it to the experimental density, equilibrates for 20 ps and
records, at every step of NVT (Nosé–Hoover, Δt 0.25 fs), the charge part of
the current `Σ_i Z_i v_i`, `Σ_i (u_i + Δu_i)` and `Σ_i α_i`.
`scripts/dipole_water_spectra.py` turns them into the IR spectrum and the
isotropic and anisotropic reduced Raman spectra, as the paper's notebooks do:

```bash
python ../../scripts/dipole_water_md.py --model water_uiu.model --init train-H2O_RPBE-D3.xyz \
    --relax-steps 0 --temperature 300 --out md300 --steps 400000      # 100 ps
python ../../scripts/dipole_water_spectra.py md300 --output md300/spectra.npz --plot md300/spectra.png
```

Start from a training frame, as above. The paper's own MD start,
`MD_simulations/water/liquid-64.xyz`, has an O–O pair at 1.56 Å, while the
closest pair in the 604 training frames is 2.37 Å; relaxing it pulls that
pair into a region the model never saw. There our models run away, and the
paper's settle at an unphysical O–O distance of 0.7–0.8 Å: nothing in the
energy keeps the dipoles and polarizabilities bounded at such contacts
([docs/multipoles.md](../../docs/multipoles.md#limits)).

The current needs a one-layer model without induced charges. The script goes
through `LongRangeCalculator`, which uses cuEquivariance on a GPU when it is
installed. The GPU MD engine (`mace_lr.nvalchemi`) runs these models too
([docs/md.md](../../docs/md.md)).

## Outcomes

Our runs with this setup, one H200 each. The test errors are on the paper's
50 test frames; the spectra come from 2 × 100 ps of 64 molecules at 300 K.

**Test errors by level** (force RMSE, meV/Å), against the paper's MACE models
(its Table I, mean ± standard deviation of three seeds). Ours are one run each
(seed 1), except the anisotropic `-uiu`, the mean of seeds 1 and 2:

| level | paper | mace-lr |
|---|---:|---:|
| short-range MACE | 27.57 ± 0.21 | 27.75 |
| `-q` (charges; the paper's `-les`) | 17.50 ± 0.17 | 17.36 |
| `-u` | 11.47 ± 0.06 | 10.66 |
| `-uiq` | 11.43 ± 0.15 | 10.64 |
| `-uiu`, isotropic α | 10.83 ± 0.12 | 9.93 |
| `-uiqiu` | 10.77 ± 0.06 | 9.90 |
| `-uiu`, anisotropic α | 10.6 | 9.34 |

![Test force and energy errors by level: the paper's MACE models, the paper's code as we ran it, and mace-lr](figures/test_errors.png)

*Force (top) and energy (bottom) test errors; over each bar its value and the
change its last term brings. Without dipoles mace-lr matches the paper; with
them its errors are 0.8–1.3 meV/Å lower, a gap that opens with the dipole
term and is not explained by these runs.*

**Born charges and polarizability.** With ε∞ fitted to the DFT Born charges
of `h2o_bec.xyz` (50 frames) and scored on the other 50, the anisotropic `-uiu`
(seed 1) reaches a test RMSE of 0.019 e at ε∞ = 1.46 (the paper's scaling,
`ε_e = ε∞/(1 + χ)` frame by frame), against experiment's 1.78. The model with frozen readouts tracks DFT's polarizability over
`water_bulk_alpha.xyz` with Pearson r = 0.844 (isotropic part) and 0.843
(anisotropic part).

**Spectra** (the anisotropic `-uiu` with frozen readouts), every curve scaled
to the experiment's highest peak. Experiment: IR from Bertie et al., Raman
from Pattenaude et al., J. Raman Spectrosc. 49, 1860 (2018). The paper's
curves are those of its Figs. 7 and 2e–f. mace-lr's curves are smoothed with
a 40 cm⁻¹ Gaussian, the paper's notebooks' default; the experiment is drawn
as measured, which lowers and widens the simulated peaks relative to it.

![IR spectrum of liquid water at 300 K: experiment, mace-lr and the paper's model](figures/ir_300K.png)

![Isotropic and anisotropic reduced Raman spectra of liquid water at 300 K](figures/raman_300K.png)

| peak (cm⁻¹) | experiment | mace-lr (± s.d. over four 50 ps blocks) | paper, 64 molecules |
|---|---:|---:|---:|
| IR libration | 588 | 585 ± 36 | 635 |
| IR bend | 1,650 | 1,630 ± 2 | 1,641 |
| IR stretch | 3,400 | 3,405 ± 16 | 3,407 |
| isotropic Raman bend | 1,622 | 1,628 ± 4 | 1,626 |
| isotropic Raman stretch | 3,384 | 3,381 ± 21 | 3,371 |
| anisotropic Raman H-bond stretch | 189 | 215 ± 5 | 210 |
| anisotropic Raman libration | 761 | 595 ± 34 | 599 |
| anisotropic Raman bend | 1,643 | 1,648 ± 1 | 1,643 |
| anisotropic Raman stretch | 3,467 | 3,481 ± 7 | 3,502 |

The peak positions match experiment within 20 cm⁻¹ except the anisotropic
Raman H-bond stretch and libration, where mace-lr and the paper's model agree
with each other and both miss. Below 1,000 cm⁻¹ the anisotropic Raman of both
models is about three times too strong relative to the bend. The IR stretch
band is 14 % and the anisotropic Raman stretch band 22 % wider than measured
(9 and 13 % once the experiment is smoothed alike). The IR current of these
runs is the pair form (qNEP's Eq. 28), which `dipole_water_spectra.py` takes
for its IR spectrum. `dipole_water_md.py` also records the `∂P/∂r` current;
by our estimate its spectrum (`ir_moment`) has the libration and the bend
3–8 % higher.

**Cost.** With cuEquivariance, an NVT step of this model through the
calculator takes 41 ms for 1,536 atoms, 47 ms for 12,288 and 59 ms for 24,000
on one H200 (float32), at a peak of 5.8 GiB at 24,000 atoms.
