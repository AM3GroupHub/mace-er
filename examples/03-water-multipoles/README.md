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
./train.sh                                    # mace_er_run_train --config train.yaml --device cuda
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
mace_er_run_train --config water-uiu.yaml --device cuda
```

604 training frames of 64 molecules (RPBE-D3, a 12.429 Å cube), 50 test
frames, and the paper's MACE settings: one layer, `r_max` 4.5 Å, 128 channels
for each l up to 2, batch 4, 1,000 epochs, EMA 0.99, AMSGrad, float32.
`lr_params_factors` in `water-uiu.yaml`, commented out, freezes the `u`, `κ`
and `α` readouts at their initial weights. The model behind the spectra below
was trained with them frozen.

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
isotropic and anisotropic reduced Raman spectra:

```bash
python ../../scripts/dipole_water_md.py --model water_uiu.model --init train-H2O_RPBE-D3.xyz \
    --relax-steps 0 --temperature 300 --out md300 --steps 400000      # 100 ps
python ../../scripts/dipole_water_spectra.py md300 --output md300/spectra.npz --plot md300/spectra.png
```

Start from a training frame, as above. `MD_simulations/water/liquid-64.xyz`
in the paper's repository has an O–O pair at 1.56 Å, while the closest pair
in the 604 training frames is 2.37 Å. Relaxing it pulls that pair into a
region the model never saw, and our models ran away there. Nothing in the
energy keeps the dipoles and polarizabilities bounded at such contacts
([docs/multipoles.md](../../docs/multipoles.md#limits)).

The current needs a one-layer model without induced charges. The script goes
through `LongRangeCalculator`, which uses cuEquivariance on a GPU when it is
installed. The GPU MD engine (`mace_er.nvalchemi`) runs these models too
([docs/md.md](../../docs/md.md)).

## Outcomes

Our runs with this setup, one H200 each. The test errors are on the paper's
50 test frames; the spectra come from 2 × 100 ps of 64 molecules at 300 K.

**Test errors by level.** Each level is one run (seed 1), except the
anisotropic `-uiu`, `-uQ` and `-uQiqiu`, the mean ± SD of seeds 1 and 2.
The `-uQ` and `-uQiqiu` models were trained for 1,000 epochs without an SWA
stage, with `hidden_irreps: '128x0e + 128x1o'` and PME at α = 0.71 Å⁻¹ on 34³
with spline order 6.

| level | force RMSE (meV/Å) |
|---|---:|
| short-range MACE | 27.75 |
| `-q` (charges; the paper's `-les`) | 17.36 |
| `-u` | 10.66 |
| `-uiq` | 10.64 |
| `-uiu`, isotropic α | 9.93 |
| `-uiqiu` | 9.90 |
| `-uiu`, anisotropic α | 9.34 ± 0.10 |
| `-uQ` | 8.27 ± 0.06 |
| `-uQiqiu` | 7.71 ± 0.04 |

![Test force errors of mace-er by long-range level](figures/test_errors.png)

*Latent dipoles lower the test force error from 17.36 to 10.66 meV/Å.
Anisotropic induced dipoles lower it to 9.34 meV/Å, and quadrupoles with both
induced terms (`-uQiqiu`) to 7.71 meV/Å. Force RMSE on the 50 test frames of
64 molecules. One model per level (seed 1). The anisotropic `-uiu`, `-uQ` and
`-uQiqiu` are the mean ± SD of seeds 1 and 2.*

**Born charges and polarizability.** With ε∞ fitted to the DFT Born charges
of `h2o_bec.xyz` (50 frames) and scored on the other 50, the anisotropic `-uiu`
(seed 1) reaches a test RMSE of 0.019 e at ε∞ = 1.46 (the paper's scaling,
`ε_e = ε∞/(1 + χ)` frame by frame), against experiment's 1.78. The model with frozen readouts tracks DFT's polarizability over
`water_bulk_alpha.xyz` with Pearson r = 0.844 (isotropic part) and 0.843
(anisotropic part).

**Spectra** of the anisotropic `-uiu` with frozen readouts, from 2 × 100 ps
of NVT with 64 molecules at 300 K. Experiment: IR from Bertie et al., Raman
from Pattenaude et al., J. Raman Spectrosc. 49, 1860 (2018). Each curve is
scaled to its highest peak. mace-er's curves are smoothed with a 40 cm⁻¹
Gaussian. The experiment is drawn as measured, which lowers and widens the
simulated peaks relative to it.

![IR spectrum of liquid water at 300 K: experiment and mace-er](figures/ir_300K.png)

*mace-er's IR peaks lie within 20 cm⁻¹ of the measured ones, and its O–H
stretch band is 14 % wider. The experiment (Bertie et al.) was measured at
298 K. Band: ±1 SD over four 50 ps blocks.*

![Isotropic and anisotropic reduced Raman spectra of liquid water at 300 K: experiment and mace-er](figures/raman_300K.png)

*mace-er's Raman bands lie within 20 cm⁻¹ of the measured ones, except the
anisotropic H-bond stretch (215 against 189 cm⁻¹) and libration (595 against
761 cm⁻¹). Below 1,000 cm⁻¹ the anisotropic spectrum is 3.3 times stronger
than measured, with both scaled to the stretch peak. The intensity axis is
logarithmic, so that the weak bands show. The experiment (Pattenaude et al.) is
the reduced spectrum at 300 K. Band: ±1 SD over four 50 ps blocks.*

| peak (cm⁻¹) | experiment | mace-er (± s.d. over four 50 ps blocks) |
|---|---:|---:|
| IR libration | 588 | 585 ± 36 |
| IR bend | 1,650 | 1,630 ± 2 |
| IR stretch | 3,400 | 3,405 ± 16 |
| isotropic Raman bend | 1,622 | 1,628 ± 4 |
| isotropic Raman stretch | 3,384 | 3,381 ± 21 |
| anisotropic Raman H-bond stretch | 189 | 215 ± 5 |
| anisotropic Raman libration | 761 | 595 ± 34 |
| anisotropic Raman bend | 1,643 | 1,648 ± 1 |
| anisotropic Raman stretch | 3,467 | 3,481 ± 7 |

The peak positions match experiment within 20 cm⁻¹ except the anisotropic
Raman H-bond stretch and libration. Below 1,000 cm⁻¹ the anisotropic Raman is
about three times too strong relative to the bend. The IR stretch
band is 14 % and the anisotropic Raman stretch band 22 % wider than measured
(9 and 13 % once the experiment is smoothed alike). The IR current of these
runs is the pair form (qNEP's Eq. 28), which `dipole_water_spectra.py` takes
for its IR spectrum. `dipole_water_md.py` also records the `∂P/∂r` current;
by our estimate its spectrum (`ir_moment`) has the libration and the bend
3–8 % higher.

**Cost.** With cuEquivariance, an NVT step of this model through the
calculator takes 41 ms for 1,536 atoms, 47 ms for 12,288 and 59 ms for 24,000
on one H200 (float32), at a peak of 5.8 GiB at 24,000 atoms.
