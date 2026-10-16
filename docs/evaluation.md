# Evaluation and diagnostics

## The ASE calculator

```python
from mace_lr.ase import LongRangeCalculator

atoms.info["charge"] = 0.0          # or "total_charge"; default 0
atoms.calc = LongRangeCalculator(model_paths="water.model", device="cuda")
atoms.get_potential_energy(); atoms.get_forces(); atoms.get_stress()
atoms.calc.results["charges"]             # projected latent charges, e
atoms.calc.results["energy_long_range"]   # and energy_short_range, charges_raw, node_lr_energy
```

It is MACE's `MACECalculator` (all its arguments work: `head=`,
`default_dtype=`, several `model_paths` for a committee) with:

| argument | effect |
|---|---|
| `long_range={...}` | runtime reciprocal settings for this calculator: `method`, mesh, `slab_correction`, `slab_open_axis_length` … (`alpha` cannot change) |
| `mesh_follow_cell="once"` (default) | size the PME mesh from the first periodic cell — never coarser than `1/(2α)`, so a supercell gets a finer mesh than the training cell — then keep it (smooth under NPT). `"always"` re-derives it each call, `"never"` keeps the trained mesh |
| `charge_filter=` | override a trained charge filter: `False` off, `(c_t, delta)` another one |
| `enable_cueq=True` | run with cuEquivariance kernels (exact to round-off, faster; needs cuEquivariance) |

By default, `charge` and `total_charge` must agree if both appear in
`atoms.info`. Set `info_keys={"total_charge": "net_charge", "total_spin": "spin"}`
to use a custom charge key. All energy results, including `node_lr_energy`,
use `energy_units_to_eV`; charges remain in elementary-charge units.

Stress is reported only for fully periodic atoms. A plain `ScaleShiftMACE`
(the short-range comparison model) is accepted too and simply has no charges.

`calc.get_hessian(atoms)` returns the analytic Hessian in MACE's layout,
`(3N, N, 3)` with row `i = d(-F_flat[i]) / d positions`, in eV/Å²;
`mace_lr.model.hessian.hessian_matrix` turns it into the `(3N, 3N)` matrix.
The short-range and long-range parts are computed separately and also
stored, as `results["hessian_short_range"]` and `["hessian_long_range"]`
(their sum is `results["hessian"]`): the network's part goes through MACE's
own vectorised second pass, the long-range part through one backward per
row (nvalchemiops has second derivatives for every PME/Ewald/slab op but
no vectorisation rules), so it costs `3N` backward passes through the
charge head and the kernels. For 192-atom water that is 576 rows, a one-off
cost suited to normal modes and phonons, not to MD. The Hessian is taken at
a fixed cell; asking for it together with the stress or virials is refused
(the position derivative of the PME charge gradient is inexact when the cell
requires grad, see [upstream.md](upstream.md)). Third derivatives (a Hessian
in a loss) are not possible through the kernels.
For long simulations use the GPU MD engine ([md.md](md.md)); the calculator
is the reference it is tested against.

## `mace_lr_eval_configs`: predictions for a data set

```bash
mace_lr_eval_configs --model water.model --configs test.xyz --output eval.xyz \
  --device cuda --return_node_energies
```

Writes `MACE_energy`, `MACE_forces`, `MACE_charges`,
`MACE_energy_long_range`, `MACE_energy_short_range` (and
`MACE_node_energies`) into the output frames, reading each frame's
`total_charge`. Options beyond MACE's: `--long_range JSON` (runtime
reciprocal settings, e.g. `'{"method": "ewald", "accuracy": 1e-8}'` for the
exact sum), `--mesh_follow_cell`, `--charge_filter off|c_t,delta`,
`--total_charge_key`. (MACE's own `mace_eval_configs` also loads a MACELR
file but evaluates every frame at total charge 0.)

Both this command and `mace_lr_diagnose` cast the loaded model and input
data to `--default_dtype` (`float64` by default). An Ewald `accuracy`
override recalculates the reciprocal cutoff; an explicitly supplied
`k_cutoff` takes precedence.

## `mace_lr_diagnose`: is the long-range part healthy?

```bash
mace_lr_diagnose --model water.model --configs valid.xyz --device cuda --check-mesh --json report.json
```

Reports:

- `lr_share_total = |mean E_lr| / |mean E_total|` and
  `lr_share_inter = |Σ E_lr| / |Σ E_inter|`;
- latent charges per element (mean, spread) and the sign branch;
- the smallest short-contact envelope factor on the data (should be 1: a
  smaller value means the window reaches into the fitted contacts, see
  `charge_net.envelope` in [training.md](training.md));
- the α safety margin `erfc(α r_max)`;
- the fraction of charges switched off by a charge filter;
- time per frame;
- with `--check-mesh`, the PME error against the explicit Ewald sum **on the
  model's own mesh** — exit status 1 above 1e-4 relative.

## `mace_lr_headroom`: will long range help on this data?

```bash
mace_lr_headroom --configs train.xyz --r_max 6.0 --charges "O:-0.8,H:0.4"
mace_lr_headroom --configs train.xyz --r_max 6.0 --model water.model
```

The RMS Coulomb force from everything **beyond** `r_max` (the exact Ewald
total minus the bare sum inside the cutoff — what a cutoff model cannot
represent), relative to the label force RMS, for nominal per-element charges
or a trained model's. A large fraction means a short-range model has a hard
floor on this data; a fraction near zero means the long-range term has little
to add. Run it before spending GPU time.

## `mace_lr_wall_scan`: what happens at short distances?

```bash
mace_lr_wall_scan --model water.model --configs test.xyz \
  --pairs O-H:1.0:0.45:23 O-O:2.8:1.0:37 H-H:1.6:0.5:23 \
  --floors '{"O-H": 0.87, "O-O": 2.35, "H-H": 1.27}' --json wall.json --png wall.png
```

Compresses one pair in a real frame (pair spec `A-B:start:stop:points`, Å)
and records the total, short- and long-range energy change and the two
charges. Below each pair's data floor (the shortest distance in the training
data) it checks that the energy rises monotonically, is repulsive (at least
half the scaled ZBL wall), that the long-range part and the charges stay
bounded, and that nothing is NaN. Exit status 1 on any failure. Run it on
every model meant for MD: the charge head is the first thing to misbehave on
geometries it never saw.

## `scripts/eval_bec.py`: Born charges against DFT

```bash
python scripts/eval_bec.py --model water.model --configs H2O_BEC.xyz \
  --fit_configs H2O_RPBE-D3_valid_BEC.xyz --eps_inf 3.108 --json bec.json
```

Evaluates the engine's Born tensors (`compute_born`, on the conventional
sign branch) and compares them with the `BEC` column of the xyz (DFT, `(N, 9)`
row-major) as `Z~ = √ε∞ Z`, deepmd-lr's protocol: `--fit_configs` (the
validation set) fits `√ε∞` by least squares and the test set is evaluated at
that value; `--eps_inf` values are reported too. Prints MAE / RMSE over all
components, diagonal and off-diagonal, the isotropic charge per element and
the acoustic sum rule. The engine needs a receptive field of one `r_max`
(one layer, or local blocks for layers 2+); for any depth,
`mace_lr.model.born.born_charges_reference(model, atoms)` takes the explicit
autograd Jacobian instead (slow, and the cell must be larger than twice
`receptive_hops × r_max`).

## Python access

```python
import torch, mace_lr
from mace_lr.model import MACELR

model = torch.load("water.model", weights_only=False).to("cuda")   # .to(): see troubleshooting.md
out = model(batch, compute_force=True, compute_stress=True)
out["energy"], out["forces"], out["charges"], out["energy_long_range"]
model.set_long_range(method="ewald", accuracy=1e-8)   # runtime settings
model.set_charge_filter(False)                         # simulation-time override
```
