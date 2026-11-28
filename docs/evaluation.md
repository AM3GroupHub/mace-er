# Evaluation and diagnostics

## The ASE calculator

```python
from mace_er.ase import LongRangeCalculator

atoms.info["charge"] = 0.0  # or "total_charge"; default 0
atoms.calc = LongRangeCalculator(model_paths="water.model", device="cuda")
atoms.get_potential_energy()
atoms.get_forces()
atoms.get_stress()
atoms.calc.results["charges"]  # projected latent charges, e
# also energy_short_range, energy_long_range, charges_raw, node_lr_energy
atoms.calc.results["energy_long_range"]
```

It is MACE's `MACECalculator` (all its arguments work: `head=`,
`default_dtype=`, several `model_paths` for a committee) with:

| argument | effect |
|---|---|
| `long_range={...}` | runtime reciprocal settings for this calculator: `method`, mesh, `slab_correction`, `slab_open_axis_length` … (`alpha` cannot change) |
| `mesh_follow_cell="once"` (default) | size the PME mesh from the first periodic cell — never coarser than `1/(2α)`, so a supercell gets a finer mesh than the training cell — then keep it (smooth under NPT). `"always"` re-derives it each call, `"never"` keeps the trained mesh |
| `charge_filter=` | override a trained charge filter: `False` off, `(c_t, delta)` another one |
| `eps_inf=` | high-frequency dielectric constant of the medium (default 1): `charges` and `charges_raw` are reported times `√ε∞`, the MD engine's convention ([md.md](md.md#born-charges-and-an-external-field)); energies and forces are unchanged |
| `enable_cueq=True` | run with cuEquivariance kernels (exact to round-off, faster; needs cuEquivariance) |

By default, `charge` and `total_charge` must agree if both appear in
`atoms.info`. Set `info_keys={"total_charge": "net_charge", "total_spin": "spin"}`
to use a custom charge key. All energy results, including `node_lr_energy`,
use `energy_units_to_eV`; charges remain in elementary-charge units.

Stress is reported only for fully periodic atoms. A plain `ScaleShiftMACE`
(the short-range comparison model) is accepted too and simply has no charges.

`calc.get_hessian(atoms)` returns the analytic Hessian in MACE's layout,
`(3N, N, 3)` with row `i = d(-F_flat[i]) / d positions`, in eV/Å²;
`mace_er.model.hessian.hessian_matrix` turns it into the `(3N, 3N)` matrix.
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

## `mace_er_eval_configs`: predictions for a data set

```bash
mace_er_eval_configs --model water.model --configs test.xyz --output eval.xyz \
  --device cuda --return_node_energies
```

Writes `MACE_energy`, `MACE_forces`, `MACE_charges`,
`MACE_energy_long_range`, `MACE_energy_short_range` (and
`MACE_node_energies`) into the output frames, reading each frame's
`total_charge`. Options beyond MACE's: `--long_range JSON` (runtime
reciprocal settings, e.g. `'{"method": "ewald", "accuracy": 1e-8}'` for the
exact sum), `--mesh_follow_cell`, `--charge_filter off|c_t,delta`,
`--eps_inf` (write `MACE_charges` times `√ε∞`, as the calculator and the
engine do), `--total_charge_key`. (MACE's own `mace_eval_configs` also loads a MACEER
file but evaluates every frame at total charge 0.)

Both this command and `mace_er_diagnose` cast the loaded model and input
data to `--default_dtype` (`float64` by default). An Ewald `accuracy`
override recalculates the reciprocal cutoff; an explicitly supplied
`k_cutoff` takes precedence.

## `mace_er_diagnose`: is the long-range part healthy?

```bash
mace_er_diagnose --model water.model --configs valid.xyz --device cuda --check-mesh --json report.json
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

## Born charges against DFT

The comparison of the engine's Born tensors with a DFT `BEC` column is not
part of the repository: it is a local, git-ignored experiment script,
`experiments/test_eval/eval_bec.py` (deepmd-lr's `test_eval` protocol:
`--fit_configs` fits `√ε∞` on the validation set by least squares, the test
set is evaluated at that value, `--eps_inf` values are reported too, and
`--arrays` writes the tensors for parity plots). It uses the engine's
`compute_born` on the conventional sign branch, which needs a receptive field
of one `r_max` (one layer, or local blocks for layers 2+); for any depth,
`mace_er.model.born.born_charges_reference(model, atoms)` takes the explicit
autograd Jacobian of the batched model instead, an independent check (slow,
and the cell must be larger than twice `receptive_hops × r_max`).

## Python access

```python
import torch, mace_er
from mace_er.model import MACEER

# .to(): see troubleshooting.md
model = torch.load("water.model", weights_only=False).to("cuda")
out = model(batch, compute_force=True, compute_stress=True)
out["energy"], out["forces"], out["charges"], out["energy_long_range"]
model.set_long_range(method="ewald", accuracy=1e-8)  # runtime settings
model.set_charge_filter(False)  # simulation-time override
```
