# Evaluation and diagnostics

## The ASE calculator

```python
from mace_lr.ase import LongRangeCalculator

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
| `mesh_follow_cell="once"` (default) | size the PME mesh from the first periodic cell — never coarser than `1/(2α)` (`1/(2.7α)` with dipoles or induced terms, `1/(3.8α)` with quadrupoles), so a supercell gets a finer mesh than the training cell — then keep it (smooth under NPT). A slab's open axis is sized from `slab_open_axis_length`, which `"once"` then requires. `"always"` re-derives it each call, `"never"` keeps the trained mesh |
| `charge_filter=` | override a trained charge filter: `False` off, `(c_t, delta)` another one |
| `eps_inf=` | high-frequency dielectric constant of the medium (default 1): `charges` and `charges_raw` are reported times `√ε∞`, the MD engine's convention ([md.md](md.md#born-charges-and-an-external-field)), and so are the dipoles and induced charges of a model with them; a model with a polarizability keeps its outputs latent and adds `chi`, `eps_e` and the system `polarizability` instead ([multipoles.md](multipoles.md#outputs)); energies and forces are unchanged |
| `enable_cueq=None` (default) | cuEquivariance kernels on a CUDA device when they are installed, e3nn otherwise; `True` requires them, `False` keeps e3nn. Exact to round-off and faster; a model the converter refuses runs in e3nn with a warning under the default |
| `product_chunk=` | run the product blocks over that many atoms at a time: the same results to round-off at a lower peak memory in e3nn, nothing gained under cuEquivariance ([multipoles.md](multipoles.md#cuequivariance-and-memory)) |
| `neighbor_list="auto"` (default) | where the graph is built: on the GPU when `device` is CUDA, else MACE's host path. `"gpu"` insists on the GPU, `"cpu"` keeps MACE's matscipy and `AtomicData` path ([below](#the-graph-on-the-gpu-and-the-stress-on-request)) |
| `stress="auto"` (default) | evaluate the stress only when ASE asks for it, and on every call after the first request. `"always"` is MACE's rule, every call ([below](#the-graph-on-the-gpu-and-the-stress-on-request)) |

By default, `charge` and `total_charge` must agree if both appear in
`atoms.info`. Set `info_keys={"total_charge": "net_charge", "total_spin": "spin"}`
to use a custom charge key. All energy results, including `node_lr_energy`,
use `energy_units_to_eV`; charges remain in elementary-charge units.

Stress is reported only for fully periodic atoms. A plain `ScaleShiftMACE`
(the short-range comparison model) is accepted too and simply has no charges.
A model with latent dipoles or induced terms adds its own outputs
([multipoles.md](multipoles.md#outputs)).

### The graph on the GPU and the stress on request

MACE's calculator builds every call's graph on the host (matscipy's
neighbour list, `AtomicData`, the collate) and evaluates the stress on every
call. With a CUDA `device`, `neighbor_list="auto"` builds the same batch on
the GPU instead: the MD engine's neighbour list, kept between calls, with
MACE's edges, shifts and padded cell. The results agree with MACE's path to
1e-10 in float64 (1e-5 relative in float32); only the order of the edges
within each sender differs (`tests/test_gpu_graph.py`). `mace_lr_eval_configs`,
`mace_lr_diagnose` (`--neighbor_list`), `mace_lr.io.data_loader` (`device=`,
`neighbor_list=`, default `"cpu"`) and the Born-charge functions take the
same option.

`stress="auto"` evaluates the stress only when a call's properties include
it (`get_stress`, an NPT integrator with a barostat, a cell filter), and on
every call after that, so such a run pays one extra evaluation at most.
NVT, NVE and fixed-cell relaxations never ask, so their trajectories carry no
stress: pass `stress="always"` to record the pressure of such a run. Atoms
that are not fully periodic never evaluate it. Nothing else changes, to
round-off (`tests/test_stress_on_demand.py`).

Both matter at large sizes. For 41,472 water atoms on one H200 in float32,
the host graph took 0.50 s per call and the stress 0.41 s; an NVT step fell
from 1,108 to 201 ms for a charge-only model and from 1,312 to 400 ms for a
model with latent dipoles, the rest being the model's forces. At 192 atoms
the gain is 1.2–1.4×, at 1,536 atoms 1.7–3.1×. A wire (one periodic axis) is refused on
either path.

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
`--eps_inf` (write `MACE_charges` times `√ε∞`, as the calculator and the
engine do; see [multipoles.md](multipoles.md#outputs) for models with
dipoles or a polarizability), `--total_charge_key`, and
`--neighbor_list auto|gpu|cpu` (where the batches are built; `auto`, the
default, builds them on the GPU when `--device` is CUDA). A model with
latent dipoles or induced terms also writes their per-atom arrays
([multipoles.md](multipoles.md#outputs)). (MACE's own
`mace_eval_configs` also loads a MACELR file but evaluates every frame at
total charge 0.)

Both this command and `mace_lr_diagnose` cast the loaded model and input
data to `--default_dtype` (`float64` by default), and both take
`--neighbor_list`. An Ewald `accuracy`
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

## Born charges against DFT

The comparison of the engine's Born tensors with a DFT `BEC` column is not
part of the repository: it is a local, git-ignored experiment script,
`experiments/test_eval/eval_bec.py` (deepmd-lr's `test_eval` protocol:
`--fit_configs` fits `√ε∞` on the validation set by least squares, the test
set is evaluated at that value, `--eps_inf` values are reported too, and
`--arrays` writes the tensors for parity plots). It uses the engine's
`compute_born` on the conventional sign branch, which needs a receptive field
of one `r_max` (one layer, or local blocks for layers 2+); for any depth,
`mace_lr.model.born.born_charges_reference(model, atoms)` takes the explicit
autograd Jacobian of the batched model instead, an independent check (slow,
and the cell must be larger than twice `receptive_hops × r_max`). Both give
qNEP's symmetrized pair form (B) by default since 2026-11-24, the form
`main`'s engine reports. `form="moment"` (the reference) and
`born_form="moment"` (the engine) give the local `∂P/∂r`, the moment form
(A), which was the default from 2026-11-12 to 2026-11-24. Both shift the
tensors' mean so that `Σ_i Z_i = Q I`, the acoustic sum rule. The pair form
keeps the rule as it is, so its shift is round-off. The moment form misses
the rule ([multipoles.md](multipoles.md#born-charges)), so it is kept for
tests and comparisons. `sum_rule=False` (the engine's `born_sum_rule=False`)
gives the raw tensors. For models with latent dipoles or induced terms,
`born_charges_multipole` returns every part of the tensor, `Z_q` in the pair
form by default, and `scripts/dipole_born_eps.py` fits `ε∞`
([multipoles.md](multipoles.md#born-charges)).

## Python access

```python
import torch, mace_lr
from mace_lr.model import MACELR

# .to(): see troubleshooting.md
model = torch.load("water.model", weights_only=False).to("cuda")
out = model(batch, compute_force=True, compute_stress=True)
out["energy"], out["forces"], out["charges"], out["energy_long_range"]
model.set_long_range(method="ewald", accuracy=1e-8)  # runtime settings
model.set_charge_filter(False)  # simulation-time override
```
