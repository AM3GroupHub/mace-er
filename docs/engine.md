# The MD engine (`mace_lr.nvalchemi`)

Ported from deepmd-lr's engine (`dev-md` @ `3967793`, `deepmd_lr/nvalchemi`,
LGPL-3.0-or-later like this package). It runs MACE and MACELR models on the
GPU without ASE in the loop: a GPU-direct neighbour list, spatial
partitioning across devices, ASE-style integrators, FIRE relaxation and a
device-resident `Thermo`. deepmd-lr's `docs/partitioned-md.md` and `docs/md.md`
describe the machinery; this page records what is different for MACE.

```python
from ase import units
from mace_lr.nvalchemi import Langevin, build_evaluator, read_structure

atoms = read_structure("water.xyz")                 # bulk cell, or a slab (one open axis)
ev = build_evaluator("water.model", atoms)          # one GPU
md = Langevin(ev, atoms, timestep=0.5 * units.fs, temperature_K=300, friction=0.01)
md.run(10_000)
```

## Depth: partitioning is one-hop

The partitioned path builds a halo of `r_max` plus a skin, searches edges
only into owned atoms, and assumes that an atom's energy and latent charge
depend only on its own edges. That is exactly a MACE with **one interaction
layer** (`num_interactions = 1`, receptive field `r_max`). Hence:

| | one device | two or more partitions | Born charges / field |
|---|---|---|---|
| `num_interactions = 1` | yes | yes | yes |
| `num_interactions ≥ 2` | yes (the whole periodic system, no ghosts) | refused | refused |

The Born tensor is deepmd-lr's one-VJP formula (one backward of the summed
raw charges per partition), exact only for one hop; like deepmd-lr's, it is
the local, translation-invariant tensor, not the derivative of `Σ q r`
(`mace_lr/nvalchemi/born.py`).

## The model seam

`EngineModel` (`model_api.py`) gives a MACE model the surface deepmd-lr's
engine calls (`get_rcut`, `get_type_map`, `has_long_range`,
`long_range_energy_for`, `trained_charge_filter`) and a graph forward on the
engine's edges. MACE takes the edge vectors directly
(`MACELR.forward_graph`, built on the same `short_range_block` as training,
bit-identical), so the engine's vectors are the only autograd leaf:

```
forward every partition  ->  E_sr (owned), raw charges (owned)
gather raw charges       ->  project onto Q, charge filter, PME  ->  w = dE_lr/dq_raw
per partition            ->  grad(E_sr.sum() + (raw * w).sum(), [x_nodes, eps])
```

one backward per partition for the short-range force, the charge-response
force and both virials (deepmd-lr needed three, around its captured
descriptor features). Conventions: the engine's `edge_vec = x_src - x_dst`
is minus MACE's `vectors`; the adapter negates it once.

## Options specific to the port

- `edge_padding="compact"` (default) hands MACE the real edges only (one
  host read per partition and step); `"masked"` keeps the list's fixed
  capacity and replaces the tail by inert edges (node 0 to itself at
  `2 r_max`: exactly zero through the polynomial cutoff and ZBL's covalent
  cutoff), one read fewer. DeePMD's two zero-length guard edges never reach
  MACE: its Bessel basis, ZBL and Agnesi transform divide by r.
- `response_mode="retain"` (default) keeps each partition's graph until the
  global long-range step; `"recompute"` evaluates charges without a graph and
  recomputes each partition before its backward (one graph alive at a time).
- `report_terms=True` reports `force_short_range`, `force_charge_response`
  and the virial parts separately (one more backward).
- `total_charge` and `head` replace deepmd-lr's `charge_spin`; there is no
  compression (`compress=`) and no DeePMD type-map handling: types index the
  model's `atomic_numbers`.

## Guarantees (tests)

| test file | what |
|---|---|
| `test_system_term.py` | the engine's long-range term equals the training term; no host read per call |
| `test_graph_forward.py` | `forward_graph` equals the batched forward (1 and 2 layers, heads, `charge_head_map`); padding inert; zero-length edges not finite |
| `test_nlist.py` | the GPU list equals ASE's `primitive_neighbor_list` (periodic, triclinic, slab, unwrapped, halos, growth, no sync) |
| `test_nvalchemi.py` | 1/2/4/8 partitions equal MACELR's batched forward (charges 1e-10 e, energy and forces 1e-8, virial 1e-7); FD forces and virial of the assembled pipeline; charged cells; the charge filter; slabs; mesh rules; unwrapped coordinates; barostat walk; depth refusals; all modes agree to 1e-10 |
| `test_born.py` | sum rule, the pair formula from a finite-difference jacobian (1e-7), covariance, partitioned = serial, field force, CSR kernel |
| `test_md.py`, `test_thermo.py` | integrators equal their kernel loops, checkpoints, barostats, FIRE, slabs, fixed atoms; engine NVE equals ASE's VelocityVerlet on `LongRangeCalculator` (1e-6 eV over 100 steps, `--runslow`) |
| `test_sync.py` | downloads per step: compact 2 (1 device) / 4 (2 partitions), masked 1 / 2; no pageable upload, no `nonzero`/`bincount` |

## Cost

Measured on the GB10 (sm_121) on 2026-10-08, **while the Phase A trainings
shared the GPU** (upper bounds; the uncontended table follows the queue).
Phase A-shaped one-layer MACELR (64 channels, mlp charge head), one device,
compact edges:

| atoms | float64 | float32 | peak memory f64 |
|---|---|---|---|
| 192 | 64 ms/step | 33 ms/step | 0.39 GiB |
| 1,536 | 408 ms/step | 164 ms/step | 3.0 GiB |

An uncontended energy-plus-force evaluation of the same model was 16 / 8 ms at
192 atoms. e3nn MACE is far heavier per atom than deepmd-lr's compressed
DPA4C (55 ms/step for a 33k-atom slab); cuEquivariance (roadmap C′) and
`response_mode="recompute"` are the levers.
