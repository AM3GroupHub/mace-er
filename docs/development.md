# Development

## Tests

```bash
pytest -q                 # CPU and, when available, CUDA
pytest -q --device cpu    # CPU only
pytest -q --runslow       # also the slow physics tests (NVE drift, CLI runs)
```

float64 is the reference dtype of every test. No test is marked as an
expected failure: known nvalchemiops defects are pinned by tests that pass
while the defect is there and fail (or skip) once upstream fixes it
(`test_pme_physics`, and a tolerance band in `test_lr_term`). One test
(`test_lr_term.py::TestTiming`) checks the wall-clock cost of the
long-range term and fails on a GPU shared with another job.

| area | tests |
|---|---|
| environment, the nvalchemiops engine | `test_env`, `test_pme_physics` |
| the long-range term | `test_lr_term`, `test_isolated_term`, `test_argcheck`, `test_system_term` |
| the model | `test_charge_head`, `test_charge_envelope`, `test_joint_model`, `test_pbc_dispatch`, `test_one_layer`, `test_locality`, `test_graph_forward`, `test_hessian` |
| registration with MACE | `test_plugin_registration`, `test_state_dict_keys`, `test_finetune_charge_head`, `test_charge_head_map` |
| training features | `test_charge_filter`, `test_neutrality_loss`, `test_mesh_follow`, `test_training_smoke` |
| tools | `test_ase_calculator`, `test_gpu_graph` (the GPU graph against MACE's: calculator, `data_loader`, Born charges, `eval_configs`), `test_stress_on_demand`, `test_cli_tools`, `test_md_conservation` |
| the MD engine | `test_nlist`, `test_nvalchemi`, `test_born`, `test_md`, `test_optimize`, `test_thermo`, `test_sync` |
| cuEquivariance | `test_cueq` (skipped without the packages) |
| latent dipoles and induced terms | `test_multipole_sums` (the torch sums against `oracles/multipoles`), `test_multipole_pme` (the PME route, GPU only), `test_induced`, `test_multipole_model`, `test_multipole_response` (Born charges, `ε_e`, the calculator and CLI outputs) |

## Package layout

```
mace_er/
  model/      MACEER, the shared short-range block, the graph-level forward,
              local_block.py (the strictly local block), locality.py (receptive_hops),
              last_layer.py (the last layer with l > 0 kept), born.py (Born charges)
  fitting/    the charge head, projection, charge filter; multipole.py (the u, κ, α readouts)
  lr/         the long-range term: term.py (training, per-graph dispatch),
              system.py (MD, one system, no host reads), isolated.py (the
              chunked isolated sum), induced.py (Δq, Δu, χ, ε_e),
              multipole_pme.py (charges and dipoles on the PME mesh, with Φ
              and E), reference/ (pure torch, multipole_torch.py among them)
  cli/        mace_er_run_train, _eval_configs, _diagnose, _env_smoke
  nvalchemi/  the GPU MD engine (neighbour list, partitioning, evaluator, integrators)
  ase.py      LongRangeCalculator
  gpu_graph.py the calculator's MACE batch built on the GPU (the engine's neighbour list)
  io.py       load_model, data_loader (shared by the tools and the engine)
  cueq.py     cuEquivariance conversion
  register.py how MACEER is hooked into mace-torch 0.3.15
  loss.py     the neutrality penalty
  argcheck.py the long_range block
tests/
  oracles/    independent references only the tests use (NumPy Ewald, torch-pme)
              and the shared point-charge systems
  model_utils.py, engine_fixture.py   model and system builders
  paths.py, training_cli.py           repository paths, the training command line
  long_range.yaml                     the block the training runs use
```

## How the plugin hooks into MACE

MACE has no plugin registry. `import mace_er` replaces a few functions of
mace-torch 0.3.15 in memory (model construction, config extraction,
optimiser groups, `remove_pt_head`, foundation transfer); the training CLI
additionally aliases `--model MACEER` to `MACELES` (the only name that passes
MACE's model checks), wraps the loss for the neutrality penalty and extends
MACE's metrics. Nothing is changed on disk, and stock models go through the
original code. [`upstream.md`](upstream.md) maps every hook
to the upstream lines a pull request would change, and lists the upstream
defects found on the way.

## Releasing

Releases go to PyPI through `.github/workflows/publish.yml` with PyPI's
Trusted Publishing: PyPI accepts uploads from that workflow in
`AM3GroupHub/mace-er` through the `pypi` environment, and no token is stored
anywhere.

1. Set `__version__` in `mace_er/__init__.py` (the only place the version is
   written; `pyproject.toml` reads it) and merge the change into `main`.
2. On GitHub, publish a release with a new tag `v<version>` on `main`.
3. The workflow builds the sdist and the wheel, checks that the tag matches
   the version, and waits for a reviewer's approval on the `pypi`
   environment before uploading.

A version number can be uploaded once only: PyPI refuses it again even after
the release is deleted.

## Conventions for contributions

- Format and lint with `ruff format` and `ruff check` (`pyproject.toml`).
- New features come with tests that compare against an independent
  reference (finite differences, the explicit Ewald sum, the batched model).
- `.model` files are pickled whole, so models saved by older versions must
  keep loading. A field added to a settings dataclass takes its default on
  load; an attribute added to a pickled module needs a `__setstate__` default
  (see `LongRangeEnergy`); a pickled class or hook is never renamed or moved
  (`tests/test_plugin_registration.py::TestSerialisation` lists them).
