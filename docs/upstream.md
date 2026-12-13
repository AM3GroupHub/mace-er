# Upstream map: how mace-er hooks into mace-torch

`mace_er/register.py` patches mace-torch **0.3.15** by name and
relies on line-verified behaviour. This file maps each patch to the upstream
lines an ACEsuit/mace pull request would change instead, and records the
upstream defects found along the way. Paths are relative to the installed
`mace/` package. Nothing here has been filed upstream yet.

## Patches → upstream lines

| mace_er patch | upstream location (mace-torch 0.3.15) | what a PR would change |
|---|---|---|
| `--model` choices extended with `MACEER` (argparse, wrapper CLI) | `tools/arg_parser.py:134-146` | add `"MACEER"` to the `choices` list |
| `--lr_arguments` (YAML/JSON file, inline JSON or a block nested in the `--config` YAML) | `tools/arg_parser.py:423` (`--les_arguments`) | sibling argument |
| `--interaction` choices extended with `LocalResidualInteractionBlock` (argparse, wrapper CLI) | `tools/arg_parser.py:201-213` | add the name to the `choices` list |
| `mace.modules.interaction_classes` gains `LocalResidualInteractionBlock` (`register.install_core`) | `modules/__init__.py:58-65` | add the entry (the block itself would be `modules/blocks.py`) |
| `_build_model` returns `MACEER` for `MACELES`/`FoundationMACELES` when `args.lr_arguments` is set | `tools/model_script_utils.py:269-273, 333-354` | a `MACEER` / `FoundationMACEER` branch |
| foundation-fine-tuning gate accepts the alias | `tools/model_script_utils.py:79-83` (literal list), `116-118` (rename) | add `"MACEER"` to the list; rename to `FoundationMACEER` |
| vendored `extract_config_mace_model` (+ `lr_arguments` in the config) | `tools/scripts_utils.py:227-229` (class-name early return), body `227-325` | add `"MACEER"` and serialise `lr_arguments` |
| `get_params_options` gains a `charge_readouts` group | `tools/scripts_utils.py:786-878` | one more parameter group (no catch-all exists today) |
| `remove_pt_head`'s slicing rules — kept: MACEER's state-dict keys obey its substring rules (`tests/test_state_dict_keys.py`); the wrapper below only adds the `charge_head_map` step | `tools/scripts_utils.py:388-461` (`397`, `405`, `415-458`) | nothing, provided the naming rule holds |
| vendored `extract_config_mace_model` stores a real `MLP_irreps` for one-layer models (0.3.15 stores the int `1`, which crashes `remove_pt_head`) | `tools/scripts_utils.py:274-278` | `o3.Irreps("1x0e")` for `num_interactions == 1` (0.3.16 does this) |
| `remove_pt_head` wrapper (also rebound in `cli/run_train.py`, `cli/select_head.py`): a head mapped by `charge_head_map` takes its owner's sliced charge head | `tools/scripts_utils.py:356-461` | nothing upstream; MACEER-specific |
| `get_loss_fn` / `get_swa` wrapped (bound in `cli/run_train.py`) to add the neutrality penalty | `tools/scripts_utils.py:629-778` | a loss-wrapper hook |
| `--enable_cueq True` for MACEER: the wrapper clears the flag and a `configure_model` wrapper (bound in `cli/run_train.py`) converts after the model is built; saved models rewritten as e3nn | `cli/run_train.py:775-778` (class-name `assert`), `1041-1043` | add the class to the allow-list |
| `EquivariantProductBasisBlock.forward`: cuEquivariance path uses `argmax` instead of `torch.nonzero` (no host sync) | `modules/blocks.py:444` | `node_attrs.argmax(dim=1)` |
| `eval_configs` reads `total_charge`/`charges` keys | `cli/eval_configs.py:141` (BEC gate), `160` (default empty `KeySpecification()`) | use `KeySpecification.from_defaults()` and expose the key flags |
| `MACECalculator` copies `charges`, `energy_short_range`, `energy_long_range` | `calculators/mace.py:357-368` (`tensor_shapes` property list) | add the keys |
| `MACELoss` logs `lr_share_inter`, `mean|q|`, `max|q|` | `tools/train.py:566` (instantiation), `589` (class) | optional extra metrics |

## Upstream defects to report

cuEquivariance (mace-torch 0.3.15, cuequivariance-torch 0.12.0):
`convert_cueq_e3nn.run` leaves the rebuilt model on the CPU whatever
`device` says; and a cuEquivariance MACE does not survive
`torch.save`/`torch.load` (its fused convolution then fails with "the number
of inputs must match the number of inputs of the polynomial"), which also
breaks the `.model` files `--only_cueq` writes. mace-er moves the model,
saves e3nn files and rebuilds on load (`mace_er.cueq.rebuild`).

`convert_e3nn_cueq.run` sets `conv_fusion=(device == "cuda")`
(`cli/convert_e3nn_cueq.py:204`). A numbered device such as `"cuda:1"`
therefore gets the unfused convolution, which holds per-edge messages. On one
B200 with a 29,160-atom cell in float32, an unfused charge-only model took
65.5 ms per MD step instead of 41.3 ms and peaked at 25.4 GiB instead of
10.3 GiB. mace-er calls the converter with `"cuda"` while the requested GPU is
current (`mace_er.cueq._on_device`). Upstream, the test could be
`torch.device(device).type == "cuda"`.

Minor, ACEsuit/mace: with `--loss stress` on a dataset without stress labels the
end-of-training plot fails with `KeyError: 'rmse_stress'` ("Plotting failed"),
harmless but noisy; and `torch.load(..., map_location=...)` leaves e3nn's
compiled Wigner constants on the saving device (the calculator's `.to(device)`
hides it).


### ACEsuit/mace 0.3.15 — one-layer multi-head models cannot be reduced by `remove_pt_head`

`extract_config_mace_model` stores `MLP_irreps = 1` (an int) whenever
`num_interactions == 1` (`tools/scripts_utils.py:274-278`), and
`remove_pt_head` then fails at `model_config["MLP_irreps"].count((0, 1))`
(`tools/scripts_utils.py:399`) with `AttributeError: 'int' object has no
attribute 'count'` for every one-layer model with more than one head —
i.e. every one-layer multi-head fine-tune. 0.3.16 stores `o3.Irreps("1x0e")`.
The vendored copy in `mace_er/register.py` does the same for `MACEER` (with
the per-head width of an `mlp` charge head as the scalar count, which is what
the slicing needs); stock one-layer models still go through the original and
stay broken on 0.3.15 (pinned by `tests/test_one_layer.py`).

Related, same release: `--use_last_readout_only True` with
`--num_interactions 1` builds a model with **no readouts** (the only readout
is the first layer's, which the flag drops; `modules/models.py:209-218`), and
training fails later with an empty `torch.stack`. `mace_er_run_train` refuses
the combination for every model.

### ACEsuit/mace — `MACELES` has an identically zero long-range virial

`mace/modules/utils.py::prepare_graph` binds `positions = data["positions"]`
and `cell = data["cell"]` **before** `get_symmetric_displacement` and then
writes the strained positions only back into `data["positions"]`
(`utils.py:606-607, 622`); the strained cell computed at `utils.py:100-101` is
used for the edge shifts and discarded. `GraphContext.positions/cell` are
therefore unstrained. `MACELES.forward` feeds exactly those to `les`
(`modules/extensions.py:216-217`), so `∂E_lr/∂D ≡ 0`: the long-range
contribution to virials and stress is silently missing while forces are
correct. Verified by finite differences (the
`data["positions"]` + `cell + cell @ sym(D)` construction reproduces the FD
strain derivative to 1e-11; the MACELES pattern gives exactly 0). Also:
`node_energy` excludes `E_lr` (`extensions.py:211`).

Status: to be filed; the reproducer is `tests/test_joint_model.py` (finite-difference stress with the long-range virial).

### NVIDIA/nvalchemi-toolkit-ops 0.4.1 — PME energy/gradient culling inconsistency

Energy spread/gather kernels skip stencil weights ≤ 1e-8
(`nvalchemiops/math/spline.py:1293, 1355, 1450, 1843, 1908`; comment at
`1444-1449`), the gradient kernels use `grad_mag > 0` (`1455-1461`). PME forces
are then the gradient of an un-culled function, not of the returned energy:
`max|F_analytic − F_FD|` ≈ 2e-5..4e-4 e²/Å² for orders 3–6 (float64, 64 unit
charges, L 12 Å, α 0.5, mesh 24³), independent of the FD step; explicit Ewald
8.9e-10. Harmless for training, but it breaks tight FD tests and gives NVE a
small drift floor (pinned in `tests/test_pme_physics.py`).

Status: to be filed with that test as the reproducer.

Also worth reporting there: with a cell that requires
grad, `d/d(cell)` and `d/d(positions)` of the PME *charge gradient*
(`compute_charge_gradients` path / double backward of `dE/dq`) are ~3e-5
relative off finite differences, while the reverse order used in training
(`d/dq` of the position and strain gradients) is exact to 1e-10;
`spline_order ≥ 7` silently returns `−E_self`;
`ewald_reciprocal_space` double backward was wrong for a non-uniform per-atom
cotangent (40 % error) while per-system cotangents were exact (fixed in
0.5.0, which mace-er now requires); a shuffled
(non-contiguous) `batch_idx` is silently wrong for Ewald; a zero cell returns
NaN silently; no `torch.vmap` batching rules are registered for any
`nvalchemiops::*` op, and on CUDA `torch.vmap` over Hessian rows of the
long-range energy fails inside TorchScript once the scripted e3nn blocks have
been profiled ("Cannot access data pointer of Tensor that doesn't have
storage"), so `mace_er.model.hessian` takes the long-range Hessian one row
at a time (every op on that path has a registered double backward; third
derivatives do not exist).
