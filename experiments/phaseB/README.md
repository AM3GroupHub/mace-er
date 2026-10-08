# Phase B: parity features and the SiC two-stage recipe

Roadmap B ([`docs/roadmap-plan-2026-10.md`](../../docs/roadmap-plan-2026-10.md)).
Code and tests are in the package; this directory holds the SiC recipe.

| | feature | tests |
|---|---|---|
| B.1 | `long_range.charge_filter: [c_t, delta]` (trained filter; runtime override refused in training) | `tests/test_charge_filter.py` |
| B.2 | `--charge_shift_weight` / `--swa_charge_shift_weight` / `--charge_shift_loss` (deepmd-lr `ener_lr`) | `tests/test_neutrality_loss.py` |
| B.3 | `long_range.charge_head_map: {head: owner}` (deepmd-lr `charge_same_as`) | `tests/test_charge_head_map.py` |
| B.4 | `mesh_follow_cell` (term), `LongRangeCalculator(mesh_follow_cell="once")` | `tests/test_mesh_follow.py` |
| B.5 | charge head transferred in foundation fine-tuning | `tests/test_finetune_charge_head.py` |
| B.6 | SiC (Si/diamond interface) recipe, below | `sic/check_l11_l32.py` |

## SiC recipe (`sic/`)

Data: deepmd-lr `experiments/nemd/dataset` (Si/diamond interfaces, C and Si,
DeePMD npy). `sic/prepare_data.sh` converts it with
`scripts/deepmd_npy_to_extxyz.py` into `sic/data/` (not tracked, 265 MB):

| file | frames (TTT + TTF) | labels |
|---|---|---|
| `distill_{train,valid}.xyz` | 2449 + 269 / 285 + 115 | MACE-MH-1 |
| `dft_{train,valid}.xyz` | 759 + 86 / 115 + 31 | r2SCAN DFT |
| `mace_{train,valid}.xyz` | 866 + 123 / 80 + 73 | MACE-MH-1 (replay) |

`blind_test/` is never read. deepmd-lr's four heads (`ttt/ttf × dft/mace`)
become two: heads are label sources, and bulk vs slab is MACELR's per-graph
`pbc` dispatch (3D PME, or PME + Yeh–Berkowitz on a 480 Å open axis).

```bash
cd experiments/phaseB/sic
bash prepare_data.sh
bash train.sh stage1     # distill, 100 epochs, batch 2, --charge_shift_weight 100
bash train.sh stage2     # heads dft + mace from stage 1, 60 epochs, lr 1e-3,
                         # charge_filter [0.0035, 0.0015], charge_head_map {mace: dft}
python check_l11_l32.py --model work/sic_s2/sic_s2.model --json results/check_l11_l32.json
```

`LAYERS=2` follows a two-layer DP1 decision. The gates of `check_l11_l32.py`
(filtered model, `dft` head): ≥ 99 % of bulk atoms (> 10 Å from interface
and surfaces) exactly uncharged, `|Σq| ≤ 1e-10 e`, `|Q_lower(L32) −
Q_lower(L11)| ≤ 0.05 e`, `|E_lr|/N ≤ 0.05 meV`, finite forces.

### Smoke run (2026-10-08, GB10, while the Phase A queue was training)

Both stages and the check run end to end on a 16-frame subset (16 channels,
one epoch each); the stage-2 model loads the stage-1 charge head
(`Transferred the foundation charge head`). Untrained, the gates fail as they
must, and the unfiltered run shows the failure mode the filter exists for:

| cell | atoms | `Q_lower` unfiltered (e) | `E_lr/N` unfiltered (meV) | peak memory, f64, 16 ch |
|---|---|---|---|---|
| L11 | 11,840 | 57.6 | 1,054 | 11.0 GiB |
| L32 | 33,408 | 164.3 | 8,635 | 31.6 GiB |

The dipole across the interface grows with thickness (deepmd-lr's C/Si
lesson). Memory at L32 with 64 channels is the open risk for the real check
(float32 or a smaller evaluation batch are the levers).

Stock-MACE note found here: `load_foundations_elements` turns
`radial_embedding.bessel_fn.bessel_weights` into a `Parameter` that no
optimizer group lists, so fine-tuning never trains it; mace-lr logs it
instead of refusing.

**Training status:** not started. The GPU is running the Phase A queue
(about five days); stage 1 (≈ 15 h at one layer) and stage 2 (≈ 8 h) follow it,
with the layer count from DP1.
