# Phase 2 measurements (2026-09-18, GB10 sm_121, mace-lr env)

Behind the Phase 2 gates (`pytest tests/test_charge_head.py tests/test_joint_model.py
tests/test_pbc_dispatch.py tests/test_plugin_registration.py tests/test_state_dict_keys.py`,
float64, tiny model: r_max 4 Å, 2 layers, 16 channels, L_max 1).

| Gate | Quantity | Measured |
|---|---|---|
| T2.1 | `energy − (energy_short_range + energy_long_range)`; `Σ node_energy − energy` | 2e-15; 7e-15 |
| T2.2 | forces vs central FD (h 1e-4), `reference` | max 3.2e-8 eV/Å |
| T2.2 | virials/stress vs FD strain, `reference`, long-range virial included | max 1.8e-7 eV |
| T2.3 | `Σ charges − total_charge` per graph | 3e-18 |
| T2.9 | `extract_model` round trip | 0.0 |

T2.12 initialisation statistics on 4 deepmd-lr water frames (192 atoms each,
`H2O_BEC.xyz`, label force RMS 0.746 eV/Å), alpha auto = 0.6, PME 12³:

| charge_scale | seed | rms q (e) | max \|q\| (e) | \|E_lr\|/N (meV/atom) | rms F_lr / label RMS | lr_share_inter |
|---|---|---|---|---|---|---|
| 0.1 | 0 | 0.0122 | 0.0205 | 0.71 | 0.24 % | 2.4e-3 |
| 0.1 | 1 | 0.0223 | 0.0329 | 2.39 | 0.14 % | 3.0e-2 |
| 0.1 | 2 | 0.0126 | 0.0210 | 0.76 | 0.38 % | 4.6e-2 |
| 0.01 | 0–2 | 0.0012–0.0022 | 0.0021–0.0033 | 0.01–0.02 | 0.001–0.004 % | 2e-5–5e-4 |

The plan's placeholders (|E_lr|/N ≤ 50 meV/atom, rms F_lr ≤ 10 %) were
therefore tightened to ≤ 10 meV/atom and ≤ 2 % with rms q in [0.003, 0.1] e;
the grafting default 0.01 starts two orders of magnitude below that.

Findings that corrected the plan: `import mace.tools` itself imports
matplotlib (via `finetuning_utils`), so a light `install_core` can only avoid
`mace.cli.run_train`; `mace.tools` re-exports its `train` *function*, which
shadows the `mace.tools.train` submodule under attribute access (the MACELoss
rebinding goes through `importlib.import_module`).
