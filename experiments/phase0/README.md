# Phase 0 measurements (2026-09-18, GB10 sm_121, mace-lr env)

Output of `scripts/env_smoke.py` (gates T0.1–T0.3) on the day the environment
was built. `*_cold.json` were run with `--cold-cache` (empty warp kernel cache,
a true first compile); `*_warm.json` with the shared `~/.cache/warp/1.17.0`.

| quantity | cuda | cpu |
|---|---|---|
| first PME call, cold kernel cache | 3.11 s | 2.44 s |
| first PME call, warm cache | 0.48 s | 0.38 s |
| steady-state PME call (16 atoms, 32³, order 6) | 1.6–2.3 ms | 3.2–4.5 ms |
| PME vs pure-torch oracle, relative | 7.76e-8 | 7.76e-8 |
| explicit Ewald vs oracle, relative | 1.1e-15 | 8.7e-16 |
| force-loss d/dq, PME vs Ewald, relative | 1.5e-6 | 1.5e-6 |

Oracle for the fixed recipe: recip +5.124510872807, self +9.211420445577,
total −4.086909572769 e²/Å (= −58.85004843 eV); the planning-session literal
is reproduced to 1e-14. warp 1.17.0 reports toolkit (12, 9) (the PyPI wheel is
a CUDA 12.9 build) on driver (13, 0).
