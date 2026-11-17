#!/usr/bin/env python
"""e3nn against cuEquivariance on trained models: every result, Born tensor and α (docs/multipoles.md).

::

    python -u scripts/dipole_cueq_parity.py u=u.model aniso=aniso.model \\
        --frames train-H2O_RPBE-D3.xyz --count 10 --json parity.json

Per model and dtype (float64, float32), two ``LongRangeCalculator``s on the
GPU: ``enable_cueq=False`` (e3nn) and the default (cuEquivariance when it is
installed; the JSON records which ran). Over the first ``--count`` frames:
the largest absolute difference of every array result of the calculator
(energy, forces, charges, dipoles, α, induced terms ...), and in float64 of
every Born part of :func:`mace_lr.model.born.born_charges_multipole`
(``Z``, ``Z_q``, ``Z_q_pair``, ``Z_dq``, ``Z_u``, ``Z_les``), with the
largest magnitude of each for scale.
"""

from __future__ import annotations

import argparse
import json
import sys

import ase.io
import numpy as np


def results(calc, frames, born: bool) -> list[dict[str, np.ndarray]]:
    from mace_lr.model.born import born_charges_multipole

    out = []
    for frame in frames:
        atoms = frame.copy()
        atoms.calc = calc
        atoms.get_potential_energy()
        row = {
            key: np.asarray(value, dtype=np.float64)
            for key, value in calc.results.items()
            if isinstance(value, np.ndarray | float | int)
            and not isinstance(value, bool)
        }
        if born:
            for key, value in born_charges_multipole(calc.models[0], atoms).items():
                if isinstance(value, np.ndarray):
                    row[f"born:{key}"] = np.asarray(value, dtype=np.float64)
        out.append(row)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("models", nargs="+", help="label=path/to/model")
    p.add_argument("--frames", required=True)
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--json", required=True)
    p.add_argument("--device", default="cuda", help="cpu: a smoke test, e3nn twice")
    args = p.parse_args()

    from mace_lr.ase import LongRangeCalculator
    from mace_lr.cueq import is_cueq

    frames = ase.io.read(args.frames, index=f":{args.count}")
    report = {"frames": args.frames, "count": len(frames), "models": {}}
    for item in args.models:
        label, path = item.split("=", 1)
        report["models"][label] = {"path": path}
        for dtype in ("float64", "float32"):
            runs, ran = {}, {}
            for flag in (False, None):
                calc = LongRangeCalculator(
                    model_paths=path,
                    device=args.device,
                    default_dtype=dtype,
                    enable_cueq=flag,
                )
                ran[str(flag)] = is_cueq(calc.models[0])
                runs[flag] = results(calc, frames, born=dtype == "float64")
            diff = {}
            for key in runs[False][0]:
                if key not in runs[None][0]:
                    continue
                a = [r[key] for r in runs[False]]
                b = [r[key] for r in runs[None]]
                diff[key] = {
                    "max_abs_diff": max(
                        float(np.abs(x - y).max()) for x, y in zip(a, b, strict=True)
                    ),
                    "max_abs": max(float(np.abs(x).max()) for x in a),
                }
            report["models"][label][dtype] = {"cueq": ran, "diff": diff}
            print(f"{label} {dtype} cueq {ran}", flush=True)
            for key, d in diff.items():
                print(
                    f"  {key:28s} max |diff| {d['max_abs_diff']:.3e}  (max |value| {d['max_abs']:.3e})"
                )
    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    print("wrote", args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
