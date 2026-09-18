#!/usr/bin/env python
"""Rewrite ASE-calculator energies/forces/stress of an xyz file as MACE's REF_* keys.

deepmd-lr's water files carry ``energy=`` in ``info`` and a ``forces`` column,
which ASE turns into a SinglePointCalculator on read; MACE's ``--energy_key
energy`` path handles that with a warning, but ``REF_energy``/``REF_forces``/
``REF_stress`` are the defaults both projects can share. Usage::

    python scripts/xyz_add_ref_keys.py in.xyz out.xyz [--index :20]
"""

from __future__ import annotations

import argparse

import ase.io
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("target")
    parser.add_argument("--index", default=":", help="ASE frame slice, e.g. ':20'")
    args = parser.parse_args()
    frames = ase.io.read(args.source, index=args.index)
    if not isinstance(frames, list):
        frames = [frames]
    for atoms in frames:
        if atoms.calc is not None:
            results = atoms.calc.results
            if "energy" in results:
                atoms.info["REF_energy"] = float(results["energy"])
            if "forces" in results:
                atoms.arrays["REF_forces"] = np.asarray(results["forces"])
            if "stress" in results:
                atoms.info["REF_stress"] = np.asarray(results["stress"])
        for key in ("energy",):
            atoms.info.pop(key, None)
        atoms.arrays.pop("forces", None)
        atoms.calc = None
    ase.io.write(args.target, frames, format="extxyz")
    print(f"wrote {len(frames)} frames to {args.target}")


if __name__ == "__main__":
    main()
