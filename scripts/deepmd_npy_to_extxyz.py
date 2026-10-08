#!/usr/bin/env python
"""Convert DeePMD npy systems to extxyz with MACE's ``REF_*`` keys.

Each system directory holds ``type.raw`` and ``set.*/{coord,box,energy,force}.npy``
(and ``virial.npy`` when the frames are 3D periodic). ``type.raw`` is read as
**atomic numbers** when ``type_map.raw`` is the full periodic table (index =
atomic number, as in the Si/diamond dataset), otherwise as indices into
``type_map.raw``. The periodicity is given per call (``--pbc TTT`` / ``TTF``)
because DeePMD stores none. Writes ``REF_energy``, ``REF_forces`` and, with a
virial, ``REF_virials`` (3x3, eV) plus ``REF_stress`` (= -virial / volume,
Voigt-free 3x3), ``config_type`` and ``system`` in ``info``. Usage::

    python scripts/deepmd_npy_to_extxyz.py out.xyz sys_dir [sys_dir ...] --pbc TTF
"""

from __future__ import annotations

import argparse
import glob
import os

import ase.data
import ase.io
import numpy as np
from ase import Atoms


def read_system(path: str, pbc: list[bool], config_type: str | None) -> list[Atoms]:
    types = np.loadtxt(os.path.join(path, "type.raw"), dtype=int, ndmin=1)
    map_path = os.path.join(path, "type_map.raw")
    type_map = open(map_path).read().split() if os.path.exists(map_path) else None
    if type_map and len(type_map) > 100 and type_map[0] == "X":
        numbers = types  # full periodic table: type = atomic number
    elif type_map:
        numbers = np.array([ase.data.atomic_numbers[type_map[t]] for t in types])
    else:
        raise ValueError(f"{path}: no type_map.raw")
    frames = []
    for set_dir in sorted(glob.glob(os.path.join(path, "set.*"))):
        coord = np.load(os.path.join(set_dir, "coord.npy")).reshape(-1, len(types), 3)
        box = np.load(os.path.join(set_dir, "box.npy")).reshape(-1, 3, 3)
        energy = np.load(os.path.join(set_dir, "energy.npy")).reshape(-1)
        force = np.load(os.path.join(set_dir, "force.npy")).reshape(-1, len(types), 3)
        virial_path = os.path.join(set_dir, "virial.npy")
        virial = (
            np.load(virial_path).reshape(-1, 3, 3)
            if os.path.exists(virial_path)
            else None
        )
        for k in range(len(coord)):
            atoms = Atoms(numbers=numbers, positions=coord[k], cell=box[k], pbc=pbc)
            atoms.info["REF_energy"] = float(energy[k])
            atoms.arrays["REF_forces"] = force[k].astype(np.float64)
            if virial is not None:
                atoms.info["REF_virials"] = virial[k].astype(np.float64)
                atoms.info["REF_stress"] = -virial[k] / atoms.get_volume()
            atoms.info["system"] = os.path.basename(os.path.normpath(path))
            if config_type:
                atoms.info["config_type"] = config_type
            frames.append(atoms)
    return frames


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target")
    parser.add_argument("systems", nargs="+")
    parser.add_argument("--pbc", required=True, choices=["TTT", "TTF", "FFF"])
    parser.add_argument("--config_type", default=None)
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args(argv)
    pbc = [c == "T" for c in args.pbc]
    frames = []
    for system in args.systems:
        frames += read_system(system, pbc, args.config_type)
    ase.io.write(args.target, frames, format="extxyz", append=args.append)
    n_atoms = sum(len(a) for a in frames)
    print(f"{args.target}: +{len(frames)} frames, {n_atoms} atoms ({args.pbc})")


if __name__ == "__main__":
    main()
