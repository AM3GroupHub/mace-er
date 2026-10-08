#!/usr/bin/env python
"""Phase A data (roadmap A.2): deepmd-lr's water split with MACE ``REF_*`` keys.

Sources, read only, from the deepmd-lr checkout (``$DEEPMD_LR`` or the default
path below): ``experiments/water/H2O_RPBE-D3_train.xyz`` (589 frames),
``H2O_RPBE-D3_valid.xyz`` (65) and ``H2O_BEC.xyz`` (100 test frames with DFT
Born tensors, none of them in the training or validation data). Each frame is
64 H2O (192 atoms) in a 12.429 Å cube, RPBE-D3.

Writes ``benchmarks/phase_a/data/{train_589,valid_65,test_100}.xyz`` with
``REF_energy``/``REF_forces`` (and ``REF_stress`` where present) in place of
the ASE-calculator keys, keeps the ``BEC`` column, and ``MANIFEST.json`` with
md5 sums, counts, the per-pair distance floors of the training set (for the
compression scans) and the deepmd-lr commit. Energies keep their native
references: the test set's constant offset is removed at evaluation.

Checks (assertions): 192 atoms and the 12.429 Å cell in every frame, the
frame counts, every ``REF_*`` key present, and zero overlap between the three
sets by a hash of the rounded positions.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys

import ase.io
import numpy as np
from ase.geometry import get_distances

HERE = os.path.dirname(os.path.abspath(__file__))
DEEPMD_LR = os.environ.get("DEEPMD_LR", "/home/admin/storage/repo/deepmd-lr")
SOURCES = {
    "train_589": ("experiments/water/H2O_RPBE-D3_train.xyz", 589),
    "valid_65": ("experiments/water/H2O_RPBE-D3_valid.xyz", 65),
    "test_100": ("experiments/water/H2O_BEC.xyz", 100),
}
N_ATOMS = 192
CELL = 12.429
PAIRS = (("O", "H"), ("O", "O"), ("H", "H"))


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def position_hash(atoms) -> str:
    return hashlib.sha1(np.round(atoms.positions, 5).tobytes()).hexdigest()


def to_ref_keys(atoms) -> None:
    """``scripts/xyz_add_ref_keys.py`` logic, in place."""
    if atoms.calc is not None:
        results = atoms.calc.results
        if "energy" in results:
            atoms.info["REF_energy"] = float(results["energy"])
        if "forces" in results:
            atoms.arrays["REF_forces"] = np.asarray(results["forces"])
        if "stress" in results:
            atoms.info["REF_stress"] = np.asarray(results["stress"])
    for key in ("energy", "free_energy", "stress"):
        atoms.info.pop(key, None)
    atoms.arrays.pop("forces", None)
    atoms.calc = None


def check_frame(atoms, name: str, index: int) -> None:
    assert len(atoms) == N_ATOMS, (name, index, len(atoms))
    assert np.allclose(atoms.cell.lengths(), CELL, atol=1e-6), (name, index)
    assert np.allclose(atoms.cell.angles(), 90.0, atol=1e-6), (name, index)
    assert atoms.pbc.all(), (name, index)
    assert "REF_energy" in atoms.info and "REF_forces" in atoms.arrays, (name, index)
    assert np.isfinite(atoms.arrays["REF_forces"]).all(), (name, index)
    symbols = set(atoms.get_chemical_symbols())
    assert symbols == {"O", "H"}, (name, index, symbols)


def pair_floors(frames) -> dict:
    """Minimum-image distance floors per pair type: global minimum and the median of per-frame minima."""
    per_frame = {pair: [] for pair in PAIRS}
    for atoms in frames:
        sym = np.array(atoms.get_chemical_symbols())
        _, d = get_distances(atoms.positions, cell=atoms.cell, pbc=True)
        np.fill_diagonal(d, np.inf)
        for a, b in PAIRS:
            block = d[np.ix_(sym == a, sym == b)]
            per_frame[(a, b)].append(float(block.min()))
    return {
        f"{a}-{b}": {
            "min": min(per_frame[(a, b)]),
            "median_of_frame_minima": float(np.median(per_frame[(a, b)])),
        }
        for a, b in PAIRS
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--deepmd-lr", default=DEEPMD_LR)
    parser.add_argument("--out", default=os.path.join(HERE, "data"))
    args = parser.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    manifest = {
        "written": dt.date.today().isoformat(),
        "deepmd_lr": args.deepmd_lr,
        "deepmd_lr_commit": subprocess.run(
            ["git", "-C", args.deepmd_lr, "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip(),
        "n_atoms": N_ATOMS,
        "cell": CELL,
        "pbc": [True, True, True],
        "sets": {},
    }
    hashes: dict[str, set[str]] = {}
    train_frames = None
    for name, (rel, expected) in SOURCES.items():
        source = os.path.join(args.deepmd_lr, rel)
        frames = ase.io.read(source, index=":")
        assert len(frames) == expected, (name, len(frames), expected)
        keys = set()
        for i, atoms in enumerate(frames):
            to_ref_keys(atoms)
            check_frame(atoms, name, i)
            keys |= set(atoms.info) | set(atoms.arrays)
        hashes[name] = {position_hash(a) for a in frames}
        assert len(hashes[name]) == expected, f"{name}: duplicate frames"
        target = os.path.join(args.out, f"{name}.xyz")
        ase.io.write(target, frames, format="extxyz")
        energies = np.array([a.info["REF_energy"] for a in frames])
        manifest["sets"][name] = {
            "source": rel,
            "source_md5": md5(source),
            "file": os.path.relpath(target, HERE),
            "md5": md5(target),
            "frames": len(frames),
            "keys": sorted(keys - {"numbers", "positions"}),
            "energy_per_atom_mean_eV": float(energies.mean() / N_ATOMS),
            "energy_per_atom_std_meV": float(energies.std() / N_ATOMS * 1e3),
            "force_rms_eV_per_A": float(
                np.sqrt(
                    np.mean(
                        np.concatenate([a.arrays["REF_forces"] for a in frames]) ** 2
                    )
                )
            ),
        }
        if name == "train_589":
            train_frames = frames
        print(f"{name}: {len(frames)} frames -> {target}")

    names = list(SOURCES)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = hashes[a] & hashes[b]
            assert not overlap, f"{a} and {b} share {len(overlap)} frames"
    manifest["overlap"] = "none (sha1 of positions rounded to 1e-5 A)"
    manifest["train_pair_floors_A"] = pair_floors(train_frames)
    with open(os.path.join(args.out, "MANIFEST.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(json.dumps(manifest["train_pair_floors_A"], indent=2))
    print(f"manifest -> {os.path.join(args.out, 'MANIFEST.json')}")


if __name__ == "__main__":
    sys.exit(main())
