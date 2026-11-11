# SPDX-License-Identifier: LGPL-3.0-or-later
# Ported from deepmd-lr (dev-md @ 3967793), deepmd_lr/nvalchemi/setup.py.
"""Getting from a structure file and a checkpoint to something runnable."""

from __future__ import annotations

from typing import Any

import ase.io
import numpy as np

from mace_lr.io import resolve_total_charge_key
from mace_lr.nvalchemi.evaluator import DistributedEvaluator
from mace_lr.nvalchemi.model_api import as_engine_model, load_model
from mace_lr.nvalchemi.partition import _pbc_flags

__all__ = ["DEFAULT_VACUUM", "build_evaluator", "read_structure"]


#: The gap, in angstrom, a slab's open axis gets when its file leaves less.
DEFAULT_VACUUM = 20.0


def read_structure(path: Any, index: int = -1, vacuum: float = DEFAULT_VACUUM) -> Any:
    """Read a starting structure with ASE.

    Anything ``ase.io.read`` understands -- extxyz, POSCAR, CIF, an ASE
    trajectory. ``index`` picks the frame from a multi-frame file and defaults
    to the last, usually the most equilibrated.

    The file's ``pbc`` is kept, and it decides the boundary. All three axes
    periodic is a bulk cell, which the file must carry. One open axis is a
    slab: the evaluator makes no images along it and adds the Yeh-Berkowitz
    correction to the long-range sum. That sum is still taken over the whole
    cell, so the open axis needs vacuum. If the file leaves less than
    ``vacuum`` angstrom of gap, or no cell vector along it at all, the axis is
    rebuilt perpendicular to the slab, as long as the slab plus ``vacuum``.
    Either way the slab is centred, moved as a whole along its normal, and a
    slab the file wrapped across the cell face is first made whole again by
    lattice vectors, so no atom starts near a face.

    No periodic axis is a molecule or a cluster: it comes back as read. The
    long-range sum is then the direct one over every pair, and the neighbour
    list searches its own bounding box of the atoms, so the file's cell, if
    any, is never read (none is fine). One periodic axis among two open ones
    -- a wire -- is refused.

    Atoms the file holds fixed (POSCAR's selective dynamics ``F F F``,
    extxyz's ``move_mask``) come back as ASE's ``FixAtoms``, which the MD
    classes honour. Centring moves them with the slab.
    """
    atoms = ase.io.read(str(path), index=index)
    if isinstance(atoms, list):
        atoms = atoms[-1]
    pbc = list(_pbc_flags(atoms.pbc))
    if sum(pbc) == 1:
        raise ValueError(
            f"{path} has pbc={pbc}: one periodic axis (a wire) is not supported; "
            "the engine runs a bulk cell, a slab (one open axis) or a cluster "
            "(no periodic axis)."
        )
    if not any(pbc):
        return atoms
    if all(pbc):
        volume = abs(float(np.linalg.det(np.asarray(atoms.get_cell()))))
        if volume < 1e-8:
            raise ValueError(
                f"{path} has no cell (volume {volume:.2e} A^3). Periodic MD "
                "needs one; set it in the file."
            )
        return atoms
    if not vacuum > 0:
        raise ValueError(f"vacuum must be positive, got {vacuum}")
    _pad_slab(atoms, pbc.index(False), float(vacuum), path)
    return atoms


def _pad_slab(atoms: Any, axis: int, vacuum: float, path: Any) -> None:
    """Give a slab's open ``axis`` at least ``vacuum`` of gap, in place."""
    cell = np.asarray(atoms.get_cell(), dtype=np.float64)
    a, b = (cell[j] for j in range(3) if j != axis)
    normal = np.cross(a, b)
    area = float(np.linalg.norm(normal))
    if area < 1e-8:
        raise ValueError(
            f"{path}: the two periodic cell vectors do not span a plane; a slab "
            "needs its in-plane cell in the file."
        )
    normal /= area
    if axis == 1:  # keep the cell right-handed, whichever axis is open
        normal = -normal
    pos = atoms.get_positions()
    depth = float(cell[axis] @ normal)
    height = pos @ normal
    if depth > 1e-8 and np.ptp(height) < depth:
        # The atoms fit in one cell length, so the file may have wrapped the
        # slab across a face. Cut the cell at its widest empty band instead:
        # each atom moves by a lattice vector, which changes nothing periodic.
        frac = pos @ np.linalg.inv(cell)
        f = np.sort(np.mod(frac[:, axis], 1.0))
        gaps = np.diff(np.append(f, f[0] + 1.0))
        start = f[(int(np.argmax(gaps)) + 1) % len(f)]
        shift = np.floor(frac[:, axis] - start)
        pos = pos - shift[:, None] * cell[axis]
        height = pos @ normal
    span = float(np.ptp(height))
    gap = depth - span
    length = depth if depth > 1e-8 and gap >= vacuum else span + vacuum
    cell[axis] = normal * length
    target = (length - span) / 2.0 - height.min()
    atoms.set_cell(cell, scale_atoms=False)
    # Past the constraints: FixAtoms would otherwise leave the fixed atoms
    # behind while the rest of the slab moves.
    atoms.set_positions(pos + target * normal[None, :], apply_constraint=False)


def build_evaluator(
    model: Any,
    atoms: Any,
    devices: Any = None,
    head: str | None = None,
    long_range: dict | None = None,
    device: str = "cuda",
    default_dtype: str | None = None,
    enable_cueq: bool | None = None,
    **kwargs: Any,
) -> DistributedEvaluator:
    """Load a MACE / MACELR ``.model`` (or take a model) and wrap it for ``atoms``.

    One device is the normal case; several partition across GPUs (models
    with a receptive field of one ``r_max`` only: one layer, or local blocks
    for layers 2+). ``kwargs`` forwards to :class:`DistributedEvaluator` --
    ``compute_virial`` for NPT, ``efield`` for a field run, ``total_charge``,
    ``charge_filter`` and so on; the total charge defaults to
    ``atoms.info["charge"]`` or ``["total_charge"]`` when present (both must
    agree unless ``total_charge=`` is passed explicitly).
    ``long_range`` replaces the reciprocal-space settings for this evaluator
    only. ``enable_cueq`` runs the model with cuEquivariance kernels (exact
    to round-off; 1.2-5.6x faster on a GB10), by default on a CUDA device
    when they are installed (:func:`mace_lr.cueq.wanted`). Types follow the model's
    ``atomic_numbers``; masses come from the evaluator, not from the file.
    ``atoms`` with no periodic axis (a cluster) need no cell: the neighbour
    list searches its own bounding box and the long-range sum runs over every
    pair, so whatever ``atoms.cell`` holds (all zero included) is carried
    along unread.
    """
    if isinstance(model, str | bytes) or hasattr(model, "__fspath__"):
        loaded = load_model(
            str(model), device=device, dtype=default_dtype, enable_cueq=enable_cueq
        )
    else:
        from mace_lr.cueq import as_requested

        loaded = as_requested(model, enable_cueq)
    engine = as_engine_model(loaded, head)
    type_map = list(engine.get_type_map())
    symbols = atoms.get_chemical_symbols()
    missing = sorted(set(symbols) - set(type_map))
    if missing:
        raise ValueError(
            f"elements {missing} are not in the model's type map {type_map}"
        )
    atype = np.array([type_map.index(s) for s in symbols], dtype=np.int64)
    if devices is None:
        devices = [str(next(engine.parameters()).device)]
    kwargs.setdefault("pbc", tuple(bool(p) for p in atoms.pbc))
    if "total_charge" not in kwargs:
        key = resolve_total_charge_key(atoms.info)
        kwargs["total_charge"] = float(atoms.info.get(key, 0.0))
    return DistributedEvaluator(
        engine,
        atype,
        np.asarray(atoms.get_cell()),
        devices=devices,
        long_range=long_range,
        **kwargs,
    )
