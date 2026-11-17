"""MACE batches built on the GPU, for the ASE calculator.

MACE's calculator builds every call's graph on the host: ``config_from_atoms``,
matscipy's neighbour list (``get_neighborhood``), ``AtomicData.from_config``,
the collate and ``.to(device)``. At 41,472 water atoms on an H200 that took
about 0.50 s per call (docs/evaluation.md).
:class:`GpuGraph` builds the same batch on the device:

* the edges come from the MD engine's
  :class:`~mace_lr.nvalchemi.nlist.GpuNeighborList`, kept between calls (its
  buffers are sized once and grown on overflow);
* the batch is MACE's own container (``AtomicData``, collated by
  ``Batch.from_data_list``), filled from device tensors.

What is MACE's, exactly (mace-torch 0.3.15, ``mace/data/neighborhood.py`` and
``mace/data/atomic_data.py``):

* the edges: every ``(i, j, S)`` with ``|x_j - x_i + S H| < r_max``, except
  ``i == j`` with ``S = 0``. ``edge_index = [i, j]`` (sender ``i``, receiver
  ``j``: MACE's ``vectors = x[receiver] - x[sender] + shifts``),
  ``unit_shifts = S`` and ``shifts = S H``, computed in float64 and cast;
* the cell: an all-zero cell becomes the identity, and the row of each open
  axis becomes ``(max|x| + 1) * 5 r_max`` along that axis. A slab's long-range
  term reads that row when ``slab_open_axis_length`` is unset, so it is kept to
  the bit (:func:`mace_cell`);
* the positions, the one-hot ``node_attrs``, ``head``, ``pbc``, and the
  per-graph ``total_charge`` (default 0), ``total_spin`` (1) and
  ``elec_temp`` (0), in torch's default dtype; other ``info_keys`` and
  ``arrays_keys`` properties as ``from_config`` adds them.

What differs: the order of the edges within each sender, which moves sums by
round-off only; and the label placeholders ``from_config`` fills with zeros
(energy, forces, stress, weights ...) are left out, since no model reads them.

The search box (:func:`search_box`). Periodic rows are the cell's. An open
axis gets a row along that axis, MACE's direction, just long enough for the
atoms plus a margin, and the atoms are translated along it to sit inside. A
uniform translation leaves every edge and shift as they are, and the cell list
then bins only where the atoms are (MACE's padded row is hundreds of Å).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from mace.data import AtomicData
from mace.tools import torch_geometric

__all__ = [
    "NEIGHBOR_LISTS",
    "GpuGraph",
    "mace_cell",
    "properties_of",
    "resolve_neighbor_list",
    "search_box",
]

#: Where a graph is built: "auto" is "gpu" on a CUDA device, "cpu" otherwise.
NEIGHBOR_LISTS = ("auto", "gpu", "cpu")

#: What ``AtomicData.from_config`` stores when ``atoms.info`` lacks the key.
GRAPH_DEFAULTS = {"total_charge": 0.0, "total_spin": 1.0, "elec_temp": 0.0}

#: ``AtomicData`` arguments ``from_config`` fills itself; any other property
#: is passed on as an extra field (1-D as a column, 2-D as it is).
_FIXED_FIELDS = frozenset(
    (
        "edge_index node_attrs positions shifts unit_shifts cell weight head "
        "energy_weight forces_weight stress_weight virials_weight dipole_weight "
        "charges_weight polarizability_weight forces energy stress virials dipole "
        "charges polarizability elec_temp total_charge total_spin pbc"
    ).split()
)

#: Margin around the atoms on an open axis of the search box, in units of r_max.
_OPEN_MARGIN = 0.5

#: Rebuild the list when the search box grows past this multiple of the volume
#: it was sized for: the cell list's bins stay within that first allocation and
#: would otherwise coarsen (still correct, only slower).
_REGROW = 2.0


def resolve_neighbor_list(neighbor_list: str, device: Any) -> str:
    """``"gpu"`` or ``"cpu"`` for ``neighbor_list`` (:data:`NEIGHBOR_LISTS`) on ``device``."""
    if neighbor_list not in NEIGHBOR_LISTS:
        raise ValueError(
            f"neighbor_list must be one of {NEIGHBOR_LISTS}, got {neighbor_list!r}"
        )
    on_cuda = device is not None and torch.device(device).type == "cuda"
    if neighbor_list == "gpu" and not on_cuda:
        raise ValueError(
            f"neighbor_list='gpu' needs a CUDA device, got device={device!r}"
        )
    if neighbor_list == "auto":
        return "gpu" if on_cuda else "cpu"
    return neighbor_list


def properties_of(
    atoms: Any, info_keys: Mapping[str, str], arrays_keys: Mapping[str, str]
) -> dict[str, Any]:
    """The properties ``config_from_atoms`` reads: ``info_keys``, then ``arrays_keys``."""
    properties = {name: atoms.info.get(key) for name, key in info_keys.items()}
    properties.update(
        {name: atoms.arrays.get(key) for name, key in arrays_keys.items()}
    )
    return properties


def mace_cell(cell: Any, pbc: Sequence[bool], positions: np.ndarray, r_max: float):
    """The cell ``AtomicData.from_config`` stores, float64 ``(3, 3)``.

    ``get_neighborhood`` (mace-torch 0.3.15), op for op: an all-zero cell
    becomes the identity, and every open axis's row ``(max|x| + 1) * 5 r_max``
    along that axis.
    """
    cell = np.array(cell, dtype=np.float64)
    if not cell.any():
        cell = np.identity(3, dtype=float)
    identity = np.identity(3, dtype=float)
    max_positions = np.max(np.absolute(positions)) + 1
    for axis in range(3):
        if not pbc[axis]:
            cell[axis, :] = max_positions * 5 * r_max * identity[axis, :]
    return cell


def search_box(
    cell: np.ndarray, pbc: Sequence[bool], positions: np.ndarray, margin: float
) -> tuple[np.ndarray, np.ndarray | None]:
    """The box the neighbour list searches, and the translation into it.

    ``cell``'s periodic rows are kept. Every open axis gets a row along that
    axis, as long as the atoms' extent in that direction plus ``2 margin``,
    and the translation (``None`` when every axis is periodic) moves the
    atoms along it to start ``margin`` inside. The extent is measured in the
    frame of the box's rows, so a periodic row with a component along the
    open axis is allowed for.
    """
    open_axes = ~np.asarray(pbc, dtype=bool)
    if not open_axes.any():
        return cell, None
    unit = np.identity(3)[open_axes]
    box = np.array(cell, dtype=np.float64)
    box[open_axes] = unit
    frame = (positions @ np.linalg.inv(box))[:, open_axes]
    lo = frame.min(axis=0) - margin
    hi = frame.max(axis=0) + margin
    box[open_axes] = unit * (hi - lo)[:, None]
    return box, -(lo @ unit)


def _image_shifts(unit_shifts: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
    """``S H`` per edge in float64, MACE's ``np.dot(unit_shifts, cell)``.

    Written as three row products: a float64 GEMM with K = 3 lands on a slow
    kernel at millions of rows (see ``mace_lr.nvalchemi.nlist._times_3x3``).
    """
    s = unit_shifts.to(torch.float64)
    return s[:, 0:1] * cell[0] + s[:, 1:2] * cell[1] + s[:, 2:3] * cell[2]


def _extra_field(value: Any, dtype: torch.dtype, device) -> torch.Tensor | None:
    """A property ``from_config`` passes on: 1-D as a column, 2-D as it is."""
    array = np.asarray(value)
    if array.ndim not in (1, 2):
        return None
    tensor = torch.as_tensor(array, dtype=dtype, device=device)
    return tensor.unsqueeze(-1) if array.ndim == 1 else tensor


class GpuGraph:
    """The calculator's MACE batch, built on a CUDA device (module docstring).

    One per calculator. The neighbour list is kept while the number of atoms
    and the periodic axes stay the same, and rebuilt when they change or when
    the search box outgrows the one it was sized for (``_REGROW``).
    """

    def __init__(
        self, zs: Sequence[int], r_max: float, heads: Sequence[str], device: Any
    ) -> None:
        # Warp and nvalchemiops come with the engine; import them only here.
        from mace_lr.nvalchemi.nlist import (
            STATUS_EDGE_OVERFLOW,
            STATUS_MATRIX_OVERFLOW,
            GpuNeighborList,
        )

        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError(
                f"the GPU neighbour list needs a CUDA device, got {device}"
            )
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        self.r_max = float(r_max)
        self.heads = list(heads)
        self.zs = [int(z) for z in zs]
        self._z_index = np.full(max(self.zs) + 1, -1, dtype=np.int64)
        self._z_index[self.zs] = np.arange(len(self.zs))
        self._list_class = GpuNeighborList
        self._overflow = (STATUS_MATRIX_OVERFLOW, STATUS_EDGE_OVERFLOW)
        self.nlist = None
        self._key: tuple | None = None
        self._box: torch.Tensor | None = None
        self._box_host: np.ndarray | None = None
        self._sized_volume = 0.0
        self._numbers: np.ndarray | None = None
        self._node_attrs: torch.Tensor | None = None

    # ------------------------------------------------------------------ edges
    def _list_for(self, n: int, pbc: tuple[bool, ...], box: np.ndarray):
        volume = abs(float(np.linalg.det(box)))
        if (
            self.nlist is None
            or (n, pbc) != self._key
            or volume > _REGROW * self._sized_volume
        ):
            # The list keeps a reference to this (1, 3, 3) tensor and reads it
            # at every search; it is updated in place below.
            self._box = torch.tensor(box, dtype=torch.float64, device=self.device)[None]
            self.nlist = self._list_class(
                n, self.r_max, self.device, cell=self._box, pbc=pbc
            )
            self._key, self._sized_volume = (n, pbc), volume
            self._box_host = box.copy()
        elif not np.array_equal(box, self._box_host):
            self._box.copy_(torch.from_numpy(box)[None])
            self.nlist.cell_changed_device()
            self._box_host = box.copy()
        return self.nlist

    def edges(
        self,
        x: torch.Tensor,
        positions: np.ndarray,
        cell: np.ndarray,
        pbc: tuple[bool, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``edge_index = [i, j]`` (int64) and the image shifts ``S`` (int32).

        ``x`` is ``positions`` on the device in float64, ``cell`` MACE's
        (:func:`mace_cell`). One host read, two after an overflow.
        """
        box, shift = search_box(cell, pbc, positions, _OPEN_MARGIN * self.r_max)
        nlist = self._list_for(len(positions), pbc, box)
        target = x if shift is None else x + torch.from_numpy(shift).to(x)
        while True:
            nlist.search(target)
            flags = torch.cat((nlist.status, nlist.n_real.reshape(1))).tolist()
            if not any(flags[k] for k in self._overflow):
                break
            nlist.grow()
        n = int(flags[-1])
        # The list's rows are the centres i: its edge_index is DeePMD-kit's
        # [src = j, dst = i], with x_j - x_i + S H. MACE's sender is i.
        edge_index = torch.stack((nlist.edge_index[1, :n], nlist.edge_index[0, :n]))
        return edge_index, nlist.edge_shift[:n].clone()

    # ------------------------------------------------------------------ batch
    def _one_hot(self, numbers: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        if (
            self._node_attrs is None
            or self._node_attrs.dtype != dtype
            or not np.array_equal(numbers, self._numbers)
        ):
            index = self._z_index[np.clip(numbers, 0, len(self._z_index) - 1)]
            missing = (numbers >= len(self._z_index)) | (index < 0)
            if missing.any():
                raise ValueError(
                    f"atomic numbers {sorted(set(numbers[missing].tolist()))} are not "
                    f"in the model's table {self.zs}"
                )
            index = torch.from_numpy(index).to(self.device)
            self._node_attrs = torch.nn.functional.one_hot(
                index, num_classes=len(self.zs)
            ).to(dtype)
            self._numbers = numbers.copy()
        return self._node_attrs

    def data(self, atoms: Any, head: str, properties: Mapping[str, Any]) -> AtomicData:
        """MACE's ``AtomicData`` for ``atoms``, on the device.

        ``head`` is the head name (an unknown name takes the last head, as
        ``from_config`` does); ``properties`` maps MACE's property names to
        the values ``config_from_atoms`` would read (:func:`properties_of`).
        """
        dtype = torch.get_default_dtype()
        dev = self.device
        positions = np.ascontiguousarray(atoms.positions, dtype=np.float64)
        pbc = tuple(bool(p) for p in atoms.pbc)
        cell = mace_cell(atoms.cell.array, pbc, positions, self.r_max)
        x = torch.from_numpy(positions).to(dev)
        edge_index, unit_shifts = self.edges(x, positions, cell, pbc)
        cell64 = torch.from_numpy(cell).to(dev)
        head_index = (
            self.heads.index(head) if head in self.heads else len(self.heads) - 1
        )

        def scalar(name: str) -> torch.Tensor:
            value = properties.get(name)
            value = GRAPH_DEFAULTS[name] if value is None else value
            return torch.tensor(value, dtype=dtype, device=dev)

        extras = {}
        for name, value in properties.items():
            if name not in _FIXED_FIELDS and value is not None:
                field = _extra_field(value, dtype, dev)
                if field is not None:
                    extras[name] = field
        return AtomicData(
            edge_index=edge_index,
            node_attrs=self._one_hot(np.asarray(atoms.numbers), dtype),
            positions=x.to(dtype),
            shifts=_image_shifts(unit_shifts, cell64).to(dtype),
            unit_shifts=unit_shifts.to(dtype),
            cell=cell64.to(dtype),
            weight=None,
            head=torch.tensor(head_index, dtype=torch.long, device=dev),
            energy_weight=None,
            forces_weight=None,
            stress_weight=None,
            virials_weight=None,
            dipole_weight=None,
            charges_weight=None,
            polarizability_weight=None,
            forces=None,
            energy=None,
            stress=None,
            virials=None,
            dipole=None,
            charges=None,
            polarizability=None,
            elec_temp=scalar("elec_temp"),
            total_charge=scalar("total_charge"),
            total_spin=scalar("total_spin"),
            pbc=torch.tensor([pbc], dtype=torch.bool, device=dev),
            **extras,
        )

    def batch(self, atoms_list: Sequence[Any], head: str, properties: Sequence):
        """MACE's ``Batch`` of ``atoms_list`` on the device (``properties``: one
        mapping per structure, as for :meth:`data`)."""
        return torch_geometric.batch.Batch.from_data_list(
            [
                self.data(atoms, head, props)
                for atoms, props in zip(atoms_list, properties, strict=True)
            ]
        ).to(self.device)
