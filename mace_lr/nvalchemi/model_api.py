# SPDX-License-Identifier: LGPL-3.0-or-later
"""What the MD engine needs from a model, for MACE and MACELR.

deepmd-lr's engine (``dev-md`` @ ``3967793``) talks to a DeePMD model through
``get_rcut``, ``get_type_map``, ``has_long_range``, ``long_range_energy_for``,
``trained_charge_filter`` and a graph-level forward. :class:`EngineModel`
gives a MACE ``ScaleShiftMACE`` or a :class:`~mace_lr.model.MACELR` exactly
that surface, so the evaluator, the integrators and ``Thermo`` move over
nearly unchanged, and the graph forward in the engine's own edge convention:

* the engine's ``edge_index = [src, dst]`` is MACE's ``[sender, receiver]``;
* the engine's ``edge_vec = x_src - x_dst + shift`` is minus MACE's
  ``vectors = x[receiver] - x[sender] + shift`` -- negated here, once;
* types are indices into the model's ``atomic_numbers`` (sorted), so
  ``get_type_map()`` lists the element symbols in that order.

**Depth.** The engine's partitioning is one-hop: a halo of ``r_max`` plus a
skin, edges searched only into owned atoms, and the Born one-VJP formula all
assume that an atom's energy and charge depend only on its own edges, which
holds for exactly one interaction layer. :meth:`EngineModel.check_supported`
therefore refuses two or more partitions, and Born charges or a field, for
``num_interactions > 1``. One partition (the whole periodic system on one
device) takes any depth.
"""

from __future__ import annotations

from typing import Any

import ase.data
import torch

from mace_lr.model.graph import forward_graph, padding_is_inert

__all__ = ["EngineModel", "as_engine_model", "load_model"]


class EngineModel(torch.nn.Module):
    """A MACE / MACELR model as the engine sees it (see the module docstring).

    Parameters
    ----------
    model
        A ``ScaleShiftMACE`` (short range only) or a ``MACELR``.
    head
        Head name or index; ``None`` picks the only head, or ``"Default"``.
    """

    def __init__(self, model: torch.nn.Module, head: Any = None) -> None:
        super().__init__()
        if hasattr(model, "joint_embedding"):
            raise ValueError(
                "models with a joint embedding (per-graph inputs such as a total-"
                "charge embedding) are not supported by the MD engine"
            )
        self.model = model
        heads = list(getattr(model, "heads", ["Default"]))
        if head is None:
            if len(heads) == 1:
                head = heads[0]
            elif "Default" in heads:
                head = "Default"
            else:
                raise ValueError(f"this model has heads {heads}; pass head=")
        if isinstance(head, str):
            if head not in heads:
                raise ValueError(f"head {head!r} not in this model's heads {heads}")
            head = heads.index(head)
        self.head_index = int(head)
        # Fixed for the model's life; cached because both are device buffers,
        # and reading one is a host synchronisation the engine's step must not pay.
        self._rcut = float(model.r_max)
        self._num_interactions = int(model.num_interactions.item())
        self.head_name = heads[self.head_index]
        n_elements = len(model.atomic_numbers)
        dtype = next(model.parameters()).dtype
        device = next(model.parameters()).device
        self.register_buffer(
            "_one_hot",
            torch.eye(n_elements, dtype=dtype, device=device),
            persistent=False,
        )
        self.register_buffer(
            "_head_t",
            torch.tensor(self.head_index, dtype=torch.int64, device=device),
            persistent=False,
        )

    # ---------------------------------------------------------- the surface
    @property
    def dtype(self) -> torch.dtype:
        return self._one_hot.dtype

    @property
    def num_interactions(self) -> int:
        return self._num_interactions

    def get_rcut(self) -> float:
        return self._rcut

    def get_type_map(self) -> list[str]:
        return [ase.data.chemical_symbols[int(z)] for z in self.model.atomic_numbers]

    @property
    def has_long_range(self) -> bool:
        return hasattr(self.model, "charge_readouts") and hasattr(
            self.model, "long_range_energy_for"
        )

    def long_range_energy_for(self, cell, pbc, settings=None):
        return self.model.long_range_energy_for(cell, pbc, settings)

    @property
    def trained_charge_filter(self):
        if not self.has_long_range:
            return None
        return self.model.effective_charge_filter

    @property
    def padding_is_inert(self) -> bool:
        return padding_is_inert(self.model)

    def check_supported(self, n_partitions: int, born: bool = False) -> None:
        """Refuse what a one-hop engine cannot do for a deeper model."""
        layers = self.num_interactions
        if layers > 1 and n_partitions > 1:
            raise ValueError(
                f"this model has {layers} interaction layers: its receptive field is "
                f"{layers} x r_max, but the partitioned engine builds a halo of one "
                "r_max (it is one-hop, like deepmd-lr's). Run it on one device "
                "(devices=['cuda']), or train a one-layer model (num_interactions=1)."
            )
        if layers > 1 and born:
            raise ValueError(
                f"Born charges and an external field need a one-layer model (this one "
                f"has {layers}): the engine's Born tensor takes one VJP of the raw "
                "charges per edge, which is exact only when an atom's charge depends "
                "on its own edges alone."
            )

    # ------------------------------------------------------------ the forward
    def node_attrs(self, node_type: torch.Tensor) -> torch.Tensor:
        return self._one_hot.index_select(0, node_type.reshape(-1).to(torch.int64))

    def forward_graph(
        self, node_type: torch.Tensor, edge_index: torch.Tensor, edge_vec: torch.Tensor
    ) -> dict[str, torch.Tensor | None]:
        """Per-node energy and raw charge on the engine's graph.

        ``edge_vec`` is the engine's (``x_src - x_dst + shift``), in any float
        dtype; it is cast to the model's and negated into MACE's convention.
        Returns ``energy`` ``(n_node,)`` (E0 + scaled short-range energy, in
        the model's dtype) and ``charge_raw`` ``(n_node,)`` or ``None``.
        """
        vectors = -edge_vec.to(self.dtype)
        attrs = self.node_attrs(node_type)
        if self.has_long_range:
            out = self.model.forward_graph(attrs, edge_index, vectors, self._head_t)
            return {"energy": out["node_energy_sr"], "charge_raw": out["charges_raw"]}
        out = forward_graph(self.model, attrs, edge_index, vectors, self._head_t)
        return {"energy": out["node_energy_sr"], "charge_raw": None}


def as_engine_model(model: Any, head: Any = None) -> EngineModel:
    """``model`` wrapped for the engine (an :class:`EngineModel` passes through)."""
    if isinstance(model, EngineModel):
        if head is not None and head not in (model.head_name, model.head_index):
            raise ValueError(
                f"the model is already wrapped for head {model.head_name!r}; got {head!r}"
            )
        return model
    return EngineModel(model, head=head)


def load_model(
    path: str, device: Any = "cuda", dtype: str | None = None, enable_cueq: bool = False
):
    """A ``.model`` file on ``device`` (e3nn's constants moved too), in eval mode.

    ``enable_cueq`` converts it to cuEquivariance; a file that holds a pickled
    cuEquivariance model is rebuilt from its weights either way.
    """
    import mace_lr  # noqa: F401, PLC0415  (registers MACELR for unpickling)
    from mace_lr.cueq import is_cueq, rebuild, to_cueq  # noqa: PLC0415

    model = torch.load(path, map_location=device, weights_only=False)
    model = model.to(device)  # torch.load(map_location) leaves e3nn's constants behind
    if dtype is not None:
        model = model.to(getattr(torch, dtype))
    if enable_cueq:
        model = to_cueq(model, device=device)
    elif is_cueq(model):
        model = rebuild(model, device=device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval()
