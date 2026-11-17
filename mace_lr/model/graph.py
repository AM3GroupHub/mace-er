"""The short-range half of (ScaleShift)MACE on an explicit edge list.

:func:`short_range_block` is the body of ``ScaleShiftMACE.forward`` (mace-torch
0.3.15, ``mace/modules/models.py``; MIT) from E0 to ``scale_shift``, taking
the edge vectors and lengths as arguments instead of building them from
positions and shifts. :class:`mace_lr.model.MACELR` uses it for training, so
the arithmetic is the same op for op (pinned bitwise), and the MD engine
(``mace_lr.nvalchemi``) uses it through :func:`forward_graph` with its own
GPU neighbour list.

Edge convention (MACE's): messages flow from ``edge_index[0]`` (sender) to
``edge_index[1]`` (receiver), and ``vectors = x[receiver] - x[sender] +
shift``. No edge may have zero length (Bessel, ZBL and the Agnesi transform
divide by r); an edge longer than ``r_max`` contributes exactly nothing to
value and gradient for the e3nn interaction blocks (polynomial cutoff, ZBL's
own covalent cutoff) and for :class:`~mace_lr.model.local_block.LocalResidualInteractionBlock`,
but not for ``RealAgnosticResidualNonLinearInteractionBlock`` built with
``apply_cutoff=True`` (see :func:`padding_is_inert`). Blocks that declare
``takes_envelope`` (the local block) receive ``envelope=u(r)``, the cutoff
envelope on the raw lengths, which stock ``ScaleShiftMACE.forward`` never
passes: such models run only through this module.
"""

from __future__ import annotations

import torch
from mace.tools.scatter import scatter_sum

from mace_lr.model.locality import block_flag


def short_range_block(
    model: torch.nn.Module,
    node_attrs: torch.Tensor,
    edge_index: torch.Tensor,
    vectors: torch.Tensor,
    lengths: torch.Tensor,
    node_heads: torch.Tensor,
    num_atoms_arange: torch.Tensor,
    batch: torch.Tensor | None = None,
    embedding_inputs: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor | list[torch.Tensor] | None]:
    """Per-node E0, short-range interaction energy (after ``scale_shift``) and features.

    Returns ``node_e0``, ``node_inter_es``, ``node_feats_list`` (one entry per
    interaction layer) and ``embedding_node_energy`` (None unless the model
    has a joint embedding with a readout, which needs ``batch`` and
    ``embedding_inputs``).
    """
    node_e0 = model.atomic_energies_fn(node_attrs)[num_atoms_arange, node_heads]

    node_feats = model.node_embedding(node_attrs)
    edge_attrs = model.spherical_harmonics(vectors)
    edge_feats, cutoff = model.radial_embedding(
        lengths, node_attrs, edge_index, model.atomic_numbers
    )

    if hasattr(model, "pair_repulsion"):
        pair_node_energy = model.pair_repulsion_fn(
            lengths, node_attrs, edge_index, model.atomic_numbers
        )
    else:
        pair_node_energy = torch.zeros_like(node_e0)

    embedding_node_energy = None
    if hasattr(model, "joint_embedding"):
        if batch is None or embedding_inputs is None:
            raise ValueError(
                "this model has a joint embedding (per-graph inputs such as the "
                "total charge or spin); it needs batch and embedding inputs, which "
                "the graph-level forward does not have"
            )
        node_feats += model.joint_embedding(batch, embedding_inputs)
        if hasattr(model, "embedding_readout"):
            embedding_node_energy = torch.atleast_1d(
                model.embedding_readout(node_feats, node_heads)[
                    num_atoms_arange, node_heads
                ].squeeze(-1)
            )

    node_es_list = [pair_node_energy]
    node_feats_list: list[torch.Tensor] = []
    envelope = None
    if any(block_flag(block, "takes_envelope") for block in model.interactions):
        # u(r_ij) on the raw lengths, [n_edges, 1]: the op radial_embedding
        # applies before the distance transform; with apply_cutoff=False it
        # is `cutoff` already.
        envelope = (
            cutoff if cutoff is not None else model.radial_embedding.cutoff_fn(lengths)
        )
    for i, (interaction, product) in enumerate(
        zip(model.interactions, model.products, strict=True)
    ):
        extra = (
            {"envelope": envelope} if block_flag(interaction, "takes_envelope") else {}
        )
        node_feats, sc = interaction(
            node_attrs=node_attrs,
            node_feats=node_feats,
            edge_attrs=edge_attrs,
            edge_feats=edge_feats,
            edge_index=edge_index,
            cutoff=cutoff,
            first_layer=(i == 0),
            lammps_class=None,
            lammps_natoms=(0, 0),
            **extra,
        )
        node_feats = run_product(
            product, node_feats, sc, node_attrs, getattr(model, "_product_chunk", None)
        )
        node_feats_list.append(node_feats)

    for i, readout in enumerate(model.readouts):
        feat_idx = -1 if len(model.readouts) == 1 else i
        node_es_list.append(
            readout(node_feats_list[feat_idx], node_heads)[num_atoms_arange, node_heads]
        )

    node_inter_es = torch.sum(torch.stack(node_es_list, dim=0), dim=0)
    node_inter_es = model.scale_shift(node_inter_es, node_heads)
    return {
        "node_e0": node_e0,
        "node_inter_es": node_inter_es,
        "node_feats_list": node_feats_list,
        "embedding_node_energy": embedding_node_energy,
    }


def run_product(
    product: torch.nn.Module,
    node_feats: torch.Tensor,
    sc: torch.Tensor | None,
    node_attrs: torch.Tensor,
    chunk: int | None,
) -> torch.Tensor:
    """The product block, over ``chunk`` atoms at a time when ``chunk`` is set.

    The block works atom by atom (symmetric contraction, linear, skip), so
    chunking changes no result beyond round-off. It bounds the temporaries of
    the contraction, forward and backward, by the chunk; what the backward
    pass keeps is the same. In a multipole model's last layer those
    temporaries set the peak memory (docs/multipoles.md).
    """
    n = node_feats.shape[0]
    if chunk is None or n <= chunk:
        return product(node_feats=node_feats, sc=sc, node_attrs=node_attrs)
    return torch.cat(
        [
            product(
                node_feats=node_feats[i : i + chunk],
                sc=None if sc is None else sc[i : i + chunk],
                node_attrs=node_attrs[i : i + chunk],
            )
            for i in range(0, n, chunk)
        ],
        dim=0,
    )


def set_product_chunk(model: torch.nn.Module, atoms: int | None) -> None:
    """Run ``model``'s product blocks over ``atoms`` atoms at a time (None: all).

    A runtime setting for MACELR and ScaleShiftMACE alike, read by
    :func:`short_range_block`: it lowers the peak memory of a large system at
    the same results (:func:`run_product`).
    """
    if atoms is not None:
        if isinstance(atoms, bool) or not isinstance(atoms, int) or atoms < 1:
            raise ValueError(
                f"product_chunk must be a positive int or None, got {atoms!r}"
            )
    model._product_chunk = atoms


def graph_e0(
    block: dict, batch: torch.Tensor, num_graphs: int, dtype: torch.dtype
) -> torch.Tensor:
    """Per-graph E0 as ``ScaleShiftMACE.forward`` sums it (embedding energy included)."""
    e0 = scatter_sum(src=block["node_e0"], index=batch, dim=0, dim_size=num_graphs).to(
        dtype
    )
    if block["embedding_node_energy"] is not None:
        e0 += scatter_sum(
            src=block["embedding_node_energy"], index=batch, dim=0, dim_size=num_graphs
        )
    return e0


def head_tensor(model: torch.nn.Module, head, n_nodes: int, device) -> torch.Tensor:
    """``node_heads`` for a graph-level call: a head name, index, or per-node tensor."""
    if torch.is_tensor(head):
        if head.ndim == 0:
            return head.to(device=device, dtype=torch.int64).expand(n_nodes)
        return head.to(device=device, dtype=torch.int64)
    if isinstance(head, str):
        heads = list(getattr(model, "heads", ["Default"]))
        if head not in heads:
            raise ValueError(f"head {head!r} not in this model's heads {heads}")
        head = heads.index(head)
    return torch.full((n_nodes,), int(head), dtype=torch.int64, device=device)


def forward_graph(
    model: torch.nn.Module,
    node_attrs: torch.Tensor,
    edge_index: torch.Tensor,
    vectors: torch.Tensor,
    head=0,
) -> dict[str, torch.Tensor]:
    """Per-node short-range energy (``E0 + scale_shift(...)``) on an explicit edge list.

    For a plain ``ScaleShiftMACE`` and, through :meth:`MACELR.forward_graph`
    (which adds the raw charges), for MACELR. ``vectors`` is the
    differentiation leaf the caller owns; nothing is batched, projected or
    reduced. Refuses models with a joint embedding.
    """
    if hasattr(model, "joint_embedding"):
        raise ValueError(
            "forward_graph does not support models with a joint embedding "
            "(per-graph inputs); use the batched forward"
        )
    n = node_attrs.shape[0]
    node_heads = head_tensor(model, head, n, node_attrs.device)
    lengths = torch.linalg.vector_norm(vectors, dim=1, keepdim=True)
    block = short_range_block(
        model,
        node_attrs,
        edge_index,
        vectors,
        lengths,
        node_heads,
        torch.arange(n, device=node_attrs.device),
    )
    return {
        "node_energy_sr": block["node_e0"].to(block["node_inter_es"].dtype)
        + block["node_inter_es"],
        "node_e0": block["node_e0"],
        "node_inter_es": block["node_inter_es"],
        "node_feats_list": block["node_feats_list"],
        "node_heads": node_heads,
        "edge_lengths": lengths,
    }


def padding_is_inert(model: torch.nn.Module) -> bool:
    """Whether an edge longer than ``r_max`` contributes exactly nothing.

    A block that declares ``padding_inert`` (see :mod:`mace_lr.model.locality`)
    is taken at its word. Otherwise: true for the e3nn interaction blocks
    (bias-free radial MLP times a cutoff that is exactly zero beyond
    ``r_max``); false for the non-linear residual block with
    ``apply_cutoff=True``, whose radial MLP has biases and whose edge density
    leaks.
    """
    for block in model.interactions:
        declared = block_flag(block, "padding_inert")
        if declared is not None:
            if not declared:
                return False
            continue
        if type(
            block
        ).__name__ == "RealAgnosticResidualNonLinearInteractionBlock" and bool(
            getattr(model, "apply_cutoff", True)
        ):
            return False
    return True
