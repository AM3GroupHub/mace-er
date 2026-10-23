# SPDX-License-Identifier: LGPL-3.0-or-later
"""A strictly local MACE interaction block for layers 2 and up.

MACE's receptive field grows by one ``r_max`` per layer in exactly one place:
the interaction block gathers the *sender's* features, ``node_feats[sender]``,
which from layer 2 on already contain the sender's own environment. Allegro
(Musaelian et al., Nat. Commun. 2023) and Vivace (SimPoly, arXiv:2510.13696)
keep the field at one cutoff by never letting a learned function of a
neighbour's environment travel along an edge: the neighbour contributes its
species and the edge geometry only, and depth comes from the *centre's* own
features re-entering its environment density.

This block is that idea in MACE's own vocabulary, for centre ``i =
edge_index[1]`` (receiver) and neighbour ``j = edge_index[0]``::

    s_ij  = [ sum_m h_i[c, l, m] Y_lm(r_ij) / sqrt(2l+1) ]_{c, l}   per edge, invariant
    R_ij  = MLP([ edge_feats_ij | u(r_ij) * s_ij ])                 per-edge TP weights
    m_ji  = conv_tp(species_embed(Z_j), Y_ij; R_ij)                 paths (0, l) -> l
    A_i   = linear(sum_{j -> i} m_ji) / avg_num_neighbors
    return reshape(A_i), skip_tp(h_i, Z_i)

``s_ij`` is Vivace's three-body "inner product" (the centre's equivariant
features projected onto the edge direction) and plays the part of Allegro's
scalar track: it makes the radial weights of the density depend on the
centre's many-body environment. The product basis, readouts and charge heads
that follow are MACE's, unchanged. The only sender-indexed tensor is the
species embedding, so an atom's output depends on its own edges alone, at
any depth: the halo, edge layout and one-VJP Born formula of the MD engine
apply as they do to a one-layer model.

``u(r)`` is MACE's polynomial cutoff on the raw length (``envelope``, passed
by :func:`mace_lr.model.graph.short_range_block`); with e3nn's bias-free
radial MLP it makes every weight exactly zero beyond ``r_max`` and smooth
across it, as in MACE's layer 1 (``padding_inert``). Constructed by MACE's
own ``MACE.__init__`` loop with no extra argument, so ``extract_config``,
``remove_pt_head`` and the cuEquivariance converters rebuild it unchanged.
Naming rule (``remove_pt_head`` slices keys by substring; the optimiser splits
decay by ``linear.weight``): exactly one submodule named ``linear``, and no
tensor name containing ``scale``, ``shift``, ``atomic_energies`` or
``readouts``.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from e3nn import nn, o3
from e3nn.util.jit import compile_mode
from mace.modules.blocks import InteractionBlock
from mace.modules.irreps_tools import reshape_irreps, tp_out_irreps_with_instructions
from mace.modules.wrapper_ops import FullyConnectedTensorProduct, Linear, TensorProduct
from mace.tools.scatter import scatter_sum

__all__ = ["LocalResidualInteractionBlock"]


@compile_mode("script")
class LocalResidualInteractionBlock(InteractionBlock):
    """Residual interaction block whose receptive field is one ``r_max`` (module docstring)."""

    # The locality protocol (mace_lr.model.locality).
    strictly_local: bool = True
    padding_inert: bool = True
    takes_envelope: bool = True

    def _setup(self) -> None:
        if not hasattr(self, "cueq_config"):
            self.cueq_config = None
        if not hasattr(self, "oeq_config"):
            self.oeq_config = None

        # The sender: a per-layer species embedding, scalars only (the same
        # tensor product MACE's first layer does, models.py ``edge_irreps_first``).
        n_sender = self.edge_irreps.count(o3.Irrep(0, 1))
        self.sender_irreps = o3.Irreps(f"{n_sender}x0e")
        self.species_embed = Linear(
            self.node_attrs_irreps,
            self.sender_irreps,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )
        irreps_mid, instructions = tp_out_irreps_with_instructions(
            self.sender_irreps, self.edge_attrs_irreps, self.target_irreps
        )
        self.conv_tp = TensorProduct(
            self.sender_irreps,
            self.edge_attrs_irreps,
            irreps_mid,
            instructions=instructions,
            shared_weights=False,
            internal_weights=False,
            cueq_config=self.cueq_config,
            oeq_config=self.oeq_config,
        )

        # The receiver's features: uniform multiplicity, l = 0..L_h contiguous,
        # natural parity (what MACE builds from --num_channels / --max_L), so
        # that <h_l, Y_l> is a true scalar and reshape_irreps applies.
        muls = [mul for mul, _ in self.node_feats_irreps]
        ls = [ir.l for _, ir in self.node_feats_irreps]
        so3 = all(ir.p == 1 for _, ir in self.edge_attrs_irreps)  # use_so3
        natural = so3 or all(ir.p == (-1) ** ir.l for _, ir in self.node_feats_irreps)
        if len(set(muls)) != 1 or ls != list(range(len(ls))) or not natural:
            raise ValueError(
                "LocalResidualInteractionBlock needs node features 'Cx0e+Cx1o+Cx2e+...' "
                f"(one multiplicity, l = 0..L, natural parity); got {self.node_feats_irreps}"
            )
        self.proj_channels = muls[0]
        self.proj_lmax = ls[-1]
        self.n_sh = (self.proj_lmax + 1) ** 2
        if self.edge_attrs_irreps.lmax < self.proj_lmax:
            raise ValueError(
                f"max_ell ({self.edge_attrs_irreps.lmax}) must be at least the l_max "
                f"of the hidden irreps ({self.proj_lmax}) for the angular projections"
            )
        # Sums each l block of (h * Y) and normalises it to unit variance:
        # component-normalised Y_l has |Y_l|^2 = 2l + 1.
        block = torch.zeros(self.n_sh, self.proj_lmax + 1)
        for ell in range(self.proj_lmax + 1):
            block[ell * ell : (ell + 1) * (ell + 1), ell] = 1.0 / math.sqrt(2 * ell + 1)
        self.register_buffer("ylm_block", block)
        self.reshape_in = reshape_irreps(
            self.node_feats_irreps, cueq_config=self.cueq_config
        )
        self.ir_mul = bool(
            self.cueq_config is not None
            and getattr(self.cueq_config, "layout_str", "mul_ir") == "ir_mul"
        )

        # Radial MLP: Bessel basis and the envelope-weighted projections in,
        # per-edge tensor-product weights out. Built after conv_tp: the fused
        # cuEquivariance wrapper rewrites weight_numel.
        input_dim = self.edge_feats_irreps.num_irreps + self.proj_channels * (
            self.proj_lmax + 1
        )
        self.conv_tp_weights = nn.FullyConnectedNet(
            [input_dim] + self.radial_MLP + [self.conv_tp.weight_numel],
            torch.nn.functional.silu,
        )
        self.irreps_out = self.target_irreps
        self.linear = Linear(
            irreps_mid,
            self.irreps_out,
            internal_weights=True,
            shared_weights=True,
            cueq_config=self.cueq_config,
        )
        self.skip_tp = FullyConnectedTensorProduct(
            self.node_feats_irreps,
            self.node_attrs_irreps,
            self.hidden_irreps,
            cueq_config=self.cueq_config,
        )
        self.reshape = reshape_irreps(self.irreps_out, cueq_config=self.cueq_config)

    def angular_projection(
        self, node_feats: torch.Tensor, edge_attrs: torch.Tensor, receiver: torch.Tensor
    ) -> torch.Tensor:
        """``[n_edges, C (L+1)]``: the receiver's features projected onto each edge direction."""
        h = self.reshape_in(node_feats)[receiver]  # mul_ir [e, C, d]; ir_mul [e, d, C]
        y = edge_attrs[:, : self.n_sh]  # Y_00 .. Y_{L m}: contiguous l blocks
        if self.ir_mul:
            proj = torch.einsum("ekc,ek,kl->ecl", h, y, self.ylm_block)
        else:
            proj = torch.einsum("eck,ek,kl->ecl", h, y, self.ylm_block)
        return proj.reshape(proj.shape[0], -1)  # the same (c, l) order in both layouts

    def forward(
        self,
        node_attrs: torch.Tensor,
        node_feats: torch.Tensor,
        edge_attrs: torch.Tensor,
        edge_feats: torch.Tensor,
        edge_index: torch.Tensor,
        cutoff: torch.Tensor | None = None,
        lammps_class: Any | None = None,
        lammps_natoms: tuple[int, int] = (0, 0),
        first_layer: bool = False,
        envelope: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u = envelope if envelope is not None else cutoff
        if u is None:
            raise ValueError(
                "LocalResidualInteractionBlock needs envelope=u(r_ij) [n_edges, 1], which "
                "mace_lr.model.graph.short_range_block passes (MACELR.forward, "
                "forward_graph, the MD engine); ScaleShiftMACE.forward does not. Without "
                "it the block would be neither local nor smooth at r_max."
            )
        n_real = lammps_natoms[0] if lammps_class is not None else None
        sc = self.skip_tp(node_feats, node_attrs)
        sender = self.species_embed(node_attrs)  # [n_nodes, C]: species only
        sender = self.handle_lammps(
            sender,
            lammps_class=lammps_class,
            lammps_natoms=lammps_natoms,
            first_layer=first_layer,
        )
        proj = self.angular_projection(node_feats, edge_attrs, edge_index[1])
        tp_weights = self.conv_tp_weights(torch.cat([edge_feats, u * proj], dim=-1))
        if cutoff is not None:
            tp_weights = tp_weights * cutoff  # apply_cutoff=False, as MACE does
        if hasattr(self, "conv_fusion"):
            message = self.conv_tp(sender, edge_attrs, tp_weights, edge_index)
        else:
            mji = self.conv_tp(sender[edge_index[0]], edge_attrs, tp_weights)
            message = scatter_sum(
                src=mji, index=edge_index[1], dim=0, dim_size=sender.shape[0]
            )
        message = self.truncate_ghosts(message, n_real)
        sc = self.truncate_ghosts(sc, n_real)
        message = self.linear(message) / self.avg_num_neighbors
        return self.reshape(message), sc  # [n_nodes, channels, (lmax + 1)**2]
