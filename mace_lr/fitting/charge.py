"""The charge head: per-atom latent charges from the shared MACE node features.

Two flavours (``charge_net.type``):

* ``copy_readouts`` (default) -- one copy of every MACE energy readout, built
  exactly as upstream ``MACELES`` builds its ``les_readouts``: a
  ``LinearReadoutBlock`` for each intermediate layer, a ``NonLinearReadoutBlock``
  (hidden ``len(heads) x MLP_irreps``, per-head masked) for the last, summed
  over layers with MACE's own feature-index rule. One latent charge per atom
  *per head*; the physics kernel and ``alpha`` are shared.
* ``mlp`` -- deepmd-lr's shape: a single non-linear readout on the last
  layer's scalar features with hidden width ``len(heads) x neuron[-1]``. In
  multi-head mode ``neuron[-1]`` must equal the energy readout's MLP width,
  because MACE's ``remove_pt_head`` reshapes every ``readouts``-named weight
  with that width (validated in :class:`mace_lr.argcheck.LongRangeSettings`).

The module is attached to the model as ``charge_readouts`` on purpose: MACE's
``remove_pt_head`` slices every state-dict key containing ``readouts`` per head,
and these blocks have the energy readouts' exact layout, so a multi-head
MACELR reduces to a single head with no patch. Charges bypass ``scale_shift``
and ``E0``; the raw output is multiplied by the model's ``lr_q_prefactor``
buffer (``charge_scale``) and then projected exactly onto each graph's total
charge by :func:`project_to_total_charge`.
"""

from __future__ import annotations

from typing import Any

import torch
from e3nn import o3
from mace.modules import gate_dict
from mace.modules.blocks import LinearReadoutBlock, NonLinearReadoutBlock
from mace.tools.scatter import scatter_sum

CHARGE_HEAD_TYPES = ("copy_readouts", "mlp")


def project_to_total_charge(
    q_raw: torch.Tensor,
    batch: torch.Tensor,
    total_charge: torch.Tensor,
    num_graphs: int,
) -> torch.Tensor:
    """Shift every graph's charges uniformly so they sum to ``total_charge`` exactly.

    ``q_i = q̃_i + (Q_g − Σ_j q̃_j) / N_g`` -- exact, differentiable,
    permutation-equivariant; the same form as deepmd-lr's
    ``project_to_total_charge`` and MACE's ``AtomicDielectricMACE``.
    """
    ones = torch.ones_like(q_raw)
    counts = scatter_sum(ones, batch, dim=0, dim_size=num_graphs)
    sums = scatter_sum(q_raw, batch, dim=0, dim_size=num_graphs)
    excess = (sums - total_charge.to(q_raw.dtype)) / counts
    return q_raw - excess[batch]


def copy_readout(readout: torch.nn.Module, cueq_config: Any = None) -> torch.nn.Module:
    """A fresh block with the same architecture as a MACE energy readout.

    Mirrors ``mace.modules.extensions._copy_mace_readout`` so that the
    state-dict layout is identical to ``readouts.*`` (per-head slicing works).
    """
    if isinstance(readout, LinearReadoutBlock):
        return LinearReadoutBlock(
            irreps_in=readout.linear.irreps_in,
            irrep_out=readout.linear.irreps_out,
            cueq_config=cueq_config,
        )
    if isinstance(readout, NonLinearReadoutBlock):
        return NonLinearReadoutBlock(
            irreps_in=readout.linear_1.irreps_in,
            MLP_irreps=readout.hidden_irreps,
            gate=readout.non_linearity._modules["acts"][0].f,  # noqa: SLF001
            irrep_out=readout.linear_2.irreps_out,
            num_heads=readout.num_heads,
            cueq_config=cueq_config,
        )
    raise TypeError(f"unsupported readout type {type(readout).__name__}")


class ChargeReadouts(torch.nn.ModuleList):
    """Per-layer charge readouts, summed with MACE's feature-index rule.

    ``forward(node_feats_list, node_heads, num_atoms_arange)`` returns the raw
    latent charge per atom for its own head, shape ``(N,)``, *before*
    ``charge_scale`` and the total-charge projection.
    """

    def __init__(self, blocks: list[torch.nn.Module], head_type: str) -> None:
        super().__init__(blocks)
        if head_type not in CHARGE_HEAD_TYPES:
            raise ValueError(
                f"head_type must be one of {CHARGE_HEAD_TYPES}, got {head_type!r}"
            )
        self.head_type = head_type

    @classmethod
    def from_energy_readouts(
        cls, readouts: torch.nn.ModuleList, cueq_config: Any = None
    ) -> ChargeReadouts:
        """``type: copy_readouts`` -- one copy of every energy readout."""
        return cls(
            [copy_readout(r, cueq_config=cueq_config) for r in readouts],
            "copy_readouts",
        )

    @classmethod
    def mlp(
        cls,
        readouts: torch.nn.ModuleList,
        heads: list[str],
        neuron: list[int],
        activation_function: str = "silu",
        cueq_config: Any = None,
    ) -> ChargeReadouts:
        """``type: mlp`` -- one non-linear readout on the last layer's scalars.

        Only ``neuron[-1]`` is used (MACE's readout has a single hidden layer);
        in multi-head mode it must equal the energy MLP width (checked by
        ``LongRangeSettings.validate_heads``).
        """
        last = readouts[-1]
        irreps_in = (
            last.linear_1.irreps_in
            if isinstance(last, NonLinearReadoutBlock)
            else last.linear.irreps_in
        )
        if (
            activation_function not in gate_dict
            or gate_dict[activation_function] is None
        ):
            raise ValueError(
                f"unknown activation_function {activation_function!r}; "
                f"choose from {[k for k, v in gate_dict.items() if v is not None]}"
            )
        block = NonLinearReadoutBlock(
            irreps_in=irreps_in,
            MLP_irreps=o3.Irreps(f"{len(heads) * int(neuron[-1])}x0e"),
            gate=gate_dict[activation_function],
            irrep_out=o3.Irreps(f"{len(heads)}x0e"),
            num_heads=len(heads),
            cueq_config=cueq_config,
        )
        return cls([block], "mlp")

    def forward(
        self,
        node_feats_list: list[torch.Tensor],
        node_heads: torch.Tensor,
        num_atoms_arange: torch.Tensor,
    ) -> torch.Tensor:
        total: torch.Tensor | None = None
        for i, block in enumerate(self):
            feat_idx = (
                -1 if len(self) == 1 else i
            )  # MACE's rule (models.py, readouts loop)
            q = block(node_feats_list[feat_idx], node_heads)[
                num_atoms_arange, node_heads
            ]
            total = q if total is None else total + q
        assert total is not None
        return total


def energy_mlp_width(readouts: torch.nn.ModuleList, num_heads: int) -> int | None:
    """Scalar width per head of the energy MLP readout, or None for a linear one."""
    if len(readouts) == 0:
        raise ValueError(
            "the model has no energy readouts: use_last_readout_only=True with a "
            "single interaction layer builds none (MACE 0.3.15 then fails in "
            "forward); use num_interactions >= 2 or use_last_readout_only=False"
        )
    last = readouts[-1]
    if isinstance(last, NonLinearReadoutBlock):
        return last.hidden_irreps.count((0, 1)) // num_heads
    return None


#: Pauling electronegativities for the sign-branch report (reporting only).
PAULING_ELECTRONEGATIVITY = {
    1: 2.20,
    3: 0.98,
    4: 1.57,
    5: 2.04,
    6: 2.55,
    7: 3.04,
    8: 3.44,
    9: 3.98,
    11: 0.93,
    12: 1.31,
    13: 1.61,
    14: 1.90,
    15: 2.19,
    16: 2.58,
    17: 3.16,
    19: 0.82,
    20: 1.00,
    22: 1.54,
    24: 1.66,
    25: 1.55,
    26: 1.83,
    27: 1.88,
    28: 1.91,
    29: 1.90,
    30: 1.65,
    31: 1.81,
    32: 2.01,
    33: 2.18,
    34: 2.55,
    35: 2.96,
    37: 0.82,
    38: 0.95,
    47: 1.93,
    53: 2.66,
    55: 0.79,
    56: 0.89,
    79: 2.54,
    82: 2.33,
}


def unflip_sign_for_reporting(
    charges: torch.Tensor, atomic_numbers: torch.Tensor
) -> tuple[float, torch.Tensor]:
    """Pick the chemically conventional global sign of latent charges, for reports only.

    The energy is bilinear in q, so a head trained on energies and forces
    lands on one of two exactly degenerate branches. This chooses the branch on
    which the most electronegative element present carries a negative mean
    charge and returns ``(sign, sign * charges)``; the model itself is never
    modified.
    """
    z = atomic_numbers.detach().cpu()
    q = charges.detach().cpu()
    present = sorted(set(int(v) for v in z.tolist()))
    if len(present) < 2:
        return 1.0, charges
    most_negative_element = max(
        present, key=lambda zz: PAULING_ELECTRONEGATIVITY.get(zz, 0.0)
    )
    mean_q = float(q[z == most_negative_element].mean())
    sign = -1.0 if mean_q > 0 else 1.0
    return sign, charges * sign
