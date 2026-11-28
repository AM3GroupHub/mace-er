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
  with that width (validated in :class:`mace_er.argcheck.LongRangeSettings`).

The module is attached to the model as ``charge_readouts`` on purpose: MACE's
``remove_pt_head`` slices every state-dict key containing ``readouts`` per head,
and these blocks have the energy readouts' exact layout, so a multi-head
MACEER reduces to a single head with no patch. Charges bypass ``scale_shift``
and ``E0``; the raw output is multiplied by the model's ``lr_q_prefactor``
buffer (``charge_scale``) and then projected exactly onto each graph's total
charge by :func:`project_to_total_charge`.
"""

from __future__ import annotations

import math
from numbers import Real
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
    return q_raw + projection_shift(q_raw, batch, total_charge, num_graphs)[batch]


def projection_shift(
    q_raw: torch.Tensor,
    batch: torch.Tensor,
    total_charge: torch.Tensor,
    num_graphs: int,
) -> torch.Tensor:
    """Per-graph uniform shift the projection applies, ``(Q_g − Σ_j q̃_j) / N_g``, shape ``(G,)``.

    What deepmd-lr's ``ener_lr`` neutrality loss penalises: a head that already
    predicts the right total needs no shift.
    """
    ones = torch.ones_like(q_raw)
    counts = scatter_sum(ones, batch, dim=0, dim_size=num_graphs)
    sums = scatter_sum(q_raw, batch, dim=0, dim_size=num_graphs)
    return (total_charge.to(q_raw.dtype) - sums) / counts


def check_charge_filter(charge_filter: Any) -> tuple[float, float] | None:
    """Validate ``charge_filter = (c_t, delta)``: finite, ``0 < delta <= c_t``.

    ``None`` and ``False`` both return None (no filter). deepmd-lr's rule.
    """
    if charge_filter is None or charge_filter is False:
        return None
    if isinstance(charge_filter, str):
        raise ValueError("charge_filter must be a pair (c_t, delta)")
    try:
        c_t, delta = (float(x) for x in charge_filter)
    except (TypeError, ValueError):
        raise ValueError("charge_filter must be a pair (c_t, delta)") from None
    if not (math.isfinite(c_t) and math.isfinite(delta) and 0.0 < delta <= c_t):
        raise ValueError(
            f"charge_filter needs finite 0 < delta <= c_t, got c_t={c_t}, delta={delta}"
        )
    return c_t, delta


def charge_filter_weight(
    charge: torch.Tensor, c_t: float, delta: float
) -> torch.Tensor:
    """0 for ``|q| <= c_t − delta``, 1 for ``|q| >= c_t + delta``, C³ between.

    ``y = 35u⁴ − 84u⁵ + 70u⁶ − 20u⁷`` with ``u = (|q| − c_t + delta) / (2 delta)``
    clipped to [0, 1] (deepmd-lr ``a001798``).
    """
    u = torch.clamp((charge.abs() - (c_t - delta)) / (2.0 * delta), 0.0, 1.0)
    u2 = u * u
    return u2 * u2 * (35.0 - 84.0 * u + 70.0 * u2 - 20.0 * u2 * u)


def filter_charges(
    charges: torch.Tensor,
    batch: torch.Tensor,
    total_charge: torch.Tensor,
    num_graphs: int,
    charge_filter: tuple[float, float],
) -> torch.Tensor:
    r"""Switch small charges off, smoothly, and restore each graph's total on the rest.

    Flat-layout port of deepmd-lr's ``filter_charges``. With weights ``y_i``
    from :func:`charge_filter_weight`,

    .. math:: q'_i = y_i q_i + y_i (Q_g - \sum_j y_j q_j) / \sum_j y_j ,

    so an atom switched off is *exactly* zero. A graph with no atom above the
    threshold gets ``Q_g / N_g`` on every atom (what the plain projection of
    zero charges gives). ``charges`` already satisfy the totals (applied after
    :func:`project_to_total_charge`); differentiable, C³.
    """
    y = charge_filter_weight(charges, *charge_filter)
    kept = y * charges
    total = total_charge.to(charges.dtype).reshape(-1)
    deficit = total - scatter_sum(kept, batch, dim=0, dim_size=num_graphs)
    y_sum = scatter_sum(y, batch, dim=0, dim_size=num_graphs)
    counts = scatter_sum(torch.ones_like(y), batch, dim=0, dim_size=num_graphs)
    any_kept = y_sum > 0
    safe = torch.where(any_kept, y_sum, torch.ones_like(y_sum))
    share = torch.where(
        any_kept[batch], y / safe[batch], 1.0 / torch.clamp(counts, min=1.0)[batch]
    )
    return kept + share * deficit[batch]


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


#: Default short-contact envelope, in covalent-radius sums (``charge_net.envelope``).
DEFAULT_CHARGE_ENVELOPE = (0.5, 0.8)


def charge_envelope(
    lengths: torch.Tensor,
    node_attrs: torch.Tensor,
    edge_index: torch.Tensor,
    atomic_numbers: torch.Tensor,
    covalent_radii: torch.Tensor,
    bounds: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """Per-atom factor in ``[0, 1]`` switching the charge off at short contacts.

    For every edge ``x = r_ij / (R_i + R_j)`` with ``R`` the covalent radii
    (MACE's own contact scale, the one ZBL and the Agnesi transform use), a
    C2 quintic step ``s(x)`` is 0 at ``x <= x_lo``, 1 at ``x >= x_hi`` and
    monotone between; the atom's factor is the product of ``s`` over its
    edges. ``bounds = (x_lo, x_hi)``. Exactly 1 whenever every neighbour is
    beyond ``x_hi``. Choose ``x_hi`` below the shortest fitted contact and
    keep its distance window inside ``r_max`` for every element pair.
    This suppresses raw charges; the subsequent total-charge projection
    can restore nonzero final charges on those atoms.
    """
    z = atomic_numbers[node_attrs.argmax(dim=1)]
    radius = covalent_radii[z]
    sender, receiver = edge_index[0], edge_index[1]
    x = lengths.reshape(-1) / (radius[sender] + radius[receiver])
    t = ((x - bounds[0]) / (bounds[1] - bounds[0])).clamp(0.0, 1.0)
    s = (t * t * t * (t * (6.0 * t - 15.0) + 10.0)).clamp(0.0, 1.0)
    # Keep zeros exact without differentiating log(0). The constant -inf
    # branch makes the product and its first two derivatives zero there.
    positive = s > 0
    log_s = torch.where(positive, s, torch.ones_like(s)).log()
    log_s = torch.where(positive, log_s, -torch.inf)
    log_w = torch.zeros(num_nodes, dtype=s.dtype, device=s.device).index_add_(
        0, receiver, log_s
    )
    return torch.exp(log_w)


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


def screening_factor(eps_inf: Any) -> float:
    r"""``sqrt(eps_inf)``: model charges to screened charges (reporting only).

    The model's Coulomb energy ``q_i q_j / (4 pi eps_0 r)`` is the screened
    ``q~_i q~_j / (4 pi eps_0 eps_inf r)`` of a medium with high-frequency
    dielectric constant ``eps_inf``, so the physical charges are
    ``q~ = sqrt(eps_inf) q``. Energies and forces never change with it.
    """
    if isinstance(eps_inf, bool) or not isinstance(eps_inf, Real):
        raise TypeError(f"eps_inf must be a positive finite number, got {eps_inf!r}")
    value = float(eps_inf)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(
            f"eps_inf must be positive and finite, got {eps_inf!r}; the vacuum "
            "value is 1.0 and a physical high-frequency dielectric constant is "
            "at least that."
        )
    return math.sqrt(value)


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
