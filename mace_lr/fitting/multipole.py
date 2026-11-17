"""Readouts for latent dipoles, inverse hardness and polarizability (docs/multipoles.md).

Built as ChengUCB/mace's ``MACELES`` builds them (``extensions.py`` at
``0e868db``), one block per interaction layer, summed over layers with MACE's
feature-index rule:

* ``u`` -- a ``LinearReadoutBlock`` from the layer's irreps to ``1x1o``:
  ``u_i = Σ_layers W_l · h_i^(l)[1o]``, the same for every head. e3nn 0.4.4
  emits l = 1 in Cartesian order (x, y, z), so the vector needs no
  permutation.
* ``κ`` -- a copy of every energy readout, one value per head.
* ``α``, isotropic -- the same, one scalar per head.
* ``α``, anisotropic (``alpha_irreps``, default ``0e + 1o + 2e``) -- the sum of
  three symmetric parts: the per-head scalar times the identity (``0e``); a
  ``1x0e + 1x2e`` linear readout mapped to a symmetric Cartesian tensor
  (``2e``, needs ``max_L >= 2``); and ``Σ_c w_c(s) v_c ⊗ v_c`` over the layer's
  vector channels after an equivariant linear map (``1o``,
  :class:`DyadicPolarizabilityBlock`).

State-dict names follow mace-lr's ``remove_pt_head`` rule
(tests/test_state_dict_keys.py): the per-head copies are ``*_readouts`` with
the energy readouts' exact layout, so MACE slices them per head; the
head-independent blocks are ``*_blocks`` and avoid ``readouts``, ``scale``
and ``shift``.

With an enabled ``cueq_config`` every block is built with cuEquivariance's
linear maps, the state dict keeps its keys, and the node features arrive in
the config's layout: in ``ir_mul`` a ``1o`` segment of ``c`` channels is
``(3, c)`` rather than e3nn's ``(c, 3)``, which only the ``1o`` part of α
reads directly. The ``1x1o`` and ``1x0e + 1x2e`` outputs have one channel,
so their layout is e3nn's either way.
"""

from __future__ import annotations

from typing import Any

import torch
from e3nn import o3
from e3nn.io import CartesianTensor
from mace.modules.blocks import LinearReadoutBlock
from mace.modules.wrapper_ops import Linear

from .charge import copy_readout

__all__ = ["DyadicPolarizabilityBlock", "MultipoleReadouts", "symmetric_basis"]

ALPHA_PARTS = ("0e", "1o", "2e")


def symmetric_basis() -> torch.Tensor:
    """``(6, 3, 3)``: ``1x0e + 1x2e`` components to a symmetric 3x3 tensor (e3nn)."""
    return CartesianTensor("ij=ji").reduced_tensor_products().change_of_basis


class DyadicPolarizabilityBlock(torch.nn.Module):
    r"""``α = Σ_c w_c(s) v_c ⊗ v_c``: a symmetric tensor from the vector channels.

    ChengUCB/mace's ``LinearLesReadoutBlock`` (``blocks.py``, MIT) for the
    e3nn layout: an equivariant ``Linear`` from ``irreps_in`` to itself, then
    weights ``w = W s + b`` from its ``0e`` channels (squared when
    ``weights_positive``) on the outer products of its ``1o`` channels.
    """

    def __init__(
        self,
        irreps_in: o3.Irreps,
        weights_positive: bool = False,
        cueq_config: Any = None,
    ) -> None:
        super().__init__()
        self.irreps_in = o3.Irreps(str(irreps_in))
        self.weights_positive = bool(weights_positive)
        #: Whether the features come in cuEquivariance's ``ir_mul`` layout.
        self.ir_mul = _is_ir_mul(cueq_config)
        self.linear = Linear(
            irreps_in=self.irreps_in, irreps_out=self.irreps_in, cueq_config=cueq_config
        )
        self.scalar_slices: list[tuple[int, int]] = []
        self.vector_slices: list[tuple[int, int]] = []
        n_scalar = n_vector = offset = 0
        for mul, ir in self.irreps_in:
            width = mul * ir.dim
            if ir.l == 0 and ir.p == 1:
                self.scalar_slices.append((offset, offset + width))
                n_scalar += mul
            elif ir.l == 1 and ir.p == -1:
                self.vector_slices.append((offset, offset + width))
                n_vector += mul
            offset += width
        if n_scalar == 0 or n_vector == 0:
            raise ValueError(
                f"the 1o part of alpha needs 0e and 1o channels, got {self.irreps_in}"
            )
        self.weight_net = torch.nn.Linear(n_scalar, n_vector, bias=True)

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        if "ir_mul" not in self.__dict__:  # saved before cuEquivariance support
            self.ir_mul = False

    def _vectors(self, y: torch.Tensor, a: int, b: int) -> torch.Tensor:
        """``(N, c, 3)``: the ``1o`` channels of one segment."""
        if self.ir_mul:
            return y[:, a:b].reshape(y.shape[0], 3, -1).transpose(1, 2)
        return y[:, a:b].reshape(y.shape[0], -1, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.linear(x)
        s = torch.cat([y[:, a:b] for a, b in self.scalar_slices], dim=-1)
        v = torch.cat([self._vectors(y, a, b) for a, b in self.vector_slices], dim=1)
        w = self.weight_net(s)
        if self.weights_positive:
            w = w * w
        return torch.einsum("nc,nca,ncb->nab", w, v, v)


def _layer_irreps(readout: torch.nn.Module) -> o3.Irreps:
    linear = readout.linear if hasattr(readout, "linear") else readout.linear_1
    return o3.Irreps(str(linear.irreps_in))


def _is_ir_mul(cueq_config: Any) -> bool:
    """Whether an enabled cuEquivariance config lays features out ``ir_mul``."""
    if cueq_config is None or not getattr(cueq_config, "enabled", False):
        return False
    return getattr(cueq_config, "layout_str", "mul_ir") == "ir_mul"


class MultipoleReadouts(torch.nn.Module):
    """The ``u``, ``κ`` and ``α`` readouts of a model, as configured.

    ``forward(node_feats_list, node_heads, num_atoms_arange)`` returns the
    raw outputs ``{"dipoles": (N, 3), "kappa": (N,), "polarizability": (N,)
    or (N, 3, 3)}`` (each present only when configured), summed over layers,
    before the prefactors and the positivity maps, which belong to the model.
    """

    def __init__(
        self,
        readouts: torch.nn.ModuleList,
        dipoles: bool,
        kappa: bool,
        polarizability: dict[str, Any] | None,
        cueq_config: Any = None,
    ) -> None:
        super().__init__()
        layers = [_layer_irreps(r) for r in readouts]
        self.dipole_blocks = None
        if dipoles:
            for irreps in layers:
                if o3.Irrep("1o") not in [ir for _, ir in irreps]:
                    raise ValueError(f"dipoles need 1o node features, got {irreps}")
            self.dipole_blocks = torch.nn.ModuleList(
                [
                    LinearReadoutBlock(irreps, o3.Irreps("1x1o"), cueq_config)
                    for irreps in layers
                ]
            )
        self.kappa_readouts = (
            torch.nn.ModuleList([copy_readout(r, cueq_config) for r in readouts])
            if kappa
            else None
        )
        self.anisotropic = False
        self.alpha_readouts = None
        self.alpha_2e_blocks = None
        self.alpha_1o_blocks = None
        if polarizability is not None:
            self.anisotropic = bool(polarizability["anisotropic"])
            parts = polarizability["alpha_irreps"] if self.anisotropic else ["0e"]
            if "0e" in parts:
                self.alpha_readouts = torch.nn.ModuleList(
                    [copy_readout(r, cueq_config) for r in readouts]
                )
            if "2e" in parts:
                for irreps in layers:
                    if o3.Irrep("2e") not in [ir for _, ir in irreps]:
                        raise ValueError(
                            f"the 2e part of alpha needs 2e node features (max_L >= 2), "
                            f"got {irreps}"
                        )
                self.alpha_2e_blocks = torch.nn.ModuleList(
                    [
                        LinearReadoutBlock(irreps, o3.Irreps("1x0e+1x2e"), cueq_config)
                        for irreps in layers
                    ]
                )
            if "1o" in parts:
                self.alpha_1o_blocks = torch.nn.ModuleList(
                    [
                        DyadicPolarizabilityBlock(
                            irreps,
                            polarizability["alpha_1o_weights_positive"],
                            cueq_config,
                        )
                        for irreps in layers
                    ]
                )
        self.register_buffer("cartesian_basis", symmetric_basis(), persistent=False)

    def forward(
        self,
        node_feats_list: list[torch.Tensor],
        node_heads: torch.Tensor,
        num_atoms_arange: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        n_layers = len(
            self.kappa_readouts
            or self.alpha_readouts
            or self.dipole_blocks
            or self.alpha_2e_blocks
            or self.alpha_1o_blocks
        )

        def feats(i: int) -> torch.Tensor:  # MACE's rule (models.py, readouts loop)
            return node_feats_list[-1 if n_layers == 1 else i]

        def per_head(blocks: torch.nn.ModuleList) -> torch.Tensor:
            return sum(
                block(feats(i), node_heads)[num_atoms_arange, node_heads]
                for i, block in enumerate(blocks)
            )

        if self.dipole_blocks is not None:
            out["dipoles"] = sum(
                block(feats(i)) for i, block in enumerate(self.dipole_blocks)
            )
        if self.kappa_readouts is not None:
            out["kappa"] = per_head(self.kappa_readouts)
        if self.alpha_readouts is not None or self.anisotropic:
            if not self.anisotropic:
                out["polarizability"] = per_head(self.alpha_readouts)
            else:
                n = node_heads.shape[0]
                alpha = node_feats_list[-1].new_zeros((n, 3, 3))
                if self.alpha_readouts is not None:
                    iso = per_head(self.alpha_readouts)
                    alpha = alpha + iso[:, None, None] * torch.eye(
                        3, dtype=alpha.dtype, device=alpha.device
                    )
                if self.alpha_2e_blocks is not None:
                    basis = self.cartesian_basis.to(alpha.dtype)
                    for i, block in enumerate(self.alpha_2e_blocks):
                        alpha = alpha + torch.einsum(
                            "ijk,ni->njk", basis, block(feats(i))
                        )
                if self.alpha_1o_blocks is not None:
                    for i, block in enumerate(self.alpha_1o_blocks):
                        alpha = alpha + block(feats(i))
                out["polarizability"] = alpha
        return out
