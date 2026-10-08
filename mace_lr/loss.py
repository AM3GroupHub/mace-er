"""Charge-neutrality penalty: deepmd-lr's ``ener_lr`` for MACE's losses (roadmap B.2).

The projection onto the total charge adds one constant per graph to the raw
charges, so a constant in the raw charges is invisible to the energy and a
material's raw offset is left free. deepmd-lr met the consequence on a C/Si
model (raw +0.8496 e in diamond, +0.8466 e in silicon): harmless in each bulk,
but at an interface the projection subtracts the common mean and leaves a
separation that grows with thickness. The penalty pins the free constant:

    weight * mean_g delta_g^2     (kind "mse")
    weight * mean_g |delta_g|     (kind "mae")

with ``delta_g = (Q_g - Σ_i q̃_i) / N_g`` the model's ``charge_projection_shift``
(raw charges after ``charge_scale``). Off by default; inference is untouched.
MACE has no prefactor schedule, so the weight is constant, with its own value
in the SWA/stage-two loss (``--swa_charge_shift_weight``).
"""

from __future__ import annotations

from typing import Any

import torch

SHIFT_KEY = "charge_projection_shift"
KINDS = ("mse", "mae")


class ChargeShiftLoss(torch.nn.Module):
    """``base(pred, ref) + weight * penalty(pred["charge_projection_shift"])``."""

    def __init__(self, base: torch.nn.Module, weight: float, kind: str = "mse") -> None:
        super().__init__()
        if kind not in KINDS:
            raise ValueError(
                f"charge shift loss kind must be one of {KINDS}, got {kind!r}"
            )
        weight = float(weight)
        if not weight >= 0.0:
            raise ValueError(f"charge_shift_weight must be >= 0, got {weight}")
        self.base = base
        self.weight = weight
        self.kind = kind

    def penalty(self, shift: torch.Tensor) -> torch.Tensor:
        shift = shift.reshape(-1)
        if self.kind == "mae":
            return shift.abs().mean()
        return (shift * shift).mean()

    def forward(self, pred: dict[str, Any], ref: Any, **kwargs: Any) -> torch.Tensor:
        loss = self.base(pred=pred, ref=ref, **kwargs)
        if self.weight == 0.0:
            return loss
        shift = pred.get(SHIFT_KEY)
        if shift is None:
            raise ValueError(
                "charge_shift_weight > 0 needs a MACELR model: the model output has no "
                f"'{SHIFT_KEY}', so there are no charges to constrain"
            )
        return loss + self.weight * self.penalty(shift).to(loss.dtype)

    def __repr__(self) -> str:
        return f"{self.base!r} + {self.weight} * {self.kind}(charge_projection_shift)"


def wrap(loss_fn: torch.nn.Module, weight: float | None, kind: str) -> torch.nn.Module:
    """Wrap only when a positive weight is asked for (zero: the base loss, bit-identical)."""
    if not weight:
        return loss_fn
    return ChargeShiftLoss(loss_fn, weight, kind)
