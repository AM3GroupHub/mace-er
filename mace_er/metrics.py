"""``MACELoss`` with the long-range "what to watch" quantities.

Adds ``lr_share_inter = |Σ E_lr| / |Σ inter_e|``, ``mean_abs_q``,
``max_abs_q``, ``frac_q_zero`` (atoms the charge filter switched off) and
``rmse_qn`` (rms projection shift, the neutrality loss's quantity) to
the per-epoch metrics when the model returns them. Extra
keys are ignored by MACE's error tables.
"""

from __future__ import annotations

import torch
from mace.tools.train import MACELoss


class LongRangeMACELoss(MACELoss):
    def __init__(self, loss_fn: torch.nn.Module):
        super().__init__(loss_fn)
        self.add_state("lr_energy_abs", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state(
            "inter_energy_abs", default=torch.tensor(0.0), dist_reduce_fx="sum"
        )
        self.add_state("q_abs_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("q_abs_max", default=torch.tensor(0.0), dist_reduce_fx="max")
        self.add_state("q_count", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("q_zero", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("qn_sq_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("qn_count", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, batch, output):  # pylint: disable=arguments-differ
        super().update(batch, output)
        lr = output.get("lr_energy")
        inter = output.get("interaction_energy")
        if lr is not None and inter is not None:
            self.lr_energy_abs += lr.detach().sum().abs().to(self.lr_energy_abs.dtype)
            self.inter_energy_abs += (
                inter.detach().sum().abs().to(self.inter_energy_abs.dtype)
            )
        q = output.get("charges")
        if q is not None:
            q = q.detach().abs()
            self.q_abs_sum += q.sum().to(self.q_abs_sum.dtype)
            self.q_abs_max = torch.maximum(
                self.q_abs_max, q.max().to(self.q_abs_max.dtype)
            )
            self.q_count += float(q.numel())
            self.q_zero += (q == 0).sum().to(self.q_zero.dtype)
        shift = output.get("charge_projection_shift")
        if shift is not None:
            shift = shift.detach().reshape(-1)
            self.qn_sq_sum += (shift * shift).sum().to(self.qn_sq_sum.dtype)
            self.qn_count += float(shift.numel())

    def compute(self):
        avg_loss, aux = super().compute()
        if float(self.q_count) > 0:
            aux["lr_share_inter"] = (
                self.lr_energy_abs / self.inter_energy_abs.clamp_min(1e-12)
            ).item()
            aux["mean_abs_q"] = (self.q_abs_sum / self.q_count).item()
            aux["max_abs_q"] = self.q_abs_max.item()
            aux["frac_q_zero"] = (self.q_zero / self.q_count).item()
        if float(self.qn_count) > 0:
            aux["rmse_qn"] = torch.sqrt(self.qn_sq_sum / self.qn_count).item()
        return avg_loss, aux
