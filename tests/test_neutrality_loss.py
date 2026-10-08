"""The charge-neutrality penalty (deepmd-lr ``ener_lr``).

Pinned: the shift the model reports is what the projection added
(``charges = raw + shift``, totals included); weight 0 is the base loss
itself; the mse/mae values; the gradient reaches the charge head and the
shared layers; a few Adam steps on the term shrink the shift; models without
charges and negative weights are refused; the CLI wires it into both stages.
"""

from __future__ import annotations

import argparse

import pytest
import torch

from mace_lr.loss import ChargeShiftLoss, wrap
from tests.model_utils import DT, make_model, to_batch, water_box

LR = {"reciprocal": {"alpha": 0.5, "method": "reference", "accuracy": 1e-9}}


def _data(device="cpu"):
    frames = [water_box(4, 6.0, 0), water_box(5, 6.5, 1, total_charge=1.0)]
    for f in frames:
        f.info["REF_energy"] = 0.0
        f.arrays["REF_forces"] = f.positions * 0.0
    return to_batch(frames, device=device)


def test_shift_is_what_the_projection_added(device):
    model = make_model(lr_arguments=LR, device=device)
    data = _data(device)
    out = model(data, compute_force=False)
    shift = out["charge_projection_shift"]
    torch.testing.assert_close(
        out["charges"], out["charges_raw"] + shift[data["batch"]], rtol=0, atol=1e-14
    )
    n = torch.bincount(data["batch"]).to(DT)
    raw_sum = torch.zeros(2, dtype=DT, device=device).index_add_(
        0, data["batch"], out["charges_raw"]
    )
    torch.testing.assert_close(
        shift, (torch.tensor([0.0, 1.0], dtype=DT, device=device) - raw_sum) / n
    )


class _Base(torch.nn.Module):
    def forward(self, pred, ref):
        return pred["energy"].sum() * 0.0 + 1.0


def test_values_and_zero_weight():
    base = _Base()
    assert wrap(base, 0.0, "mse") is base and wrap(base, None, "mse") is base
    pred = {
        "energy": torch.zeros(2),
        "charge_projection_shift": torch.tensor([0.3, -0.1]),
    }
    mse = ChargeShiftLoss(base, 10.0, "mse")(pred=pred, ref=None)
    mae = ChargeShiftLoss(base, 10.0, "mae")(pred=pred, ref=None)
    assert float(mse) == pytest.approx(1.0 + 10.0 * (0.09 + 0.01) / 2)
    assert float(mae) == pytest.approx(1.0 + 10.0 * 0.2)


def test_refusals():
    with pytest.raises(ValueError):
        ChargeShiftLoss(_Base(), -1.0)
    with pytest.raises(ValueError):
        ChargeShiftLoss(_Base(), 1.0, "huber")
    with pytest.raises(ValueError, match="MACELR"):
        ChargeShiftLoss(_Base(), 1.0)(pred={"energy": torch.zeros(1)}, ref=None)
    from mace_lr.cli.run_train import prepare_args

    for model, weight, swa in (("ScaleShiftMACE", 1.0, None), ("MACELR", -1.0, None),
                               ("ScaleShiftMACE", 0.0, 2.0)):  # fmt: skip
        args = argparse.Namespace(
            model=model, lr_arguments=None, charge_shift_weight=weight,
            swa_charge_shift_weight=swa, num_interactions=2,
        )  # fmt: skip
        with pytest.raises(ValueError, match="charge_shift_weight"):
            prepare_args(args)


def test_gradient_reaches_the_head_and_the_shared_layers():
    model = make_model(lr_arguments=LR)
    data = _data()
    loss_fn = ChargeShiftLoss(_Base(), 1.0)
    out = model(data, training=True, compute_force=True)
    loss_fn(pred=out, ref=data).backward()
    head = sum(
        float(p.grad.abs().sum())
        for p in model.charge_readouts.parameters()
        if p.grad is not None
    )
    shared = sum(
        float(p.grad.abs().sum())
        for p in model.interactions.parameters()
        if p.grad is not None
    )
    energy_readout = [p.grad for p in model.readouts.parameters() if p.grad is not None]
    assert head > 0 and shared > 0
    assert all(float(g.abs().sum()) == 0 for g in energy_readout)


def test_a_few_steps_shrink_the_shift():
    torch.manual_seed(0)
    model = make_model(lr_arguments={**LR, "charge_net": {"charge_scale": 1.0}})
    data = _data()
    loss_fn = ChargeShiftLoss(_Base(), 1.0)

    def rms():
        s = model(data, compute_force=False)["charge_projection_shift"]
        return float(s.pow(2).mean().sqrt())

    before = rms()
    opt = torch.optim.Adam(
        model.parameters(), lr=1e-2
    )  # the penalty reaches the shared layers too
    for _ in range(100):
        opt.zero_grad()
        loss_fn(
            pred=model(data, training=True, compute_force=False), ref=data
        ).backward()
        opt.step()
    assert before > 0 and rms() < 0.25 * before


@pytest.mark.gpu
def test_cli_two_stages_with_swa(tmp_path):
    from tests.test_training_smoke import _eval_rows, _run

    work = tmp_path / "work"
    result = _run(
        work, "--max_num_epochs", "2", "--charge_shift_weight", "10",
        "--swa", "--start_swa", "1", "--swa_charge_shift_weight", "100",
        name="qn",
    )  # fmt: skip
    log = result.stdout + result.stderr
    assert result.returncode == 0, log[-4000:]
    assert "10.0 * mse(charge_projection_shift)" in log
    assert "100.0 * mse(charge_projection_shift)" in log
    rows = _eval_rows(work)
    assert rows and "rmse_qn" in rows[-1]
