"""The trained charge filter (roadmap B.1; deepmd-lr ``long_range.charge_filter``).

Pinned, as in deepmd-lr's ``test_charge_filter.py``: small charges exactly
zero, each graph's total kept (neutral and charged), a graph with nothing
above the threshold handled as the plain projection would, the weight C³,
bad settings refused; forces are minus the gradient of the filtered energy;
model = calculator = eval_configs; off means off; a runtime override is
refused in training; the filter is part of the model (config, round trip,
restart refusal, ``remove_pt_head``) and trains.
"""

from __future__ import annotations

import ase.io
import numpy as np
import pytest
import torch
from mace.tools import scripts_utils
from mace.tools.scripts_utils import remove_pt_head

from mace_lr.argcheck import LongRangeSettings
from mace_lr.ase import LongRangeCalculator
from mace_lr.fitting.charge import (
    charge_filter_weight,
    check_charge_filter,
    filter_charges,
)
from mace_lr.model import MACELR
from tests.model_utils import DT, make_model, to_batch, water_box

LR = {"reciprocal": {"alpha": 0.5, "method": "reference", "accuracy": 1e-9}}


def _flat(q_rows, totals):
    q = torch.tensor(np.concatenate(q_rows), dtype=DT)
    batch = torch.cat(
        [torch.full((len(r),), i, dtype=torch.long) for i, r in enumerate(q_rows)]
    )
    return q, batch, torch.tensor(totals, dtype=DT)


class TestFilter:
    def test_small_charges_are_exactly_zero_and_the_total_is_kept(self):
        row = np.array([1e-4, -6e-4, 2.6e-3, 4e-3, -1e-2, 0.0])
        row[-1] = -row[:-1].sum()
        q, batch, total = _flat([row], [0.0])
        out = filter_charges(q, batch, total, 1, (3.5e-3, 1.5e-3))
        assert out[0] == 0 and out[1] == 0
        assert abs(float(out.sum())) < 1e-15
        assert torch.all(torch.sign(out[3:5]) == torch.sign(q[3:5]))

    @pytest.mark.parametrize("total", [0.0, 1.0, -2.0])
    def test_charged_graphs_keep_their_totals(self, total):
        rng = np.random.default_rng(0)
        rows = []
        for n in (40, 25, 33):
            r = rng.normal(0, 2e-3, n)
            r[:4] += (total - r.sum()) / 4 + np.array([0.3, -0.3, 0.2, -0.2])
            rows.append(r)
        q, batch, totals = _flat(rows, [total] * 3)
        out = filter_charges(q, batch, totals, 3, (3e-3, 1e-3))
        sums = torch.zeros(3, dtype=DT).index_add_(0, batch, out)
        torch.testing.assert_close(sums, totals)
        small = q.abs() <= 2e-3
        assert small.any() and not out[small].any()

    def test_nothing_above_threshold_spreads_the_total_uniformly(self):
        q, batch, total = _flat([np.full(4, 0.25e-3), [0.3, -0.3]], [1e-3, 0.0])
        out = filter_charges(q, batch, total, 2, (3e-3, 1e-3))
        torch.testing.assert_close(out[:4], torch.full((4,), 0.25e-3, dtype=DT))
        torch.testing.assert_close(out[4:], q[4:])

    def test_the_weight_is_c3(self):
        c_t, delta = 3e-3, 1e-3
        for x0, want in ((c_t - delta, 0.0), (c_t + delta, 1.0)):
            x = torch.tensor([x0], dtype=DT, requires_grad=True)
            y = charge_filter_weight(x, c_t, delta)
            derivs = [float(y)]
            g = y
            for _ in range(3):
                (g,) = torch.autograd.grad(g.sum(), x, create_graph=True)
                derivs.append(float(g) * (2 * delta) ** len(derivs))
            assert derivs[0] == pytest.approx(want, abs=1e-12)
            assert max(abs(d) for d in derivs[1:]) < 1e-9

    @pytest.mark.parametrize(
        "bad", [(0.0, 0.0), (1e-3, 2e-3), (1e-3, -1e-4), (float("nan"), 1e-4), "x"]
    )
    def test_bad_settings_are_refused(self, bad):
        with pytest.raises(ValueError):
            check_charge_filter(bad)
        with pytest.raises(ValueError):
            LongRangeSettings.from_dict({**LR, "charge_filter": bad}, r_max=6.0)

    def test_none_and_false_mean_no_filter(self):
        assert check_charge_filter(None) is None and check_charge_filter(False) is None
        assert LongRangeSettings.from_dict(LR, r_max=6.0).charge_filter is None


def _frames():
    return [water_box(6, 7.0, 0), water_box(5, 7.0, 3, total_charge=1.0)]


def _median_filter(device="cpu"):
    """(c_t, delta) at the tiny model's median |q|: some atoms go, some stay."""
    plain = make_model(lr_arguments=LR, device=device)
    q = plain(to_batch(_frames(), device=device), compute_force=False)["charges"]
    c_t = float(q.detach().abs().median())
    return c_t, 0.5 * c_t


def _filtered(filt, device="cpu", **kw):
    return make_model(
        lr_arguments={**LR, "charge_filter": list(filt)}, device=device, **kw
    )


class TestModel:
    def test_charges_are_filtered_and_totals_kept(self, device):
        filt = _median_filter(device)
        model = _filtered(filt, device)
        data = to_batch(_frames(), device=device)
        out = model(data, compute_force=True)
        q = out["charges"]
        assert (q == 0).any() and (q != 0).any()
        sums = torch.zeros(2, dtype=DT, device=device).index_add_(0, data["batch"], q)
        torch.testing.assert_close(
            sums, torch.tensor([0.0, 1.0], dtype=DT, device=device)
        )
        assert not (out["charges_projected"] == 0).any()
        assert out["charge_projection_shift"].shape == (2,)

    def test_forces_are_minus_the_gradient_of_the_filtered_energy(self):
        filt = _median_filter()
        model = _filtered(filt)
        frame = _frames()[0]
        out = model(to_batch([frame]), compute_force=True)
        assert (out["charges"] == 0).any()
        forces = out["forces"].detach()
        h = 1e-5
        for i in (0, 5, 13):
            for a in range(3):
                e = []
                for sign in (1, -1):
                    f = frame.copy()
                    f.positions[i, a] += sign * h
                    e.append(float(model(to_batch([f]), compute_force=False)["energy"]))
                fd = -(e[0] - e[1]) / (2 * h)
                assert float(forces[i, a]) == pytest.approx(fd, abs=2e-6)

    def test_off_and_override(self):
        filt = _median_filter()
        plain = make_model(lr_arguments=LR)
        trained = _filtered(filt)  # same seed -> same weights
        data = to_batch(_frames())
        e_plain = plain(data, compute_force=False)["energy"]
        trained.set_charge_filter(False)
        assert trained.effective_charge_filter is None
        torch.testing.assert_close(
            trained(data, compute_force=False)["energy"], e_plain, rtol=0, atol=1e-12
        )
        plain.set_charge_filter(filt)
        trained.set_charge_filter(None)
        a = plain(data, compute_force=False)
        b = trained(data, compute_force=False)
        torch.testing.assert_close(a["energy"], b["energy"], rtol=0, atol=1e-12)
        assert torch.equal(a["charges"] == 0, b["charges"] == 0)

    def test_a_runtime_override_is_refused_in_training(self):
        model = make_model(lr_arguments=LR)
        model.set_charge_filter((1e-3, 5e-4))
        model(to_batch(_frames()), compute_force=True)  # evaluation is fine
        with pytest.raises(RuntimeError, match="long_range.charge_filter"):
            model(to_batch(_frames()), training=True, compute_force=True)
        model.set_charge_filter(None)
        model(to_batch(_frames()), training=True, compute_force=True)

    def test_it_trains(self):
        model = _filtered(_median_filter())
        model.train()
        out = model(to_batch(_frames()), training=True, compute_force=True)
        assert (out["charges"].detach() == 0).any()
        (out["forces"] ** 2).sum().backward()
        grads = [
            p.grad for p in model.charge_readouts.parameters() if p.grad is not None
        ]
        assert grads and sum(float(g.abs().sum()) for g in grads) > 0


class TestPartOfTheModel:
    def test_config_round_trip(self, tmp_path):
        filt = (0.0035, 0.0015)
        model = _filtered(filt)
        assert model.lr_arguments["charge_filter"] == list(filt)
        config = scripts_utils.extract_config_mace_model(model)
        rebuilt = MACELR(**config)
        rebuilt.load_state_dict(model.state_dict())
        assert rebuilt.effective_charge_filter == pytest.approx(filt)
        torch.save(model, tmp_path / "m.model")
        again = torch.load(tmp_path / "m.model", weights_only=False)
        assert again.effective_charge_filter == pytest.approx(filt)

    def test_restart_with_a_changed_or_missing_filter_is_refused(self):
        a = _filtered((0.0035, 0.0015))
        with pytest.raises(ValueError, match="lr_charge_filter"):
            _filtered((0.004, 0.0015)).load_state_dict(a.state_dict())
        with pytest.raises(RuntimeError, match="lr_charge_filter"):
            make_model(lr_arguments=LR).load_state_dict(a.state_dict())
        with pytest.raises(RuntimeError, match="lr_charge_filter"):
            a.load_state_dict(make_model(lr_arguments=LR).state_dict())

    def test_remove_pt_head_keeps_it(self):
        heads = ("pt_head", "Default")
        lr = {**LR, "charge_filter": [1e-3, 5e-4], "heads_enabled": {"pt_head": False}}
        model = make_model(lr_arguments=lr, heads=heads)
        with pytest.warns(UserWarning, match="does not have"):
            single = remove_pt_head(model, "Default")
        assert single.effective_charge_filter == pytest.approx((1e-3, 5e-4))
        frames = _frames()
        out = model(
            to_batch(frames, heads=heads, head_names=["Default"] * 2),
            compute_force=False,
        )
        out1 = single(to_batch(frames, heads=("Default",)), compute_force=False)
        torch.testing.assert_close(out1["charges"], out["charges"], rtol=0, atol=1e-10)


class TestSimulationPaths:
    def test_model_calculator_and_eval_configs_agree(self, tmp_path):
        filt = _median_filter()
        model = _filtered(filt)
        path = tmp_path / "f.model"
        torch.save(model, path)
        frame = _frames()[0]
        ref = model(to_batch([frame]), compute_force=True)
        atoms = frame.copy()
        atoms.calc = LongRangeCalculator(model_paths=str(path), default_dtype="float64")
        assert atoms.get_potential_energy() == pytest.approx(
            float(ref["energy"]), abs=1e-8
        )
        np.testing.assert_allclose(
            atoms.calc.results["charges"], ref["charges"].detach().numpy(), atol=1e-10
        )
        off = frame.copy()
        off.calc = LongRangeCalculator(
            model_paths=str(path), default_dtype="float64", charge_filter=False
        )
        off.get_potential_energy()
        assert not (off.calc.results["charges"] == 0).any()

        from mace_lr.cli import eval_configs

        xyz = tmp_path / "in.xyz"
        ase.io.write(xyz, [frame])
        for spec, any_zero in ((None, True), ("off", False)):
            out_xyz = tmp_path / f"out_{spec}.xyz"
            args = eval_configs.build_parser().parse_args(
                ["--configs", str(xyz), "--model", str(path), "--output", str(out_xyz)]
                + (["--charge_filter", spec] if spec else [])
            )
            eval_configs.run(args)
            q = ase.io.read(out_xyz).arrays["MACE_charges"]
            assert bool((q == 0).any()) is any_zero

    def test_calculator_refuses_a_filter_without_charges(self, tmp_path):
        from tests.model_utils import make_short_range_model

        path = tmp_path / "sr.model"
        torch.save(make_short_range_model(), path)
        with pytest.raises(ValueError, match="MACELR"):
            LongRangeCalculator(model_paths=str(path), charge_filter=(1e-3, 5e-4))

    def test_parse_charge_filter(self):
        from mace_lr.cli.eval_configs import parse_charge_filter

        assert parse_charge_filter("off") is False
        assert parse_charge_filter("0.0035,0.0015") == (0.0035, 0.0015)
        assert parse_charge_filter("[0.0035, 0.0015]") == (0.0035, 0.0015)
