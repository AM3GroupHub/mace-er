"""``mace_lr_wall_scan`` (roadmap A.5): pair compression scans and their verdicts."""

from __future__ import annotations

import json

import ase.io
import numpy as np
import pytest
import torch
from mace import modules

from mace_lr.cli import wall_scan
from tests.model_utils import DT, base_config, make_model, water_box


def _result(r, total, lr=None, q=None, long_range=True):
    r = np.asarray(r, dtype=float)
    total = np.asarray(total, dtype=float)
    lr = np.zeros_like(total) if lr is None else np.asarray(lr, dtype=float)
    q = np.zeros_like(total) if q is None else np.asarray(q, dtype=float)
    return {
        "bond": float(r.max()) + 0.1,
        "r": r.tolist(),
        "total": total.tolist(),
        "sr": (total - lr).tolist(),
        "lr": lr.tolist(),
        "q_i": q.tolist(),
        "q_j": (-q).tolist(),
        "fmax": np.ones_like(total).tolist(),
        "q_i0": 0.0,
        "q_j0": 0.0,
        "long_range": long_range,
    }


R = np.linspace(1.0, 0.5, 11)


class TestJudge:
    def test_monotone_repulsive_wall_passes(self):
        res = _result(R, np.exp(1.0 / R) - np.e)
        v = wall_scan.judge(res, floor=0.9, zbl=None, mono_tol=1e-3)
        assert v["verdict"] == "PASS" and v["n_points"] == 8

    def test_only_the_sub_floor_region_is_judged(self):
        total = np.exp(1.0 / R) - np.e
        total[0] = 50.0  # a bump above the floor is ignored
        v = wall_scan.judge(_result(R, total), floor=0.9, zbl=None, mono_tol=1e-3)
        assert v["verdict"] == "PASS"

    def test_a_dip_fails_c1(self):
        total = np.exp(1.0 / R) - np.e
        total[-3] -= 5.0
        v = wall_scan.judge(_result(R, total), floor=0.9, zbl=None, mono_tol=1e-3)
        assert not v["C1_monotone"] and v["verdict"] == "FAIL"

    def test_collapse_fails_c2(self):
        v = wall_scan.judge(
            _result(R, -(np.linspace(0, 100, 11) ** 2)),
            floor=0.9,
            zbl=None,
            mono_tol=1e-3,
        )
        assert not v["C2_repulsive"] and v["verdict"] == "FAIL"

    def test_weaker_than_half_the_scaled_zbl_fails_c2(self):
        total = np.linspace(0, 1, 11)
        zbl = np.linspace(0, 10, 11)
        v = wall_scan.judge(_result(R, total), floor=0.9, zbl=zbl, mono_tol=1e-3)
        assert not v["C2_repulsive"]
        v = wall_scan.judge(_result(R, 6 * total), floor=0.9, zbl=zbl, mono_tol=1e-3)
        assert v["C2_repulsive"]

    def test_long_range_runaway_fails_c3(self):
        total = np.linspace(0, 10, 11)
        lr = -np.linspace(0, 30, 11)
        v = wall_scan.judge(
            _result(R, total, lr=lr), floor=0.9, zbl=None, mono_tol=1e-3
        )
        assert not v["C3_lr_bounded"] and v["verdict"] == "FAIL"

    def test_charge_runaway_fails_c4_but_not_for_short_range_models(self):
        total = np.linspace(0, 10, 11)
        q = np.linspace(0, 3, 11)
        v = wall_scan.judge(_result(R, total, q=q), floor=0.9, zbl=None, mono_tol=1e-3)
        assert not v["C4_charges_bounded"]
        v = wall_scan.judge(
            _result(R, total, q=q, long_range=False), floor=0.9, zbl=None, mono_tol=1e-3
        )
        assert v["C4_charges_bounded"]

    def test_nan_fails_c5(self):
        total = np.linspace(0, 10, 11)
        total[-1] = np.nan
        v = wall_scan.judge(_result(R, total), floor=0.9, zbl=None, mono_tol=1e-3)
        assert not v["C5_finite"] and v["verdict"] == "FAIL"

    def test_too_few_points_below_the_floor_fail(self):
        v = wall_scan.judge(_result(R, R), floor=0.5, zbl=None, mono_tol=1e-3)
        assert v["verdict"] == "FAIL" and "fewer than two" in v["reason"]


def test_floors_parsing(tmp_path):
    manifest = {"train_pair_floors_A": {"O-H": {"min": 0.87, "median": 0.9}}}
    path = tmp_path / "m.json"
    path.write_text(json.dumps(manifest))
    floors = wall_scan.load_floors(str(path))
    assert floors == {"O-H": 0.87, "H-O": 0.87}
    assert wall_scan.load_floors('{"O-O": 2.35}')["O-O"] == 2.35
    with pytest.raises(ValueError):
        wall_scan.parse_pair("O-H:1.0:0.5")


def test_zbl_helper_matches_maces_pair_repulsion():
    model = make_model(num_interactions=1, pair_repulsion=True)
    fn = model.pair_repulsion_fn
    r = np.array([0.4, 0.6, 0.8, 1.0, 1.5])
    ours = wall_scan.zbl_pair_energy(model, 8, 1, r)
    # MACE's own term on an O-H dimer, both directed edges
    z_table = list(model.atomic_numbers)
    attrs = torch.zeros(2, len(z_table), dtype=DT)
    attrs[0, z_table.index(8)] = 1.0
    attrs[1, z_table.index(1)] = 1.0
    edge_index = torch.tensor([[0, 1], [1, 0]])
    theirs = []
    for x in r:
        lengths = torch.full((2, 1), float(x), dtype=DT)
        theirs.append(float(fn(lengths, attrs, edge_index, model.atomic_numbers).sum()))
    assert np.allclose(ours, theirs, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("long_range", [True, False], ids=["MACELR", "ScaleShiftMACE"])
def test_scan_end_to_end(tmp_path, long_range):
    cfg = dict(num_interactions=1, pair_repulsion=True, distance_transform="Agnesi")
    torch.manual_seed(0)
    model = (
        make_model(**cfg)
        if long_range
        else modules.ScaleShiftMACE(**base_config(**cfg)).to(DT)
    )
    model_path = tmp_path / "m.model"
    torch.save(model, model_path)
    frame_path = tmp_path / "f.xyz"
    ase.io.write(frame_path, water_box(4, 6.0, 0))
    out_json = tmp_path / "scan.json"
    args = wall_scan.build_parser().parse_args(
        [
            "--model", str(model_path), "--configs", str(frame_path),
            "--pairs", "O-H:0.96:0.4:12",
            "--floors", '{"O-H": 0.8}',
            "--json", str(out_json), "--png", str(tmp_path / "scan.png"),
        ]
    )  # fmt: skip
    report = wall_scan.run(args)
    entry = report["pairs"]["O-H"]
    assert report["long_range"] is long_range
    assert len(entry["scan"]["total"]) == 12
    assert abs(entry["scan"]["bond"] - 0.96) < 1e-6
    assert entry["judgement"]["verdict"] in ("PASS", "FAIL")
    if long_range:
        s = np.asarray(entry["scan"]["sr"]) + np.asarray(entry["scan"]["lr"])
        assert np.allclose(s, entry["scan"]["total"], atol=1e-8)
    else:
        assert np.allclose(entry["scan"]["lr"], 0.0)
    assert entry["scaled_zbl"] is not None and entry["scaled_zbl"][-1] > 0
    assert json.loads(out_json.read_text())["verdict"] == report["verdict"]
    assert (tmp_path / "scan.png").stat().st_size > 0
