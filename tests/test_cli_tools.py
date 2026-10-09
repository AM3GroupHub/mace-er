"""The CLI tools: ``mace_lr_eval_configs`` (and MACE's ``mace_eval_configs``), ``mace_lr_diagnose``, ``mace_lr_headroom``."""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys

import ase.io
import numpy as np
import pytest
import torch

from mace_lr.cli import diagnose, eval_configs, headroom
from mace_lr.io import data_loader, load_model
from tests.model_utils import PME_LR, make_model, water_box, water_cluster

WATER20 = os.path.join(
    os.path.dirname(__file__), "..", "examples", "01-bulk", "water_20frames.xyz"
)


@pytest.fixture
def tiny_model_file(tmp_path):
    model = make_model(lr_arguments=PME_LR)
    path = tmp_path / "tiny.model"
    torch.save(model, path)
    return str(path)


@pytest.fixture
def frames_file(tmp_path):
    frames = [water_box(4, 6.0, 0), water_cluster(3, seed=1), water_box(3, 6.5, 2)]
    frames[1].info["total_charge"] = 1.0
    frames[2].info["total_charge"] = -1.0
    path = tmp_path / "frames.xyz"
    ase.io.write(path, frames)
    return str(path)


def _eval_args(model, configs, output, device, **overrides):
    args = dict(
        configs=configs,
        model=model,
        output=output,
        device=device,
        default_dtype="float64",
        batch_size=16,
        compute_stress=False,
        return_node_energies=True,
        info_prefix="MACE_",
        head=None,
        total_charge_key="total_charge",
        charges_key="REF_charges",
        long_range=None,
    )
    args.update(overrides)
    return argparse.Namespace(**args)


def test_eval_configs_writes_charges_and_the_energy_split(
    device, tmp_path, tiny_model_file, frames_file
):
    out = str(tmp_path / "out.xyz")
    eval_configs.run(_eval_args(tiny_model_file, frames_file, out, device))
    frames = ase.io.read(out, index=":")
    for atoms, expected_q in zip(frames, (0.0, 1.0, -1.0), strict=True):
        assert {
            "MACE_energy",
            "MACE_energy_long_range",
            "MACE_energy_short_range",
        } <= set(atoms.info)
        assert {"MACE_forces", "MACE_charges", "MACE_node_energies"} <= set(
            atoms.arrays
        )
        assert (
            abs(atoms.arrays["MACE_charges"].sum() - expected_q) <= 1e-7
        )  # extxyz text precision
        assert (
            abs(
                atoms.info["MACE_energy_long_range"]
                + atoms.info["MACE_energy_short_range"]
                - atoms.info["MACE_energy"]
            )
            <= 1e-10
        )
        assert (
            abs(atoms.arrays["MACE_node_energies"].sum() - atoms.info["MACE_energy"])
            <= 1e-6  # extxyz text precision
        )


def test_eval_configs_long_range_override(
    device, tmp_path, tiny_model_file, frames_file
):
    pme, ewald = str(tmp_path / "pme.xyz"), str(tmp_path / "ewald.xyz")
    eval_configs.run(_eval_args(tiny_model_file, frames_file, pme, device))
    eval_configs.run(
        _eval_args(
            tiny_model_file,
            frames_file,
            ewald,
            device,
            long_range='{"method": "ewald", "accuracy": 1e-8}',
        )
    )
    for a, b in zip(
        ase.io.read(pme, index=":"), ase.io.read(ewald, index=":"), strict=True
    ):
        assert abs(
            a.info["MACE_energy_long_range"] - b.info["MACE_energy_long_range"]
        ) <= 1e-4 * abs(b.info["MACE_energy_long_range"])


@pytest.mark.parametrize("tool", [eval_configs, diagnose], ids=["eval", "diagnose"])
@pytest.mark.parametrize(
    "saved_dtype,requested_dtype", [("float32", "float64"), ("float64", "float32")]
)
def test_cli_casts_model_to_requested_dtype(
    tmp_path, tool, saved_dtype, requested_dtype
):
    model = make_model(lr_arguments=PME_LR).to(getattr(torch, saved_dtype))
    path = tmp_path / "precision.model"
    torch.save(model, path)
    atoms = water_box()
    configs = tmp_path / "frame.xyz"
    ase.io.write(configs, atoms)
    args = _eval_args(
        str(path),
        str(configs),
        str(tmp_path / "out.xyz"),
        "cpu",
        default_dtype=requested_dtype,
        max_frames=1,
        check_mesh=False,
        json=None,
    )
    previous = torch.get_default_dtype()
    try:
        result = tool.run(args)
        model = model.to(getattr(torch, requested_dtype))
        batch = next(iter(data_loader(model, [atoms])))
        expected = model(batch.to_dict(), compute_force=False)["energy"].item()
        if tool is eval_configs:
            assert result[0].info["MACE_energy"] == pytest.approx(expected, rel=1e-6)
        else:
            assert result["frames"] == 1
    finally:
        torch.set_default_dtype(previous)


def test_load_model_logs_a_dtype_conversion(tmp_path, caplog):
    path = tmp_path / "f32.model"
    torch.save(make_model(lr_arguments=PME_LR).to(torch.float32), path)
    with caplog.at_level(logging.WARNING):
        load_model(path, device="cpu", dtype="float32")
        assert "converting" not in caplog.text
        model = load_model(path, device="cpu", dtype="float64")
    assert next(model.parameters()).dtype == torch.float64
    assert "torch.float32 model; converting it to float64" in caplog.text


def test_stock_mace_eval_configs_runs_at_zero_total_charge(
    device, tmp_path, tiny_model_file, frames_file
):
    from mace.cli import eval_configs as stock

    out = str(tmp_path / "stock.xyz")
    stock.run(
        argparse.Namespace(
            configs=frames_file,
            model=tiny_model_file,
            output=out,
            device=device,
            default_dtype="float64",
            batch_size=16,
            compute_stress=False,
            compute_bec=False,
            return_contributions=False,
            return_descriptors=False,
            descriptor_num_layers=-1,
            descriptor_aggregation_method=None,
            descriptor_invariants_only=True,
            return_node_energies=False,
            info_prefix="MACE_",
            head=None,
            enable_cueq=False,
        )
    )
    frames = ase.io.read(out, index=":")
    assert len(frames) == 3 and all("MACE_energy" in a.info for a in frames)


def test_diagnose_reports_and_checks_the_mesh(device, tmp_path, tiny_model_file):
    report = diagnose.run(
        argparse.Namespace(
            model=tiny_model_file,
            configs=WATER20,
            device=device,
            default_dtype="float64",
            batch_size=8,
            max_frames=4,
            head=None,
            total_charge_key="total_charge",
            check_mesh=True,
            json=str(tmp_path / "report.json"),
        )
    )
    assert report["frames"] == 4 and report["mesh_check"]["pass"]
    assert 0 < report["lr_share_total"] and report["lr_share_inter"] > 0
    assert set(report["charges_per_element"]) == {"H", "O"}
    assert report["sign_branch"].startswith(("conventional", "flipped"))
    assert (tmp_path / "report.json").exists()


def test_headroom_with_a_charge_map_and_with_a_model(device, tiny_model_file):
    by_map = headroom.run(
        argparse.Namespace(
            configs=WATER20,
            r_max=6.0,
            charges="O:-0.8,H:0.4",
            model=None,
            forces_key="REF_forces",
            alpha=0.5,
            max_frames=2,
            device=device,
        )
    )
    assert by_map["frames"] == 2 and 0.0 < by_map["headroom_share"] < 1.0
    # the answer is the exact Ewald total minus the inside-cutoff sum: independent of alpha
    other_alpha = headroom.run(
        argparse.Namespace(
            configs=WATER20,
            r_max=6.0,
            charges="O:-0.8,H:0.4",
            model=None,
            forces_key="REF_forces",
            alpha=0.35,
            max_frames=2,
            device=device,
        )
    )
    assert (
        abs(
            other_alpha["rms_force_beyond_cutoff_eV_A"]
            - by_map["rms_force_beyond_cutoff_eV_A"]
        )
        <= 1e-6 * by_map["rms_force_beyond_cutoff_eV_A"]
    )
    by_model = headroom.run(
        argparse.Namespace(
            configs=WATER20,
            r_max=6.0,
            charges=None,
            model=tiny_model_file,
            forces_key="REF_forces",
            alpha=0.5,
            max_frames=1,
            device=device,
        )
    )
    assert by_model["frames"] == 1 and np.isfinite(by_model["headroom_share"])


def test_console_scripts_exist():
    for name in (
        "mace_lr_run_train",
        "mace_lr_eval_configs",
        "mace_lr_diagnose",
        "mace_lr_headroom",
    ):
        exe = os.path.join(os.path.dirname(sys.executable), name)
        assert os.path.exists(exe), name
    result = subprocess.run(
        [sys.executable, "-m", "mace_lr.cli.diagnose", "--help"],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0 and "--check-mesh" in result.stdout
