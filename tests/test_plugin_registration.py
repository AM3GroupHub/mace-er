"""Registration without a plugin API."""

from __future__ import annotations

import argparse
import copy
import importlib
import os
import subprocess
import sys

import mace.cli.run_train as run_train
import mace.tools.model_script_utils as model_script_utils
import mace.tools.scripts_utils as scripts_utils
import numpy as np
import pytest
import torch
from mace import modules
from mace.tools.scripts_utils import (
    extract_model,
    remove_pt_head,
)

import mace_lr.register as register
from mace_lr.io import load_model
from mace_lr.metrics import LongRangeMACELoss
from mace_lr.model import MACELR, LocalResidualInteractionBlock
from tests.model_utils import (
    PME_LR,
    base_config,
    make_model,
    make_short_range_model,
    rocksalt,
    to_batch,
    water_box,
)
from tests.paths import PY


def _to_numpy(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def _train_args(**overrides):
    args = argparse.Namespace(
        lr=0.01,
        weight_decay=5e-7,
        amsgrad=True,
        beta=0.9,
        lr_params_factors="{}",
        freeze=None,
    )
    for k, v in overrides.items():
        setattr(args, k, v)
    return args


class TestInstallation:
    def test_core_patches_are_installed_at_import_and_idempotent(self):
        assert (
            scripts_utils.extract_config_mace_model
            is register.extract_config_mace_model
        )
        assert (
            model_script_utils.extract_config_mace_model
            is register.extract_config_mace_model
        )
        assert model_script_utils._build_model is register._build_model
        assert scripts_utils.get_params_options is register.get_params_options
        originals = dict(register._ORIGINALS)
        register.install_core()
        register.install_core()
        assert register._ORIGINALS["_build_model"] is originals["_build_model"]

    def test_install_cli_rebinds_run_train_and_macel_loss(self):
        """The names run_train imported with `from ... import` point at our wrappers."""
        register.install_cli()
        register.install_cli()
        assert run_train.extract_config_mace_model is register.extract_config_mace_model
        assert run_train.get_params_options is register.get_params_options
        assert sys.modules["mace.tools.train"].MACELoss is LongRangeMACELoss
        import mace.cli.convert_e3nn_cueq as conv

        assert conv.extract_config_mace_model is register.extract_config_mace_model

    def test_install_core_is_light(self):
        """import mace_lr must not drag in mace.cli.run_train (the convert CLIs,
        visualise_train, torch_ema ...). matplotlib is NOT checked: `import mace.tools`
        itself imports it (via finetuning_utils) before anything of ours runs."""
        code = (
            "import mace_lr, sys\n"
            "assert 'mace.cli.run_train' not in sys.modules, 'run_train imported'\n"
            "import mace_lr.register as r; assert r._ORIGINALS['core_installed'] and not r._ORIGINALS.get('cli_installed')\n"
            "print('ok')\n"
        )
        result = subprocess.run(
            [PY, "-c", code],
            capture_output=True,
            text=True,
            timeout=600,
            cwd=os.getcwd(),
        )
        assert result.returncode == 0, result.stderr[-2000:]

    def test_no_patch_env_var_skips_registration(self):
        code = "import mace_lr, mace.tools.scripts_utils as s, mace_lr.register as r; assert s.extract_config_mace_model is not r.extract_config_mace_model; print('ok')"
        env = dict(os.environ, MACE_LR_NO_PATCH="1")
        result = subprocess.run(
            [PY, "-c", code],
            capture_output=True,
            text=True,
            timeout=600,
            env=env,
            cwd=os.getcwd(),
        )
        assert result.returncode == 0, result.stderr[-2000:]

    def test_extend_arg_parser_and_alias(self):
        from mace.tools.arg_parser import build_default_arg_parser

        parser = register.extend_arg_parser(build_default_arg_parser())
        register.extend_arg_parser(parser)  # idempotent
        args = parser.parse_args(
            [
                "--name",
                "x",
                "--model",
                "MACELR",
                "--lr_arguments",
                '{"reciprocal": {"alpha": 0.4}}',
                "--train_file",
                "x.xyz",
            ]
        )
        assert args.model == "MACELR"
        local = parser.parse_args(
            ["--name", "x", "--train_file", "x.xyz", "--interaction",
             "LocalResidualInteractionBlock"]
        )  # fmt: skip
        assert local.interaction == "LocalResidualInteractionBlock"
        assert (
            modules.interaction_classes["LocalResidualInteractionBlock"]
            is LocalResidualInteractionBlock
        )
        with pytest.raises(SystemExit):  # the first layer must stay a MACE block
            parser.parse_args(
                ["--name", "x", "--train_file", "x.xyz", "--interaction_first",
                 "LocalResidualInteractionBlock"]
            )  # fmt: skip
        args.lr_arguments = register.read_lr_arguments(args.lr_arguments)
        assert args.lr_arguments == {"reciprocal": {"alpha": 0.4}}
        args = register.alias_model_args(args)
        assert (
            args.model == "MACELES"
            and args.model_requested == "MACELR"
            and args.les_arguments is None
        )
        with pytest.raises(FileNotFoundError):
            register.read_lr_arguments("no_such_file.yaml")

    def test_config_yaml_nests_the_long_range_block(self, tmp_path):
        """One --config YAML holds every flag; the long_range block nests under
        lr_arguments (configargparse hands the mapping over as its Python repr)
        and the command line overrides the file."""
        from mace.tools.arg_parser import build_default_arg_parser

        config = tmp_path / "train.yaml"
        config.write_text(
            "name: x\n"
            "model: MACELR\n"
            "train_file: x.xyz\n"
            "r_max: 5.0\n"
            "train_charge_head_only: true\n"
            "lr_arguments:\n"
            "  charge_net: {type: mlp, neuron: [64], charge_scale: 0.1}\n"
            "  reciprocal:\n"
            "    alpha: 0.4\n"
            "    mesh_dimensions: [10, 10, 10]\n"
            "    slab_correction: false\n"
        )
        parser = register.extend_arg_parser(build_default_arg_parser())
        args = parser.parse_args(["--config", str(config), "--r_max", "6.0"])
        assert register.read_lr_arguments(args.lr_arguments) == {
            "charge_net": {"type": "mlp", "neuron": [64], "charge_scale": 0.1},
            "reciprocal": {
                "alpha": 0.4,
                "mesh_dimensions": [10, 10, 10],
                "slab_correction": False,
            },
        }
        assert args.model == "MACELR" and args.train_charge_head_only
        assert args.r_max == 6.0
        with pytest.raises(ValueError, match="neither valid JSON"):
            register.read_lr_arguments("{'reciprocal': ")


class TestOptimizerGroups:
    def test_charge_readouts_group_is_last_and_coverage_is_exact(self, device):
        model = make_model(device=device)
        options = scripts_utils.get_params_options(_train_args(), model)
        names = [g["name"] for g in options["params"]]
        assert names[-1] == "charge_readouts"
        ids = [id(p) for g in options["params"] for p in g["params"]]
        assert sorted(ids) == sorted(id(p) for p in model.parameters())
        assert len(ids) == len(set(ids))
        # a smaller learning-rate factor for the head is honoured
        options = scripts_utils.get_params_options(
            _train_args(lr_params_factors='{"charge_readouts_lr_factor": 0.1}'), model
        )
        assert options["params"][-1]["lr"] == pytest.approx(0.001)
        # stock models are untouched
        plain = make_short_range_model(device=device)
        assert [
            g["name"]
            for g in scripts_utils.get_params_options(_train_args(), plain)["params"]
        ][-1] == "readouts"

    def test_one_optimizer_step_moves_the_charge_head(self, device):
        model = make_model(device=device)
        options = scripts_utils.get_params_options(_train_args(), model)
        optimizer = torch.optim.Adam(**options)
        before = [p.detach().clone() for p in model.charge_readouts.parameters()]
        data = to_batch([water_box(4, 6.0, 0)], device=device)
        model.train()
        out = model(data, training=True, compute_force=True)
        loss = out["energy"].sum() + (out["forces"] ** 2).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        moved = [
            float((p.detach() - b).abs().max())
            for p, b in zip(model.charge_readouts.parameters(), before, strict=True)
        ]
        assert max(moved) > 0.0

    @pytest.mark.parametrize("frozen", [False, True])
    def test_train_charge_head_only_freezes_everything_else(self, device, frozen):
        """One optimizer group, the charge head; no other parameter moves."""
        model = make_model(device=device)
        if frozen:
            model.requires_grad_(False)  # load_model returns an inference model
        options = scripts_utils.get_params_options(
            _train_args(train_charge_head_only=True), model
        )
        assert [g["name"] for g in options["params"]] == ["charge_readouts"]
        head = {id(p) for p in model.charge_readouts.parameters()}
        for name, p in model.named_parameters():
            assert p.requires_grad == (id(p) in head), name
        optimizer = torch.optim.Adam(**options)
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        data = to_batch([water_box(4, 6.0, 0)], device=device)
        model.train()
        out = model(data, training=True, compute_force=True)
        loss = out["energy"].sum() + (out["forces"] ** 2).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        moved = {
            n: float((p.detach() - before[n]).abs().max())
            for n, p in model.named_parameters()
        }
        assert (
            max(v for n, v in moved.items() if n.startswith("charge_readouts.")) > 0.0
        )
        assert all(
            v == 0.0 for n, v in moved.items() if not n.startswith("charge_readouts.")
        )
        with pytest.raises(ValueError, match="charge head"):
            scripts_utils.get_params_options(
                _train_args(train_charge_head_only=True),
                make_short_range_model(device=device),
            )


class TestSerialisation:
    @pytest.mark.parametrize("local", [False, True], ids=["stock", "local"])
    def test_extract_config_round_trip(self, device, local):
        """Round trips: torch.save/load, extract_config_mace_model + load_state_dict, extract_model."""
        model = make_model(device=device, local=local)
        data = to_batch([water_box(4, 6.0, 0), rocksalt(reps=1, a=3.0)], device=device)
        out = model(data, compute_force=True, compute_stress=True)
        config = scripts_utils.extract_config_mace_model(model)
        assert "error" not in config and config["lr_arguments"] == model.lr_arguments
        if local:
            assert config["interaction_cls"] is LocalResidualInteractionBlock
            assert config["interaction_cls_first"] is not LocalResidualInteractionBlock
        rebuilt = MACELR(**config).to(device)
        assert (
            isinstance(rebuilt.interactions[1], LocalResidualInteractionBlock) == local
        )
        rebuilt.load_state_dict(model.state_dict())
        again = rebuilt(data, compute_force=True, compute_stress=True)
        for key in ("energy", "forces", "stress", "charges"):
            assert float((again[key] - out[key]).abs().max()) <= 1e-12, key
        copied = extract_model(model, map_location=device)
        assert (
            float(
                (copied(data, compute_force=False)["energy"] - out["energy"])
                .abs()
                .max()
            )
            <= 1e-12
        )

    def test_a_model_saved_by_an_older_version_loads(self, device, tmp_path):
        """Attributes added since a model was saved take their defaults on load.

        The pickle lacks what older versions did not have: ``charge_filter``,
        ``charge_head_map``, ``mesh_follow_cell``, ``lr_charge_head_index`` and
        the charge-filter override.
        """
        model = make_model(lr_arguments=PME_LR, device=device)
        data = to_batch([water_box(4, 6.0, 0), rocksalt(reps=1, a=3.0)], device=device)
        out = model(data, compute_force=True, compute_stress=True)
        arguments = model.lr_arguments
        del model.lr_settings.charge_filter, model.lr_settings.charge_head_map
        del model.long_range_energy.mesh_follow_cell
        del model.lr_charge_head_index, model._charge_filter_override
        torch.save(model, tmp_path / "old.model")
        # e3nn as saved: the state dict below goes into a model built from the config
        old = load_model(tmp_path / "old.model", device=device, enable_cueq=False)
        assert old.long_range_energy.mesh_follow_cell is False
        assert old.lr_settings.charge_head_map == {}
        assert old.lr_settings.charge_filter is None
        assert old.lr_arguments == arguments
        again = old(data, compute_force=True, compute_stress=True)
        for key in ("energy", "forces", "stress", "charges"):
            assert float((again[key] - out[key]).abs().max()) <= 1e-12, key
        # What the MD engine and a cuEquivariance rebuild read.
        term = old.long_range_energy_for(np.eye(3) * 6.0, (True, True, True))
        assert term.alpha == old.lr_settings.alpha
        rebuilt = MACELR(**scripts_utils.extract_config_mace_model(old)).to(device)
        rebuilt.load_state_dict(old.state_dict())
        energy = rebuilt(data, compute_force=False)["energy"]
        assert float((energy - out["energy"]).abs().max()) <= 1e-12

    def test_names_saved_models_reference_still_import(self):
        """``torch.save`` pickles these by module path; renaming one breaks saved models."""
        for ref in (
            "mace_lr.argcheck.ChargeNetSettings",
            "mace_lr.argcheck.LongRangeSettings",
            "mace_lr.fitting.charge.ChargeReadouts",
            "mace_lr.lr.term.IsolatedLongRangeEnergy",
            "mace_lr.lr.term.LongRangeEnergy",
            "mace_lr.model.local_block.LocalResidualInteractionBlock",
            "mace_lr.model.lr_model.MACELR",
            "mace_lr.model.lr_model._check_lr_buffers",
        ):
            module, name = ref.rsplit(".", 1)
            assert hasattr(importlib.import_module(module), name), ref

    def test_vendored_extract_config_matches_the_original_on_a_stock_model(
        self, device
    ):
        plain = make_short_range_model(device=device)
        ours = register.extract_config_mace_model(plain)
        theirs = register._ORIGINALS["extract_config_mace_model"](plain)
        assert set(ours) == set(theirs)
        for key in theirs:
            a, b = ours[key], theirs[key]
            if isinstance(a, (np.ndarray, torch.Tensor)):
                assert np.array_equal(_to_numpy(a), _to_numpy(b)), key
            else:
                assert a == b, key

    @pytest.mark.parametrize(
        "charge_net",
        [{"type": "copy_readouts"}, {"type": "mlp", "neuron": [16]}],
        ids=["copy_readouts", "mlp"],
    )
    @pytest.mark.parametrize("local", [False, True], ids=["stock", "local"])
    def test_remove_pt_head_round_trip(self, device, charge_net, local):
        """A two-head MACELR reduces to a single-head MACELR with identical outputs."""
        heads = ("pt_head", "Default")
        lr = {
            "charge_net": charge_net,
            "reciprocal": {"alpha": 0.5, "method": "reference"},
            "heads_enabled": {"pt_head": False},
        }
        model = make_model(lr_arguments=lr, heads=heads, device=device, local=local)
        frames = [water_box(4, 6.0, 0), rocksalt(reps=1, a=3.0)]
        data_two = to_batch(
            frames, heads=heads, head_names=["Default", "Default"], device=device
        )
        out = model(data_two, compute_force=True)
        with pytest.warns(UserWarning, match="does not have"):
            single = remove_pt_head(model, "Default").to(device)  # MACE rebuilds on CPU
        assert isinstance(single, MACELR) and single.heads == ["Default"]
        assert single.lr_head_enabled.tolist() == [True]
        data_one = to_batch(frames, heads=("Default",), device=device)
        out1 = single(data_one, compute_force=True)
        assert float((out1["energy"] - out["energy"]).abs().max()) <= 1e-10
        assert float((out1["forces"] - out["forces"]).abs().max()) <= 1e-10
        assert float((out1["charges"] - out["charges"]).abs().max()) <= 1e-10

    def test_build_model_returns_macelr_only_with_lr_arguments(self, device):
        """The alias route through configure_model's MACELES branch, and delegation without it."""
        cfg = base_config()
        model_config = {
            k: cfg[k]
            for k in (
                "r_max",
                "num_bessel",
                "num_polynomial_cutoff",
                "max_ell",
                "interaction_cls",
                "num_interactions",
                "num_elements",
                "hidden_irreps",
                "atomic_energies",
                "avg_num_neighbors",
                "atomic_numbers",
            )
        }
        model_config.update(
            edge_irreps=None,
            apply_cutoff=True,
            use_reduced_cg=True,
            use_so3=False,
            cueq_config=None,
        )
        args = argparse.Namespace(
            model="MACELES",
            lr_arguments={"reciprocal": {"alpha": 0.5, "method": "reference"}},
            mean=[1.5],
            std=[2.0],
            pair_repulsion=False,
            distance_transform="None",
            correlation=3,
            gate="silu",
            interaction_first="RealAgnosticResidualInteractionBlock",
            MLP_irreps="16x0e",
            radial_MLP="[32, 32, 32]",
            radial_type="bessel",
            embedding_specs=None,
            use_embedding_readout=False,
            use_last_readout_only=False,
            use_agnostic_product=False,
            r_max=4.0,
        )
        model = model_script_utils._build_model(args, model_config, None, ["Default"])
        assert isinstance(model, MACELR)
        assert float(model.scale_shift.shift) == pytest.approx(
            1.5
        )  # sr_shift: mean (ScaleShiftMACE semantics)
        args.lr_arguments = {
            "reciprocal": {"alpha": 0.5, "method": "reference"},
            "sr_shift": "zero",
        }
        assert (
            float(
                model_script_utils._build_model(
                    args, model_config, None, ["Default"]
                ).scale_shift.shift
            )
            == 0.0
        )
        args.model, args.lr_arguments = "ScaleShiftMACE", None
        assert (
            type(model_script_utils._build_model(args, model_config, None, ["Default"]))
            is modules.ScaleShiftMACE
        )

    def test_build_model_foundation_path_merges_lr_arguments(self, device):
        """A MACELR used as --foundation_model: its lr_arguments are popped, alpha must agree."""
        foundation = make_model(device="cpu")
        config = scripts_utils.extract_config_mace_model(foundation)
        assert "lr_arguments" in config
        args = argparse.Namespace(
            model="FoundationMACELES",
            lr_arguments={
                "reciprocal": {
                    "alpha": 0.5,
                    "method": "pme",
                    "mesh_dimensions": [16, 16, 16],
                }
            },
            mean=[0.7],
        )
        model = model_script_utils._build_model(
            args, None, copy.deepcopy(config), ["Default"]
        )
        assert (
            isinstance(model, MACELR)
            and model.lr_settings.reciprocal["method"] == "pme"
        )
        assert float(model.scale_shift.shift) == pytest.approx(0.7)
        args.lr_arguments = {
            "reciprocal": {"alpha": 0.55, "method": "reference"}
        }  # safe for r_max 4, but different
        with pytest.raises(ValueError, match="alpha cannot change"):
            model_script_utils._build_model(
                args, None, copy.deepcopy(config), ["Default"]
            )


class TestMetrics:
    def test_long_range_metrics_are_reported(self, device):
        from mace.modules.loss import WeightedEnergyForcesLoss

        model = make_model(device=device)
        metric = LongRangeMACELoss(
            loss_fn=WeightedEnergyForcesLoss(energy_weight=1.0, forces_weight=1.0)
        ).to(device)
        from mace.data import AtomicData, KeySpecification, config_from_atoms
        from mace.tools import torch_geometric

        from tests.model_utils import Z_TABLE

        configs = [
            config_from_atoms(a, key_specification=KeySpecification.from_defaults())
            for a in (water_box(3, 6.0, 0), water_box(4, 6.5, 1))
        ]
        ds = [
            AtomicData.from_config(c, z_table=Z_TABLE, cutoff=4.0, heads=["Default"])
            for c in configs
        ]
        batch = next(
            iter(
                torch_geometric.dataloader.DataLoader(
                    dataset=ds, batch_size=2, shuffle=False
                )
            )
        ).to(device)
        out = model(batch.to_dict(), compute_force=True)
        metric.update(batch, out)
        _, aux = metric.compute()
        assert {"lr_share_inter", "mean_abs_q", "max_abs_q"} <= set(aux)
        assert aux["max_abs_q"] >= aux["mean_abs_q"] > 0.0
