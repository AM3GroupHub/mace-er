"""MACELR: the joint short-range + long-range model.

Tight gates use ``method: reference`` (pure torch, exactly consistent
energy/gradient); PME gates are looser (nvalchemiops culls B-spline weights in
the energy but not in the gradient path, docs/conventions.md).
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
import torch
from e3nn.util import jit
from mace.tools.scatter import scatter_sum

from mace_lr.model import MACELR
from tests.model_utils import (
    DT,
    PME_LR,
    REFERENCE_LR,
    fd_forces,
    fd_virials,
    make_model,
    make_short_range_model,
    rocksalt,
    strained,
    to_batch,
    water_box,
)

PY = sys.executable


def _graph_sums(x, batch, num_graphs):
    return scatter_sum(x, batch, dim=0, dim_size=num_graphs)


class TestDecomposition:
    def test_energy_is_short_plus_long_range_and_node_energy_folds_lr(self, device):
        """The energy split adds up, with E_lr folded into node_energy (a project decision)."""
        model = make_model(device=device)
        data = to_batch([water_box(4, 6.0, 0), water_box(3, 6.5, 1)], device=device)
        out = model(data, compute_force=False)
        assert (
            float(
                (out["energy"] - out["energy_short_range"] - out["energy_long_range"])
                .abs()
                .max()
            )
            <= 1e-12
        )
        assert torch.equal(out["lr_energy"], out["energy_long_range"])
        node_sum = _graph_sums(out["node_energy"], data["batch"], 2)
        assert float((node_sum - out["energy"].double()).abs().max()) <= 1e-11
        node_lr = _graph_sums(out["node_lr_energy"], data["batch"], 2)
        assert float((node_lr - out["lr_energy"]).abs().max()) <= 1e-12
        assert float(out["lr_energy"].abs().max()) > 1e-6, (
            "the long-range term is inert"
        )

    @pytest.mark.parametrize("use_last_readout_only", [False, True])
    def test_disabled_lr_reproduces_scale_shift_mace_bitwise(
        self, device, use_last_readout_only
    ):
        """With the term off for every head, MACELR == ScaleShiftMACE with the same weights."""
        lr = {
            "reciprocal": {"alpha": 0.5, "method": "reference"},
            "heads_enabled": {"Default": False},
        }
        model = make_model(
            lr_arguments=lr, device=device, use_last_readout_only=use_last_readout_only
        )
        plain = make_short_range_model(
            seed=1, device=device, use_last_readout_only=use_last_readout_only
        )
        result = plain.load_state_dict(model.state_dict(), strict=False)
        assert result.missing_keys == []
        unexpected = set(result.unexpected_keys)
        assert unexpected == {
            k for k in model.state_dict() if k.startswith("charge_readouts.")
        } | {"lr_alpha", "lr_q_prefactor", "lr_charge_envelope", "lr_covalent_radii"}
        data = to_batch([water_box(4, 6.0, 0), rocksalt()], device=device)
        ours = model(data, compute_force=True, compute_stress=True)
        theirs = plain(data, compute_force=True, compute_stress=True)
        assert float(ours["lr_energy"].abs().max()) == 0.0
        for key in ("energy", "forces", "stress", "node_energy"):
            assert float((ours[key] - theirs[key]).abs().max()) <= 1e-12, key


class TestDerivatives:
    @pytest.mark.parametrize(
        "lr,atol_max,atol_rms,local",
        [
            (REFERENCE_LR, 1e-6, 1e-7, False),
            (PME_LR, 1e-3, 1e-4, False),
            (REFERENCE_LR, 1e-6, 1e-7, True),
        ],
        ids=["reference", "pme", "local"],
    )
    def test_forces_match_finite_differences(
        self, device, lr, atol_max, atol_rms, local
    ):
        """Forces equal minus the finite-difference gradient of the energy."""
        model = make_model(lr_arguments=lr, device=device, local=local)
        data = to_batch([water_box(4, 6.0, 0), rocksalt(reps=1, a=3.0)], device=device)
        out = model(data, compute_force=True)
        atoms = [0, 1, 5, 11, 12, 15, 19]
        fd = fd_forces(model, data, atoms=atoms)
        diff = (out["forces"][atoms] - fd).abs()
        assert float(diff.max()) <= atol_max
        assert float(diff.pow(2).mean().sqrt()) <= atol_rms
        assert float(out["forces"].abs().max()) > 0.1

    @pytest.mark.parametrize(
        "lr,atol,local",
        [
            (REFERENCE_LR, 1e-7, False),
            (PME_LR, 1e-5, False),
            (REFERENCE_LR, 1e-7, True),
        ],
        ids=["reference", "pme", "local"],
    )
    def test_virials_and_stress_match_finite_difference_strain(
        self, device, lr, atol, local
    ):
        """Stress: nine signed components per graph, including the long-range virial."""
        model = make_model(lr_arguments=lr, device=device, local=local)
        data = to_batch([water_box(4, 6.0, 0), rocksalt(reps=1, a=3.0)], device=device)
        out = model(data, compute_force=True, compute_virials=True, compute_stress=True)
        fd = fd_virials(model, data)
        assert float((out["virials"] - fd).abs().max()) <= atol
        volume = torch.linalg.det(data["cell"].view(-1, 3, 3)).abs()
        assert float(
            (out["stress"] + fd / volume[:, None, None]).abs().max()
        ) <= atol / float(volume.min())

    def test_long_range_virial_is_not_zero_and_matches_fd(self, device):
        """Regression: the electrostatic term must see the strained positions AND cell.

        Upstream MACELES feeds GraphContext's unstrained tensors and gets exactly 0 here."""
        model = make_model(device=device)
        data = to_batch([water_box(4, 6.0, 0)], device=device)
        out = model(data, training=True, compute_force=False, compute_virials=True)
        (lr_virial,) = torch.autograd.grad(out["lr_energy"].sum(), out["displacement"])
        lr_virial = -lr_virial
        assert float(lr_virial.abs().max()) > 1e-4, (
            "zero long-range virial: the MACELES defect"
        )
        h = 1e-5
        fd = torch.zeros(3, 3, dtype=DT, device=device)
        for a in range(3):
            for b in range(3):
                eps = torch.zeros(3, 3, dtype=DT, device=device)
                eps[a, b] = h
                plus = model(
                    strained(data, 0, eps),
                    compute_force=False,
                    compute_displacement=True,
                )["lr_energy"][0]
                minus = model(
                    strained(data, 0, -eps),
                    compute_force=False,
                    compute_displacement=True,
                )["lr_energy"][0]
                fd[a, b] = -(plus - minus) / (2 * h)
        assert float((lr_virial[0] - fd).abs().max()) <= 1e-7

    @pytest.mark.parametrize(
        "lr,rel,abs_",
        [(REFERENCE_LR, 1e-4, 1e-8), (PME_LR, 1e-3, 1e-8)],
        ids=["reference", "pme"],
    )
    def test_force_loss_double_backward_to_charge_head(self, device, lr, rel, abs_):
        """The force-loss gradient d(sum |F - F_ref|^2)/d theta_charge against finite differences in theta."""
        model = make_model(lr_arguments=lr, device=device)
        data = to_batch([water_box(4, 6.0, 0), water_box(3, 6.5, 1)], device=device)
        torch.manual_seed(1)
        target = torch.randn(data["positions"].shape, dtype=DT, device=device)

        def loss(create_graph):
            out = model(data, training=create_graph, compute_force=True)
            return ((out["forces"] - target) ** 2).sum()

        params = list(model.charge_readouts.parameters())
        model.train()
        grads = torch.autograd.grad(loss(True), params)
        model.eval()
        h = 1e-4
        for p, g in zip(params, grads, strict=True):
            flat = p.data.view(-1)
            for idx in (0, flat.numel() // 2, flat.numel() - 1):
                old = flat[idx].item()
                flat[idx] = old + h
                plus = loss(False).item()
                flat[idx] = old - h
                minus = loss(False).item()
                flat[idx] = old
                numeric = (plus - minus) / (2 * h)
                analytic = g.view(-1)[idx].item()
                assert abs(analytic - numeric) <= abs_ + rel * abs(numeric), (
                    analytic,
                    numeric,
                )

    def test_zero_prefactor_freezes_the_head(self, device):
        """Negative control: with charge_scale forced to 0 (test-only) the head gets no gradient."""
        model = make_model(device=device)
        with torch.no_grad():
            model.lr_q_prefactor.zero_()
        data = to_batch([water_box(4, 6.0, 0)], device=device)
        model.train()
        out = model(data, training=True, compute_force=True)
        loss = (out["forces"] ** 2).sum() + out["energy"].sum()
        grads = torch.autograd.grad(
            loss, list(model.charge_readouts.parameters()), allow_unused=True
        )
        assert all(g is None or float(g.abs().max()) == 0.0 for g in grads)


class TestCharges:
    def test_total_charge_is_respected_exactly(self, device):
        model = make_model(device=device)
        frames = [
            water_box(4, 6.0, 0, total_charge=0.0),
            water_box(3, 6.5, 1, total_charge=1.0),
            water_box(3, 7.0, 2, total_charge=-2.0),
        ]
        data = to_batch(frames, device=device)
        out = model(data, compute_force=False)
        sums = _graph_sums(out["charges"], data["batch"], 3)
        assert torch.allclose(
            sums, torch.tensor([0.0, 1.0, -2.0], dtype=DT, device=device), atol=1e-12
        )
        raw = _graph_sums(out["charges_raw"], data["batch"], 3)
        assert float((raw - sums).abs().max()) > 1e-6
        # the total charge is read from the data, so a missing key means neutral
        data.pop("total_charge")
        assert torch.allclose(
            _graph_sums(model(data, compute_force=False)["charges"], data["batch"], 3),
            torch.zeros(3, dtype=DT, device=device),
            atol=1e-12,
        )

    @pytest.mark.parametrize(
        "lr,trans_tol,local,layers",
        [
            (REFERENCE_LR, 1e-10, False, 2),
            (PME_LR, 1e-4, False, 2),
            (REFERENCE_LR, 1e-10, True, 2),
            (REFERENCE_LR, 1e-10, True, 3),
        ],
        ids=["reference", "pme", "local2", "local3"],
    )
    def test_invariances(self, device, lr, trans_tol, local, layers):
        """Rotation, permutation, periodic image shift exact; generic translation
        exact for the reference method, at the mesh discretisation level for PME.
        Also for two and three local layers (the angular projections are scalars)."""
        model = make_model(
            lr_arguments=lr, device=device, local=local, num_interactions=layers
        )
        atoms = water_box(4, 6.0, 0)
        base = model(
            to_batch([atoms], device=device), compute_force=True, compute_stress=True
        )
        # rotation
        theta = 0.6
        R = np.array(
            [
                [np.cos(theta), -np.sin(theta), 0.0],
                [np.sin(theta), np.cos(theta), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        rotated = atoms.copy()
        rotated.set_positions(atoms.get_positions() @ R.T)
        rotated.set_cell(atoms.get_cell()[:] @ R.T)
        rot = model(
            to_batch([rotated], device=device), compute_force=True, compute_stress=True
        )
        Rt = torch.tensor(R, dtype=DT, device=device)
        assert float((rot["charges"] - base["charges"]).abs().max()) <= 1e-10
        assert abs(float(rot["energy"] - base["energy"])) <= 1e-10
        assert float((rot["forces"] - base["forces"] @ Rt.T).abs().max()) <= 1e-9
        assert (
            float((rot["stress"][0] - Rt @ base["stress"][0] @ Rt.T).abs().max())
            <= 1e-8
        )
        # permutation
        perm = np.random.default_rng(0).permutation(len(atoms))
        permuted = atoms[perm]
        per = model(to_batch([permuted], device=device), compute_force=False)
        assert (
            float(
                (per["charges"] - base["charges"][torch.as_tensor(perm, device=device)])
                .abs()
                .max()
            )
            <= 1e-10
        )
        # periodic image shift of one atom
        shifted = atoms.copy()
        pos = shifted.get_positions()
        pos[3] += atoms.get_cell()[0]
        shifted.set_positions(pos)
        img = model(to_batch([shifted], device=device), compute_force=False)
        assert float((img["charges"] - base["charges"]).abs().max()) <= 1e-10
        assert abs(float(img["energy"] - base["energy"])) <= 1e-10
        # generic translation
        moved = atoms.copy()
        moved.translate([0.37, -1.21, 2.9])
        mv = model(to_batch([moved], device=device), compute_force=False)
        assert float((mv["charges"] - base["charges"]).abs().max()) <= 1e-10
        assert abs(float(mv["energy"] - base["energy"])) <= trans_tol * abs(
            float(base["energy"])
        )

    @pytest.mark.parametrize("lr", [REFERENCE_LR, PME_LR], ids=["reference", "pme"])
    def test_batched_equals_single(self, device, lr):
        model = make_model(lr_arguments=lr, device=device)
        frames = [water_box(4, 6.0, 0), water_box(3, 6.5, 1), rocksalt(reps=1, a=3.0)]
        batched = model(to_batch(frames, device=device), compute_force=True)
        start = 0
        for g, atoms in enumerate(frames):
            single = model(to_batch([atoms], device=device), compute_force=True)
            n = len(atoms)
            assert abs(float(batched["energy"][g] - single["energy"][0])) <= 1e-10
            assert (
                float(
                    (batched["forces"][start : start + n] - single["forces"])
                    .abs()
                    .max()
                )
                <= 1e-10
            )
            assert (
                float(
                    (batched["charges"][start : start + n] - single["charges"])
                    .abs()
                    .max()
                )
                <= 1e-10
            )
            start += n


class TestHeads:
    def test_lr_only_for_one_head(self, device):
        """E_lr is exactly zero for the disabled head and its graphs give the charge head no gradient."""
        lr = {
            "reciprocal": {"alpha": 0.5, "method": "reference"},
            "heads_enabled": {"pt_head": False, "Default": True},
        }
        heads = ("pt_head", "Default")
        model = make_model(lr_arguments=lr, heads=heads, device=device)
        assert model.lr_head_enabled.tolist() == [False, True]
        data = to_batch(
            [water_box(4, 6.0, 0), water_box(3, 6.5, 1)],
            heads=heads,
            head_names=["pt_head", "Default"],
            device=device,
        )
        model.train()
        out = model(data, training=True, compute_force=True)
        assert (
            float(out["lr_energy"][0]) == 0.0
            and float(out["lr_energy"][1].abs()) > 1e-8
        )
        assert float(out["node_lr_energy"][data["batch"] == 0].abs().max()) == 0.0
        loss_b = (out["forces"][data["batch"] == 0] ** 2).sum() + out["energy"][0]
        grads = torch.autograd.grad(
            loss_b, list(model.charge_readouts.parameters()), allow_unused=True
        )
        assert all(g is None or float(g.abs().max()) == 0.0 for g in grads)

    def test_pt_head_is_disabled_by_default(self, device):
        model = make_model(heads=("pt_head", "Default"), device=device)
        assert model.lr_head_enabled.tolist() == [False, True]


class TestConfigurationAndSerialisation:
    def test_jit_compile_is_refused_cleanly(self, device):
        model = make_model(device=device)
        with pytest.raises(NotImplementedError):
            jit.compile(model)

    def test_pickle_loads_in_a_fresh_interpreter(self, device, tmp_path):
        """The pickle alone triggers `import mace_lr` (and install_core)."""
        model = make_model(device=device)
        data = to_batch([water_box(3, 6.0, 0)], device=device)
        energy = float(model(data, compute_force=False)["energy"].sum())
        path = tmp_path / "model.pt"
        torch.save(model.cpu(), path)
        code = (
            "import mace, torch, sys\n"
            f"m = torch.load({str(path)!r}, weights_only=False, map_location='cpu')\n"
            "assert 'mace_lr' in sys.modules and type(m).__name__ == 'MACELR'\n"
            "import mace_lr.register as r; assert r._ORIGINALS.get('core_installed')\n"
            "from tests.model_utils import to_batch, water_box\n"
            "torch.set_default_dtype(torch.float64)\n"
            "out = m(to_batch([water_box(3, 6.0, 0)]), compute_force=False)\n"
            "print(repr(float(out['energy'].sum())))\n"
        )
        result = subprocess.run(
            [PY, "-c", code],
            capture_output=True,
            text=True,
            timeout=900,
            cwd=os.getcwd(),
        )
        assert result.returncode == 0, result.stderr[-3000:]
        assert abs(float(result.stdout.strip().splitlines()[-1]) - energy) <= 1e-10

    def test_set_long_range_swaps_runtime_settings_but_not_alpha(self, device):
        model = make_model(device=device)
        data = to_batch([water_box(4, 6.0, 0)], device=device)
        e_ref = float(model(data, compute_force=False)["energy"].sum())
        model.set_long_range(method="pme", mesh_dimensions=[24, 24, 24])
        assert model.lr_settings.reciprocal["method"] == "pme"
        e_pme = float(model(data, compute_force=False)["energy"].sum())
        assert abs(e_pme - e_ref) <= 1e-5 * abs(e_ref)
        model.set_long_range(method="reference", accuracy=1e-9)
        assert (
            abs(float(model(data, compute_force=False)["energy"].sum()) - e_ref)
            <= 1e-12
        )
        with pytest.raises(ValueError, match="alpha is fixed"):
            model.set_long_range(alpha=0.4)
        with pytest.raises(ValueError, match="charge_scale"):
            model.set_long_range(charge_scale=0.2)
        with pytest.raises(ValueError, match="never learn"):
            make_model(
                lr_arguments={
                    "charge_net": {"charge_scale": 0.0},
                    "reciprocal": {"alpha": 0.5, "method": "reference"},
                },
                device=device,
            )

    def test_state_dict_with_another_alpha_is_refused_on_load(self, device):
        """Restart negative test: a changed alpha cannot slip in through --restart_latest."""
        model = make_model(device=device)
        other = make_model(
            lr_arguments={"reciprocal": {"alpha": 0.6, "method": "reference"}},
            device=device,
        )
        with pytest.raises(ValueError, match="lr_alpha"):
            model.load_state_dict(other.state_dict())
        other_scale = make_model(
            lr_arguments={
                "charge_net": {"charge_scale": 0.01},
                "reciprocal": {"alpha": 0.5, "method": "reference"},
            },
            device=device,
        )
        with pytest.raises(ValueError, match="lr_q_prefactor"):
            model.load_state_dict(other_scale.state_dict())
        model.load_state_dict(
            make_model(seed=3, device=device).state_dict()
        )  # same alpha: fine

    def test_unsupported_paths_raise(self, device):
        model = make_model(device=device)
        data = to_batch([water_box(3, 6.0, 0)], device=device)
        with pytest.raises(RuntimeError, match="ML-IAP"):
            model(data, lammps_mliap=True)
        with pytest.raises(NotImplementedError, match="compute_hessian"):
            model(data, compute_hessian=True, compute_stress=True)
        with pytest.raises(NotImplementedError, match="compute_atomic_stresses"):
            model(data, compute_atomic_stresses=True)

    def test_alpha_auto_and_safety_against_r_max(self, device):
        model = make_model(
            lr_arguments={"reciprocal": {"alpha": "auto", "method": "reference"}},
            device=device,
        )
        assert model.lr_settings.alpha == pytest.approx(
            0.6
        )  # r_max 4 -> round(2.4 / 4, 2)
        with pytest.raises(ValueError, match="cannot represent"):
            make_model(
                lr_arguments={"reciprocal": {"alpha": 0.3, "method": "reference"}},
                device=device,
            )  # erfc(1.2) = 9e-2

    def test_class_is_a_scale_shift_mace(self):
        model = make_model()
        from mace.modules import ScaleShiftMACE

        assert isinstance(model, ScaleShiftMACE) and isinstance(model, MACELR)
        assert (
            list(model.long_range_energy.parameters()) == []
            and list(model.long_range_energy.buffers()) == []
        )
