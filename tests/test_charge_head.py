"""The charge head: latent charges from node features, projected to the total charge."""

from __future__ import annotations

import os

import ase.io
import numpy as np
import pytest
import torch
from mace.modules.blocks import LinearReadoutBlock, NonLinearReadoutBlock

from mace_lr.fitting.charge import ChargeReadouts, project_to_total_charge
from tests.model_utils import DT, make_model, to_batch, water_box

# deepmd-lr's water frames (experiments/water/H2O_BEC.xyz in that repository); the test
# that needs them is skipped unless this variable points to the file.
DEEPMD_LR_WATER = os.environ.get("MACE_LR_DEEPMD_WATER", "")


class TestProjection:
    def test_projection_is_exact_and_uniform(self, device):
        q = torch.randn(10, dtype=DT, device=device)
        batch = torch.tensor([0] * 4 + [1] * 6, device=device)
        total = torch.tensor([1.0, -2.0], dtype=DT, device=device)
        projected = project_to_total_charge(q, batch, total, 2)
        assert abs(float(projected[:4].sum()) - 1.0) <= 1e-12
        assert abs(float(projected[4:].sum()) + 2.0) <= 1e-12
        shift = projected - q
        assert (
            float((shift[:4] - shift[0]).abs().max()) <= 1e-14
        )  # a uniform shift per graph

    def test_projection_is_differentiable_and_permutation_equivariant(self, device):
        q = torch.randn(7, dtype=DT, device=device, requires_grad=True)
        batch = torch.zeros(7, dtype=torch.long, device=device)
        total = torch.zeros(1, dtype=DT, device=device)
        assert torch.autograd.gradcheck(
            lambda x: project_to_total_charge(x, batch, total, 1), (q,)
        )
        perm = torch.randperm(7, device=device)
        assert torch.allclose(
            project_to_total_charge(q[perm], batch, total, 1),
            project_to_total_charge(q, batch, total, 1)[perm],
        )


class TestChargeReadouts:
    def test_copy_readouts_mirror_the_energy_readouts(self, device):
        model = make_model(device=device)
        assert isinstance(model.charge_readouts, ChargeReadouts)
        assert len(model.charge_readouts) == len(model.readouts)
        energy_keys = {k: v.shape for k, v in model.readouts.state_dict().items()}
        charge_keys = {
            k: v.shape for k, v in model.charge_readouts.state_dict().items()
        }
        assert energy_keys == charge_keys
        assert isinstance(model.charge_readouts[0], LinearReadoutBlock)
        assert isinstance(model.charge_readouts[-1], NonLinearReadoutBlock)
        # fresh weights, not shared with the energy readouts
        for (_, a), (_, b) in zip(
            model.readouts.named_parameters(),
            model.charge_readouts.named_parameters(),
            strict=True,
        ):
            assert a.data_ptr() != b.data_ptr()

    def test_use_last_readout_only_gives_one_charge_readout(self, device):
        model = make_model(device=device, use_last_readout_only=True)
        assert len(model.readouts) == 1 and len(model.charge_readouts) == 1
        data = to_batch([water_box(2, 6.0, 0)], device=device)
        out = model(data, compute_force=False)
        assert torch.isfinite(out["charges"]).all()

    def test_mlp_head(self, device):
        lr = {
            "charge_net": {
                "type": "mlp",
                "neuron": [64, 32],
                "activation_function": "silu",
            },
            "reciprocal": {"alpha": 0.5, "method": "reference"},
        }
        model = make_model(lr_arguments=lr, device=device)
        assert (
            model.charge_readouts.head_type == "mlp" and len(model.charge_readouts) == 1
        )
        block = model.charge_readouts[0]
        assert block.hidden_irreps.count((0, 1)) == 32  # only neuron[-1] is used
        data = to_batch([water_box(2, 6.0, 0)], device=device)
        assert torch.isfinite(model(data, compute_force=False)["charges"]).all()
        with pytest.raises(ValueError, match="activation_function"):
            make_model(
                lr_arguments={
                    "charge_net": {
                        "type": "mlp",
                        "neuron": [8],
                        "activation_function": "nope",
                    },
                    "reciprocal": {"alpha": 0.5, "method": "reference"},
                },
                device=device,
            )

    def test_mlp_width_is_validated_in_multi_head_mode(self, device):
        lr_bad = {
            "charge_net": {"type": "mlp", "neuron": [8]},
            "reciprocal": {"alpha": 0.5, "method": "reference"},
        }
        with pytest.raises(ValueError, match="must equal the energy readout MLP width"):
            make_model(lr_arguments=lr_bad, heads=("pt_head", "Default"), device=device)
        lr_ok = {
            "charge_net": {"type": "mlp", "neuron": [16]},
            "reciprocal": {"alpha": 0.5, "method": "reference"},
        }
        model = make_model(
            lr_arguments=lr_ok, heads=("pt_head", "Default"), device=device
        )
        assert model.charge_readouts[0].hidden_irreps.count((0, 1)) == 2 * 16

    def test_charges_bypass_scale_shift_and_e0(self, device):
        model = make_model(device=device)
        data = to_batch([water_box(3, 6.0, 0)], device=device)
        q0 = model(data, compute_force=False)["charges"]
        with torch.no_grad():
            model.scale_shift.scale.fill_(3.7)
            model.scale_shift.shift.fill_(-2.0)
            model.atomic_energies_fn.atomic_energies.fill_(100.0)
        q1 = model(data, compute_force=False)["charges"]
        assert torch.allclose(
            q0, q1, atol=1e-12, rtol=0
        )  # GPU scatter adds are not bitwise reproducible

    def test_charge_scale_scales_the_raw_charges(self, device):
        a = make_model(
            lr_arguments={
                "charge_net": {"charge_scale": 0.1},
                "reciprocal": {"alpha": 0.5, "method": "reference"},
            },
            device=device,
        )
        b = make_model(
            lr_arguments={
                "charge_net": {"charge_scale": 0.05},
                "reciprocal": {"alpha": 0.5, "method": "reference"},
            },
            device=device,
        )
        data = to_batch([water_box(3, 6.0, 0)], device=device)
        qa = a(data, compute_force=False)["charges_raw"]
        qb = b(data, compute_force=False)["charges_raw"]
        assert torch.allclose(qa, 2 * qb, atol=1e-12)


@pytest.mark.skipif(
    not os.path.exists(DEEPMD_LR_WATER),
    reason="set MACE_LR_DEEPMD_WATER to deepmd-lr's H2O_BEC.xyz",
)
class TestInitialisationScale:
    """A fresh charge head must not swamp the short-range model at step 0.

    Thresholds calibrated on 4 deepmd-lr water frames (192 atoms, r_max 4,
    alpha auto = 0.6, charge_scale 0.1, seeds 0-2): rms q 0.012-0.022 e,
    |E_lr|/N 0.7-2.4 meV/atom, rms F_lr 0.14-0.38 % of the label force RMS
    (0.746 eV/A). The gates below leave a 3-10x margin above those values and
    sit far below the plan's placeholders (50 meV/atom, 10 %).
    """

    def test_init_sanity_on_water(self, device):
        frames = ase.io.read(DEEPMD_LR_WATER, index=":4")
        label_forces = torch.tensor(
            np.concatenate([f.get_forces() for f in frames]), dtype=DT
        )
        label_rms = float(label_forces.pow(2).mean().sqrt())
        lr = {
            "reciprocal": {
                "alpha": "auto",
                "method": "pme",
                "mesh_dimensions": [12, 12, 12],
            }
        }
        stats = []
        for seed in range(3):
            model = make_model(lr_arguments=lr, seed=seed, device=device)
            data = to_batch(frames, device=device)
            out = model(data, compute_force=True)
            forces_full = out["forces"].detach()
            model.lr_head_enabled[:] = False
            forces_sr = model(data, compute_force=True)["forces"].detach()
            model.lr_head_enabled[:] = True
            n_atoms = out["charges"].numel()
            rms_q = float(out["charges"].detach().pow(2).mean().sqrt())
            e_lr_per_atom = float(out["lr_energy"].detach().abs().sum()) / n_atoms
            rms_f_lr = float((forces_full - forces_sr).pow(2).mean().sqrt())
            stats.append((rms_q, e_lr_per_atom, rms_f_lr / label_rms))
            assert 3e-4 <= rms_q <= 0.1, stats  # alive, and not swamping
            assert e_lr_per_atom <= 0.010, stats  # eV/atom
            assert rms_f_lr <= 0.02 * label_rms, stats
