"""``LocalResidualInteractionBlock``: a receptive field of one ``r_max`` at any depth.

Pinned: the Jacobians of the per-atom energy and raw charge with respect to
every atom beyond ``r_max`` are exactly zero for two and three local layers
(no computational path exists), while a stock two-layer MACE leaks to
two-hop pairs; a displacement beyond ``r_max`` leaves ``E_i`` and ``q~_i``
unchanged; ``receptive_hops`` reads the stack; the block refuses to be the
first layer and refuses stock ``ScaleShiftMACE.forward`` (no envelope); and a
two-layer local model whose second-layer readouts are zeroed reduces to the
one-layer model (``max_L 0``, where the first layers coincide in shape).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from e3nn import o3
from mace import modules

from mace_er.model import MACEER, LocalResidualInteractionBlock, receptive_hops
from tests.model_utils import (
    R_MAX,
    REFERENCE_LR,
    base_config,
    make_model,
    make_short_range_model,
    rocksalt,
    to_batch,
    water_box,
    water_cluster,
)

#: Long-range term off: node_energy is the short-range energy; charges_raw is still produced.
LOCAL_OFF = {**REFERENCE_LR, "heads_enabled": {"Default": False}}


def _cluster():
    return water_cluster(12, seed=3, box=14.0)  # wider than 2 r_max


def _jacobians(model, atoms, device):
    """``J[k][i, j] = d y_i / d r_j`` for ``y`` the node energy and the raw charge."""
    data = to_batch([atoms], device=device)
    pos = data["positions"].detach().clone().requires_grad_(True)
    out = model({**data, "positions": pos}, training=False, compute_force=False)
    jac = {}
    for name, y in (("E", out["node_energy"]), ("q", out["charges_raw"])):
        rows = [
            torch.autograd.grad(y[i], pos, retain_graph=True, allow_unused=True)[0]
            for i in range(pos.shape[0])
        ]
        jac[name] = torch.stack(
            [torch.zeros_like(pos) if g is None else g for g in rows]
        )
    p = pos.detach()
    d = torch.linalg.norm(p[:, None] - p[None], dim=-1)  # exact (cdist may use GEMM)
    near = (d < R_MAX).to(d.dtype)
    return jac, d, (near @ near) > 0  # pairs that share a neighbour


@pytest.mark.parametrize("layers", [2, 3])
def test_jacobians_vanish_exactly_beyond_r_max(device, layers):
    model = make_model(
        lr_arguments=LOCAL_OFF, device=device, num_interactions=layers, local=True
    )
    jac, d, _ = _jacobians(model, _cluster(), device)
    far = d >= R_MAX
    assert far.any()
    for key in ("E", "q"):
        # exactly zero: no path exists; a 1e-17 residue would mean a leak
        assert float(jac[key][far].abs().max()) == 0.0, key
        assert float(jac[key][~far].abs().max()) > 1e-6, key


def test_a_stock_two_layer_model_leaks_to_two_hops(device):
    """The negative control: the same Jacobians are non-zero for stock blocks."""
    model = make_model(lr_arguments=LOCAL_OFF, device=device, num_interactions=2)
    jac, d, common = _jacobians(model, _cluster(), device)
    two_hop = (d >= R_MAX) & common
    assert two_hop.any()
    for key in ("E", "q"):
        assert float(jac[key][two_hop].abs().max()) > 1e-8, key
        assert float(jac[key][d >= 2 * R_MAX].abs().max()) == 0.0, key


def test_a_displacement_beyond_r_max_changes_nothing(device):
    atoms = _cluster()
    model = make_model(lr_arguments=LOCAL_OFF, device=device, local=True)
    stock = make_model(lr_arguments=LOCAL_OFF, device=device)
    pos = atoms.get_positions()
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    near = (d < R_MAX).astype(int)
    common = (near @ near) > 0
    i, k = next(
        (i, k)
        for i in range(len(atoms))
        for k in range(len(atoms))
        if d[i, k] >= R_MAX + 0.2 and common[i, k]
    )
    moved = atoms.copy()
    moved.positions[k] += [0.05, -0.03, 0.02]

    def outputs(m):
        a = m(to_batch([atoms], device=device), compute_force=False)
        b = m(to_batch([moved], device=device), compute_force=False)
        return (
            abs(float(a["node_energy"][i] - b["node_energy"][i])),
            abs(float(a["charges_raw"][i] - b["charges_raw"][i])),
        )

    de, dq = outputs(model)
    assert de <= 1e-12 and dq <= 1e-12  # summation order may change, so not == 0
    de, dq = outputs(stock)
    assert max(de, dq) > 1e-10  # two hops away: small for a random tiny model, not zero


def test_receptive_hops():
    assert receptive_hops(make_model(num_interactions=1)) == 1
    assert receptive_hops(make_model(num_interactions=3)) == 3
    assert receptive_hops(make_model(num_interactions=3, local=True)) == 1
    assert receptive_hops(make_short_range_model(num_interactions=2, local=True)) == 1
    with pytest.raises(ValueError, match="interaction_cls_first"):
        MACEER(
            lr_arguments=REFERENCE_LR,
            **{**base_config(), "interaction_cls_first": LocalResidualInteractionBlock},
        )


def test_a_plain_scale_shift_mace_cannot_run_the_block():
    """Stock ``MACE.forward`` passes no envelope: the block says so instead of leaking."""
    plain = make_short_range_model(local=True)
    data = to_batch([water_box(4, 6.0, 0)])
    with pytest.raises(ValueError, match="short_range_block"):
        plain(data, training=False, compute_force=False)


def test_block_irreps_requirements():
    cfg = base_config(local=True)
    cfg["hidden_irreps"] = cfg["hidden_irreps"] + o3.Irreps("8x2e")  # mixed mul
    with pytest.raises(ValueError, match="one multiplicity"):
        modules.ScaleShiftMACE(**cfg)
    # max_ell below the hidden l_max. Not max_ell = 0: with scalar edge
    # attributes only, MACE's own product basis fails first (an IndexError in
    # SymmetricContraction) unless cuequivariance provides the CG coefficients.
    cfg = base_config(local=True)
    cfg["hidden_irreps"] = o3.Irreps("16x0e+16x1o+16x2e")
    cfg["max_ell"] = 1
    with pytest.raises(ValueError, match="max_ell"):
        modules.ScaleShiftMACE(**cfg)


def test_local_two_layers_with_zeroed_second_readouts_reduce_to_one_layer(device):
    """``max_L 0``: layer 1 of a one- and a two-layer model have the same shapes.

    Zeroing the local block's ``linear`` is *not* a reduction (its skip
    connection still feeds the second readouts); the only paths from the
    second layer to the outputs are ``readouts[1]`` and ``charge_readouts[1]``.
    """
    two = make_model(device=device, num_interactions=2, local=True, max_L=0)
    with torch.no_grad():
        two.readouts[1].linear_2.weight.zero_()
        two.charge_readouts[1].linear_2.weight.zero_()
    one = make_model(device=device, num_interactions=1, max_L=0)
    keys = set(one.state_dict())
    one.load_state_dict(
        {k: v for k, v in two.state_dict().items() if k in keys}, strict=True
    )
    data = to_batch([water_box(4, 6.0, 0), rocksalt(reps=1, a=3.0)], device=device)
    a = one(data, compute_force=True)
    b = two(data, compute_force=True)
    for key in ("energy", "forces", "charges_raw", "charges"):
        assert float((a[key] - b[key]).abs().max()) <= 1e-12, key
