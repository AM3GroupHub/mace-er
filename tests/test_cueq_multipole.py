"""cuEquivariance for models with dipoles and induced terms (docs/multipoles.md).

Their last layer keeps its l > 0 channels, which MACE 0.3.15's converters
drop (they transfer only the l = 0 weights of the last symmetric
contraction); ``mace_lr.cueq`` transfers every output irrep. Pinned:
e3nn -> cuEquivariance -> e3nn is exact to round-off in float64 for one and
two layers, isotropic and anisotropic α, with every multipole output; the
anisotropic α reads its vectors in cuEquivariance's ``ir_mul`` layout; the
calculator takes ``enable_cueq`` for these models and turns it on by default
on a GPU; Born charges and α match e3nn; product chunks give the
same results under cuEquivariance; a block pickled before this support loads
in e3nn's layout; a model built without cuEquivariance (e3nn's original
coupling basis under a ``use_reduced_cg=True`` record, as every model
trained without the package) converts, charge-only ones included.

cuequivariance-torch runs these models on the CPU as well (its pure-torch
fallback), so they run without a GPU whenever the package is installed.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from mace_lr import cueq
from mace_lr.ase import LongRangeCalculator
from mace_lr.io import data_loader
from mace_lr.model.born import born_charges_multipole
from tests.model_utils import PME_LR, make_model, water_box
from tests.test_multipole_model import multipole_lr, multipole_model

pytestmark = pytest.mark.skipif(
    not cueq.available(), reason="cuEquivariance is not installed"
)

KEYS = (
    "energy",
    "forces",
    "stress",
    "charges",
    "dipoles",
    "kappa",
    "atomic_polarizability",
    "induced_charges",
    "induced_dipoles",
    "potential",
    "field",
    "polarization",
)


@pytest.fixture(scope="module")
def atoms():
    return water_box(8, box=9.0, seed=1)


def run(model, atoms, device):
    batch = next(iter(data_loader(model, [atoms], batch_size=1))).to(device)
    return model(
        batch.to_dict(), training=False, compute_force=True, compute_stress=True
    )


def compare(a, b, atol):
    for key in KEYS:
        if b.get(key) is None:
            continue
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=atol, msg=key)


@pytest.mark.parametrize("layers", [1, 2])
@pytest.mark.parametrize("alpha", ["aniso", "iso"])
def test_round_trip_is_exact_in_float64(device, atoms, layers, alpha):
    model = multipole_model(lr=multipole_lr(alpha=alpha), num_interactions=layers)
    model = model.to(device).eval()
    ref = run(model, atoms, device)
    fast = cueq.to_cueq(model)
    assert cueq.is_cueq(fast) and not cueq.is_cueq(model)
    compare(run(fast, atoms, device), ref, 1e-12)
    back = cueq.to_e3nn(fast)
    assert not cueq.is_cueq(back) and type(back) is type(model)
    compare(run(back, atoms, device), ref, 1e-12)


def test_every_last_layer_irrep_is_transferred(atoms):
    """Without the full transfer the l > 0 weights would keep their fresh
    initialisation: the dipoles would change, not just round off."""
    model = multipole_model(num_interactions=1).eval()
    fast = cueq.to_cueq(model)
    e3nn_weights = sum(
        p.numel()
        for name, p in model.named_parameters()
        if name.startswith("products.0.symmetric_contractions")
    )
    cueq_weights = fast.state_dict()["products.0.symmetric_contractions.weight"]
    assert cueq_weights.numel() == e3nn_weights
    torch.testing.assert_close(
        run(fast, atoms, "cpu")["dipoles"], run(model, atoms, "cpu")["dipoles"]
    )


def test_the_anisotropic_alpha_reads_the_ir_mul_layout(atoms):
    model = multipole_model(lr=multipole_lr(alpha="aniso"), num_interactions=1).eval()
    fast = cueq.to_cueq(model)
    block = fast.multipoles.alpha_1o_blocks[0]
    assert block.ir_mul and not model.multipoles.alpha_1o_blocks[0].ir_mul
    ref = run(model, atoms, "cpu")["atomic_polarizability"]
    block.ir_mul = False  # the e3nn reading of ir_mul features is wrong
    wrong = run(fast, atoms, "cpu")["atomic_polarizability"]
    assert float((wrong - ref).abs().max()) > 1e-6


def test_product_chunks_under_cueq(device, atoms):
    fast = cueq.to_cueq(multipole_model(num_interactions=2).to(device).eval())
    whole = run(fast, atoms, device)
    fast.set_product_chunk(5)
    compare(run(fast, atoms, device), whole, 1e-12)


def test_the_calculator(atoms):
    model = multipole_model(lr=multipole_lr(method="pme"), num_interactions=1).eval()
    results = {}
    for flag in (False, True):
        a = atoms.copy()
        a.calc = LongRangeCalculator(
            models=[model], device="cpu", default_dtype="float64", enable_cueq=flag
        )
        results[flag] = (
            a.get_potential_energy(),
            a.get_forces(),
            a.calc.results["atomic_polarizability"],
        )
        assert cueq.is_cueq(a.calc.models[0]) is flag
    assert results[True][0] == pytest.approx(results[False][0], abs=1e-9)
    for k in (1, 2):
        np.testing.assert_allclose(results[True][k], results[False][k], atol=1e-11)


def test_born_charges_under_cueq(device, atoms):
    """Every Born part and α match e3nn: the charge part runs the explicit-edge
    forward (``forward_graph``), the dipole and induced parts the model's own."""
    model = multipole_model(lr=multipole_lr(alpha="aniso"), num_interactions=1)
    model = model.to(device).eval()
    plain = born_charges_multipole(model, atoms)
    fast = born_charges_multipole(cueq.to_cueq(model), atoms)
    assert set(fast) == set(plain)
    for key, value in plain.items():
        np.testing.assert_allclose(fast[key], value, rtol=0, atol=1e-10, err_msg=key)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_calculator_defaults_to_cueq_on_a_gpu(atoms):
    model = multipole_model(lr=multipole_lr(method="pme"), num_interactions=1).eval()
    for device, expected in (("cuda", True), ("cpu", False)):
        calc = LongRangeCalculator(
            models=[copy.deepcopy(model)], device=device, default_dtype="float64"
        )
        assert cueq.is_cueq(calc.models[0]) is expected, device


def test_a_block_pickled_before_reads_e3nn(atoms):
    model = multipole_model(lr=multipole_lr(alpha="aniso"), num_interactions=1)
    block = model.multipoles.alpha_1o_blocks[0]
    state = block.__dict__.copy()
    del state["ir_mul"]
    old = type(block).__new__(type(block))
    old.__setstate__(state)
    assert old.ir_mul is False


@pytest.mark.parametrize("kind", ["charge-only", "multipole"])
def test_a_model_built_without_cueq_converts(atoms, kind):
    """Without cuEquivariance MACE builds e3nn's original coupling basis but
    records ``use_reduced_cg=True``; the converter must not project it."""
    if kind == "charge-only":
        model = make_model(
            lr_arguments=copy.deepcopy(PME_LR), num_interactions=1, use_reduced_cg=False
        )
    else:
        model = multipole_model(num_interactions=1, use_reduced_cg=False)
    model = model.eval()
    model.use_reduced_cg = True  # what a build without cuEquivariance records
    assert not cueq.effective_reduced_cg(model)
    assert cueq.effective_reduced_cg(multipole_model(num_interactions=1))
    ref = run(model, atoms, "cpu")
    fast = cueq.to_cueq(model)
    compare(run(fast, atoms, "cpu"), ref, 1e-12)
    compare(run(cueq.to_e3nn(fast), atoms, "cpu"), ref, 1e-12)
