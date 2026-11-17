"""Product blocks over chunks of atoms (``set_product_chunk``, docs/multipoles.md).

The product block works atom by atom, so a chunked call must reproduce the
whole call: energies, forces, stress and every multipole output, in float64
to round-off. Unset, the forward is the one it was.
"""

from __future__ import annotations

import pytest
import torch

from mace_lr.ase import LongRangeCalculator
from mace_lr.io import data_loader
from mace_lr.model.graph import run_product, set_product_chunk
from tests.model_utils import make_short_range_model, water_box
from tests.test_multipole_model import multipole_lr, multipole_model

KEYS = (
    "energy",
    "forces",
    "stress",
    "dipoles",
    "induced_dipoles",
    "induced_charges",
    "atomic_polarizability",
    "polarization",
)


def evaluate(model, atoms, device):
    batch = next(iter(data_loader(model, [atoms], batch_size=1))).to(device)
    return model(
        batch.to_dict(), training=False, compute_force=True, compute_stress=True
    )


@pytest.fixture(scope="module")
def atoms():
    return water_box(16, box=9.0, seed=3)


@pytest.mark.parametrize("num_interactions", [1, 2])
@pytest.mark.parametrize("chunk", [1, 7, 20])
def test_chunked_multipole_model_matches_the_whole_call(
    device, atoms, num_interactions, chunk
):
    model = multipole_model(num_interactions=num_interactions).to(device).eval()
    whole = evaluate(model, atoms, device)
    model.set_product_chunk(chunk)
    chunked = evaluate(model, atoms, device)
    for key in KEYS:
        if whole.get(key) is None:
            continue
        torch.testing.assert_close(
            chunked[key], whole[key], rtol=1e-10, atol=1e-12, msg=key
        )


def test_chunked_short_range_model_matches_the_whole_call(device, atoms):
    model = make_short_range_model(num_interactions=2, device=device).eval()
    whole = evaluate(model, atoms, device)
    set_product_chunk(model, 5)
    chunked = evaluate(model, atoms, device)
    for key in ("energy", "forces", "stress"):
        torch.testing.assert_close(chunked[key], whole[key], rtol=1e-10, atol=1e-12)


def test_unset_is_the_plain_product(atoms):
    model = multipole_model(num_interactions=1).eval()
    product = model.products[0]
    n, dim = 10, product.symmetric_contractions.irreps_in.dim
    node_feats = torch.randn(n, *product_input_shape(model, dim))
    node_attrs = torch.zeros(n, model.node_embedding.linear.irreps_in.dim)
    node_attrs[:, 1] = 1.0
    sc = torch.randn(n, product.linear.irreps_out.dim)
    plain = product(node_feats=node_feats, sc=sc, node_attrs=node_attrs)
    assert torch.equal(run_product(product, node_feats, sc, node_attrs, None), plain)
    assert torch.equal(run_product(product, node_feats, sc, node_attrs, n), plain)


def product_input_shape(model, dim):
    """(channels, components) of the product's input, MACE's reshaped layout."""
    channels = model.products[0].symmetric_contractions.irreps_in.count((0, 1))
    return channels, dim // channels


@pytest.mark.parametrize("bad", [0, -3, 2.5, True, "8"])
def test_invalid_chunks_are_refused(bad):
    model = multipole_model(num_interactions=1)
    with pytest.raises(ValueError, match="product_chunk"):
        model.set_product_chunk(bad)


def test_calculator_sets_the_chunk(atoms):
    lr = multipole_lr(method="pme", alpha=None, kappa=False)
    model = multipole_model(lr=lr, num_interactions=1).eval()
    forces = {}
    for chunk in (None, 9):
        calc = LongRangeCalculator(
            models=[model], device="cpu", default_dtype="float64", product_chunk=chunk
        )
        assert calc.models[0]._product_chunk == chunk
        copy = atoms.copy()
        copy.calc = calc
        forces[chunk] = copy.get_forces()
    assert abs(forces[9] - forces[None]).max() < 1e-10


def test_old_pickles_load_without_the_setting():
    model = multipole_model(num_interactions=1)
    state = model.__dict__.copy()
    del state["_product_chunk"]
    fresh = type(model).__new__(type(model))
    fresh.__setstate__(state)
    assert fresh._product_chunk is None
