"""Born effective charges from the MD engine (roadmap Phase C step 6).

``Z_i = q_i I + 1/2 sum_{e -> i} r_e (x) g_e - 1/2 sum_{e <- i} r_e (x) g_e``
with ``g_e = d raw / d r_e`` from one VJP per partition (exact for one MACE
layer). Pinned: the acoustic sum rule (``sum_i Z_i = Q I``), the dipole
pair formula assembled by hand from a finite-difference jacobian of the raw
charges (deepmd-lr's check; this Z is by design not the dipole derivative),
translation invariance, partitioned = serial, rotation
covariance, the field force, the CSR kernel against the scatter, and the
refusal for deeper models.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mace_lr.nvalchemi import DistributedEvaluator, evaluate_partitioned, to_numpy
from mace_lr.nvalchemi.born import edge_born_response, field_force
from mace_lr.nvalchemi.born_csr import edge_born_response_csr
from mace_lr.nvalchemi.nlist import GpuNeighborList
from tests.engine_fixture import DEVICE, build, engine_term, frame

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def cluster(n_mol=8, region=9.0, box=30.0, seed=2):
    """Molecules in a small region of a big periodic box."""
    coord, atype, _ = frame(n_mol=n_mol, box=region, seed=seed)
    c = coord[0].cpu().numpy() + (box - region) / 2
    return c, atype[0].cpu().numpy(), np.eye(3) * box


def born_of(model, coord, atype, cell, n=1, total_charge=0.0, **kw):
    return to_numpy(
        evaluate_partitioned(
            model, coord, atype, cell, n_partitions=n, devices=[DEVICE] * n,
            compute_born=True, total_charge=total_charge,
            long_range_energy=engine_term(model, cell), **kw,
        )
    )  # fmt: skip


@pytest.fixture(scope="module")
def model():
    return build()


@pytest.mark.parametrize("total", [0.0, 1.0])
def test_acoustic_sum_rule(model, total):
    coord, atype, cell = frame(n_mol=16, box=14.0)
    out = born_of(
        model,
        coord[0].cpu().numpy(),
        atype[0].cpu().numpy(),
        cell[0].cpu().numpy(),
        total_charge=total,
    )
    np.testing.assert_allclose(out["born_charge"].sum(0), total * np.eye(3), atol=1e-12)


def test_matches_a_pairwise_assembly_from_finite_differences(model):
    """deepmd-lr's check: the one-VJP edge sums equal the pair formula by hand.

    ``Z_i = q_i I + 1/2 sum_j (r_ji (x) d raw_i / d r_j - r_ij (x) d raw_j / d r_i)``,
    the jacobian of the raw charges by finite differences. This Z is by
    design not the derivative of ``sum_j q_j r_j`` (deepmd-lr ``born.py``:
    the centroid term is dropped, being undefined under periodic boundaries),
    so the dipole is not the reference. A cluster in a big box keeps every
    pair on one image.
    """
    from mace.tools import AtomicNumberTable

    from tests.engine_fixture import atoms_of
    from tests.model_utils import to_batch

    coord, atype, cell = cluster(n_mol=4, region=7.0)
    out = born_of(model, coord, atype, cell)
    fast, q = out["born_charge"], out["charge"]
    z_table = AtomicNumberTable([1, 8])

    def raw_charges(pos):
        atoms = atoms_of(
            torch.as_tensor(pos), torch.as_tensor(atype), torch.as_tensor(cell)
        )
        data = to_batch([atoms], r_max=6.0, z_table=z_table, device=DEVICE)
        return model(data, compute_force=False)["charges_raw"].detach().cpu().numpy()

    n, h = len(coord), 1e-5
    jac = np.zeros((n, n, 3))  # jac[i, k] = d raw_i / d r_k
    for k in range(n):
        for b in range(3):
            plus, minus = coord.copy(), coord.copy()
            plus[k, b] += h
            minus[k, b] -= h
            jac[:, k, b] = (raw_charges(plus) - raw_charges(minus)) / (2 * h)
    slow = np.zeros((n, 3, 3))
    for i in range(n):
        slow[i] = q[i] * np.eye(3)
        for j in range(n):
            if j != i:
                r_ji = coord[j] - coord[i]
                slow[i] += 0.5 * (
                    np.outer(r_ji, jac[i, j]) - np.outer(-r_ji, jac[j, i])
                )
    assert np.abs(fast - slow).max() < 1e-7, np.abs(fast - slow).max()


def test_translation_invariance(model):
    coord, atype, cell = cluster()
    a = born_of(model, coord, atype, cell)["born_charge"]
    b = born_of(model, coord + np.array([3.7, -1.2, 0.8]), atype, cell)["born_charge"]
    np.testing.assert_allclose(b, a, atol=1e-10)


@pytest.mark.parametrize("n", [2, 4])
def test_partitioned_equals_serial(model, n):
    coord, atype, cell = frame(n_mol=16, box=14.0)
    args = (coord[0].cpu().numpy(), atype[0].cpu().numpy(), cell[0].cpu().numpy())
    one = born_of(model, *args)["born_charge"]
    many = born_of(model, *args, n=n)["born_charge"]
    np.testing.assert_allclose(many, one, atol=1e-10)


@pytest.mark.parametrize("mode", ["masked", "recompute"])
def test_modes_give_the_same_tensor(model, mode):
    coord, atype, cell = frame(n_mol=16, box=14.0)
    args = (coord[0].cpu().numpy(), atype[0].cpu().numpy(), cell[0].cpu().numpy())
    kw = (
        {"edge_padding": "masked"}
        if mode == "masked"
        else {"response_mode": "recompute"}
    )
    np.testing.assert_allclose(
        born_of(model, *args, n=2, **kw)["born_charge"], born_of(model, *args)["born_charge"],
        atol=1e-10,
    )  # fmt: skip


def test_rotation_covariance(model):
    coord, atype, cell = cluster()
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    centre = cell.diagonal() / 2
    rotated = (coord - centre) @ q.T + centre
    z = born_of(model, coord, atype, cell)["born_charge"]
    zr = born_of(model, rotated, atype, cell)["born_charge"]
    np.testing.assert_allclose(zr, np.einsum("ab,ibc,dc->iad", q, z, q), atol=1e-8)


def test_field_force_and_screening(model):
    coord, atype, cell = frame(n_mol=16, box=14.0)
    c, t, h = coord[0].cpu().numpy(), atype[0].cpu().numpy(), cell[0].cpu().numpy()
    e = np.array([0.05, -0.02, 0.01])
    plain = DistributedEvaluator(model, t, h, devices=[DEVICE], memory_headroom=None)
    _, f0 = plain(c)
    f0 = f0.clone()
    field = DistributedEvaluator(
        model, t, h, devices=[DEVICE], efield=e, memory_headroom=None
    )
    _, f1 = field(c)
    z = np.asarray(field.results["born_charge"])
    np.testing.assert_allclose(
        f1.cpu().numpy() - f0.cpu().numpy(), np.einsum("iab,a->ib", z, e), atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(field.results["field_force"]).sum(0), 0.0, atol=1e-10
    )
    screened = DistributedEvaluator(
        model,
        t,
        h,
        devices=[DEVICE],
        compute_born=True,
        eps_inf=4.0,
        memory_headroom=None,
    )
    screened(c)
    np.testing.assert_allclose(
        np.asarray(screened.results["born_charge"]),
        2.0 * born_of(model, c, t, h)["born_charge"],
        atol=1e-12,
    )
    torch.testing.assert_close(
        field_force(torch.as_tensor(z)[None], e)[0],
        torch.as_tensor(np.einsum("iab,a->ib", z, e)),
    )
    with pytest.raises(ValueError, match="virial"):
        DistributedEvaluator(
            model, t, h, devices=[DEVICE], efield=e, compute_virial=True
        )


def test_csr_kernel_equals_the_scatter():
    coord, _, cell = frame(n_mol=16, box=14.0)
    lst = GpuNeighborList(coord.shape[1], 6.0, DEVICE, cell=cell, float64_vectors=False)
    lst.search(coord[0])
    lst.search(coord[0])
    g = torch.randn(lst.capacity, 3, device=DEVICE, dtype=torch.float32)
    g[~lst.edge_mask] = 0.0
    graph = lst.graph(pad_length=12.0)
    args = (
        g,
        graph.edge_vec,
        graph.destination_row_ptr,
        graph.source_order,
        graph.source_row_ptr,
        lst.n_node,
    )
    rows = edge_born_response_csr(*args)
    want = edge_born_response(
        g.double(),
        graph.edge_vec.double(),
        graph.edge_index,
        graph.edge_mask,
        lst.n_node,
    )
    assert rows.dtype == torch.float64
    torch.testing.assert_close(rows, want, rtol=1e-12, atol=1e-9)
    assert torch.equal(rows, edge_born_response_csr(*args))


def test_born_is_refused_for_two_layers():
    coord, atype, cell = frame(n_mol=4, box=10.0)
    with pytest.raises(ValueError, match="one-layer"):
        born_of(
            build(layers=2),
            coord[0].cpu().numpy(),
            atype[0].cpu().numpy(),
            cell[0].cpu().numpy(),
        )


def test_born_needs_charges():
    coord, atype, cell = frame(n_mol=4, box=10.0)
    with pytest.raises(ValueError, match="charges"):
        evaluate_partitioned(
            build(long_range=False), coord[0].cpu().numpy(), atype[0].cpu().numpy(),
            cell[0].cpu().numpy(), compute_born=True,
        )  # fmt: skip
