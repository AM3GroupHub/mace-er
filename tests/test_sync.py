"""One evaluation, few downloads.

Ported from deepmd-lr (dev-md @ 3967793, tests/test_sync.py). The step leaves
the host free: device results stay on the device, and the copies back are the
small word at the end of ``DistributedEvaluator.__call__`` (energy, status
flags, virial) plus what the edge layout costs. The counts are the contract:

| | one device | two partitions |
|---|---|---|
| ``edge_padding="compact"`` | 2 (word + the edge count) | 4 (halo flag + two edge counts + word) |
| ``edge_padding="masked"`` | 1 (word) | 2 (halo flag + word) |

no pageable upload, no ``nonzero``/``bincount``, and at most one stream
synchronisation per download. MACE needs no compressed kernel for the
masked layout: an edge past ``r_max`` is exactly inert. The same holds for a
barostat step.
"""

import pytest
import torch

from mace_er.nvalchemi import DistributedEvaluator
from tests.engine_fixture import (
    DEVICE,
    assert_downloads,
    build,
    count_syncs,
    frame_np,
    sync_system,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the evaluator runs on the GPU"
)

BUDGET = {("compact", 1): 2, ("compact", 2): 4, ("masked", 1): 1, ("masked", 2): 2}


@pytest.mark.parametrize("padding", ["compact", "masked"])
@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("long_range", [False, True])
def test_evaluation(padding, n, long_range):
    x, a, h = sync_system()
    ev = DistributedEvaluator(
        build(long_range=long_range), a, h, devices=[DEVICE] * n,
        memory_headroom=None, compute_virial=long_range, edge_padding=padding,
    )  # fmt: skip
    assert_downloads(count_syncs(ev, x), BUDGET[(padding, n)])


@pytest.mark.parametrize("padding", ["compact", "masked"])
def test_recompute_costs_no_extra_download(padding):
    x, a, h = sync_system()
    ev = DistributedEvaluator(
        build(), a, h, devices=[DEVICE], memory_headroom=None,
        edge_padding=padding, response_mode="recompute",
    )  # fmt: skip
    assert_downloads(count_syncs(ev, x), BUDGET[(padding, 1)])


@pytest.mark.parametrize("padding", ["compact", "masked"])
def test_a_barostat_step(padding):
    from ase import Atoms, units

    from mace_er.nvalchemi import MTKNPT

    c, a, h = frame_np(n_mol=16, box=14.0)
    atoms = Atoms(
        numbers=[8 if t == 1 else 1 for t in a], positions=c, cell=h, pbc=True
    )
    ev = DistributedEvaluator(
        build(), a, h, devices=[DEVICE], memory_headroom=None, compute_virial=True,
        edge_padding=padding,
    )  # fmt: skip
    md = MTKNPT(
        ev, atoms, 0.5 * units.fs, temperature_K=300.0, pressure_au=1e-4 * units.GPa,
        tdamp=100 * units.fs, pdamp=1000 * units.fs, cell="isotropic", logfile=None,
        loginterval=10**6,
    )  # fmt: skip
    try:
        md.run(0)
        assert_downloads(count_syncs(md.step), BUDGET[(padding, 1)])
    finally:
        md.close()
