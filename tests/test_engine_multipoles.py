"""Models with dipoles and induced terms in the MD engine (docs/multipoles.md, Phases B2a and B2b).

The partitions return each atom's raw charge and its local readouts (``u``,
``κ``, ``α``); the first device projects the charges and evaluates the
multipole sum with the induced charges and dipoles
(:class:`~mace_lr.lr.system.SystemMultipoleEnergy`), and each partition's
one backward takes the derivatives with respect to every readout as
cotangents. Pinned against ``LongRangeCalculator`` on the same model, with
e3nn on both sides (cuEquivariance agrees only to about 1e-8 in float64):
energy, forces, the virial, the readouts, Φ, E and the induced terms, in a
box, a slab and a cluster; partitioned equals serial; the sign branch. And
their Born charges: ``Z_q`` per edge as for charge-only models, in either
form, and the non-local ``Z_dq`` and ``Z_u`` one backward per tensor row
through the long-range term and every partition, each part equal to
:func:`~mace_lr.model.born.born_charges_multipole`'s.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from mace_lr.ase import LongRangeCalculator
from mace_lr.nvalchemi import DistributedEvaluator, evaluate_partitioned, to_numpy
from mace_lr.nvalchemi.model_api import as_engine_model
from tests.model_utils import rocksalt_slab, water_box, water_cluster
from tests.test_multipole_model import multipole_lr, multipole_model

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

DEVICE = torch.device("cuda")
SYSTEMS = {
    "box": lambda: water_box(8, box=9.0, seed=0),
    "charged box": lambda: water_box(8, box=9.0, seed=0, total_charge=1.0),
    "slab": lambda: rocksalt_slab(reps=3),
    "cluster": lambda: water_cluster(3, seed=1),
}
#: Per-atom results the engine and the calculator both report (no unit conversion).
PER_ATOM = (
    "charges",
    "dipoles",
    "kappa",
    "atomic_polarizability",
    "potential",
    "field",
    "induced_charges",
    "induced_dipoles",
)
#: The calculator's key for each engine key that differs.
ENGINE_KEY = {"charges": "charge"}


def model_of(system: str, **lr):
    model = multipole_model(
        multipole_lr(method="pme", slab="slab" in system, **lr), num_interactions=1
    )
    return model.to(device=DEVICE, dtype=torch.float64).eval()


def atype_of(model, atoms) -> np.ndarray:
    return np.searchsorted(
        np.asarray(model.atomic_numbers.cpu()), atoms.numbers
    ).astype(np.int64)


def calculator_results(model, atoms) -> dict:
    """The calculator's results: e3nn, the host graph, the PME mesh by its "once"
    rule (the engine's), the stress for a periodic cell."""
    calc = LongRangeCalculator(
        models=[copy.deepcopy(model)],
        device="cuda",
        default_dtype="float64",
        enable_cueq=False,
        neighbor_list="cpu",
    )
    atoms = atoms.copy()
    atoms.calc = calc
    atoms.get_forces()
    if atoms.pbc.all():
        atoms.get_stress()
    return dict(calc.results)


def engine_results(model, atoms, n=1, **kw) -> dict:
    pbc = tuple(bool(p) for p in atoms.pbc)
    cell = atoms.cell.array
    engine = as_engine_model(model)
    return to_numpy(
        evaluate_partitioned(
            engine,
            atoms.get_positions(),
            atype_of(model, atoms),
            cell,
            n_partitions=n,
            devices=[DEVICE] * n,
            pbc=pbc,
            total_charge=float(atoms.info.get("total_charge", 0.0)),
            compute_virial=all(pbc),
            long_range_energy=engine.long_range_energy_for(cell, pbc),
            **kw,
        )
    )


@pytest.mark.parametrize("system", list(SYSTEMS))
def test_the_engine_is_the_calculator(system):
    atoms = SYSTEMS[system]()
    model = model_of(system)
    calc = calculator_results(model, atoms)
    eng = engine_results(model, atoms)
    assert abs(float(eng["energy"]) - calc["energy"]) < 1e-9
    np.testing.assert_allclose(eng["force"], calc["forces"], atol=1e-9)
    for key in PER_ATOM:
        np.testing.assert_allclose(
            eng[ENGINE_KEY.get(key, key)],
            calc[key],
            atol=1e-9,
            err_msg=key,
        )
    assert np.abs(calc["induced_charges"]).max() > 1e-4  # the induced terms are on
    if atoms.pbc.all():
        from ase.stress import voigt_6_to_full_3x3_stress

        # MACE's stress is dE/dε / V; the engine's virial is -dE/dε
        stress = voigt_6_to_full_3x3_stress(calc["stress"])
        np.testing.assert_allclose(
            eng["virial"], -stress * atoms.get_volume(), atol=1e-8
        )


@pytest.mark.parametrize("system", ["box", "slab"])
def test_partitioned_equals_serial(system):
    atoms = SYSTEMS[system]()
    model = model_of(system)
    one = engine_results(model, atoms)
    two = engine_results(model, atoms, n=2)
    for key in ("energy", "force", "charge", *PER_ATOM[1:]):
        np.testing.assert_allclose(two[key], one[key], atol=1e-10, err_msg=key)


def test_recompute_mode_gives_the_same_forces():
    atoms = SYSTEMS["box"]()
    model = model_of("box")
    one = engine_results(model, atoms, n=2)
    two = engine_results(model, atoms, n=2, response_mode="recompute")
    np.testing.assert_allclose(two["force"], one["force"], atol=1e-10)


def test_cheng_s_induced_charge_too():
    """The unconstrained Δq = -κΦ (induced_charge.neutral: false)."""
    atoms = SYSTEMS["box"]()
    model = model_of("box", neutral=False)
    calc = calculator_results(model, atoms)
    eng = engine_results(model, atoms)
    np.testing.assert_allclose(eng["force"], calc["forces"], atol=1e-9)
    np.testing.assert_allclose(
        eng["induced_charges"], calc["induced_charges"], atol=1e-9
    )


def _flipped(model):
    """The twin on the other sign branch: the charge and dipole readouts negated."""
    twin = copy.deepcopy(model)
    with torch.no_grad():
        for block in twin.charge_readouts:
            last = block.linear_2 if hasattr(block, "linear_2") else block.linear
            for p in last.parameters():
                p.neg_()
        for p in twin.multipoles.dipole_blocks.parameters():  # linear in u
            p.neg_()
    return twin


def test_the_evaluator_reports_the_multipoles_and_their_sign():
    """Through the evaluator; ``charge_sign`` flips every result odd in the charges."""
    atoms = SYSTEMS["box"]()
    model = model_of("box")
    atype, cell = atype_of(model, atoms), atoms.cell.array

    def run(m, **kw):
        ev = DistributedEvaluator(
            m, atype, cell, devices=[DEVICE], memory_headroom=None, **kw
        )
        energy, forces = ev(atoms.get_positions())
        return energy, forces.cpu().numpy().copy(), ev

    e1, f1, ev1 = run(model, charge_sign=1.0)
    calc = calculator_results(model, atoms)
    np.testing.assert_allclose(f1, calc["forces"], atol=1e-9)
    np.testing.assert_allclose(ev1.results["dipoles"], calc["dipoles"], atol=1e-9)
    e2, f2, ev2 = run(_flipped(model), charge_sign=-1.0)
    assert e2 == pytest.approx(e1, abs=1e-9)
    np.testing.assert_allclose(f2, f1, atol=1e-9)
    for key in ("charge", "dipoles", "potential", "field", "induced_dipoles"):
        np.testing.assert_allclose(
            ev2.results[key], ev1.results[key], atol=1e-9, err_msg=key
        )
    np.testing.assert_allclose(ev2.results["kappa"], ev1.results["kappa"], atol=1e-12)


def test_what_the_engine_refuses_for_these_models():
    atoms = SYSTEMS["box"]()
    model = model_of("box")
    atype, cell = atype_of(model, atoms), atoms.cell.array
    with pytest.raises(ValueError, match="eps_inf"):
        DistributedEvaluator(
            model, atype, cell, devices=[DEVICE], memory_headroom=None, eps_inf=2.0
        )


# ------------------------------------------------- Born charges (Phase B2b)
def reference_born(model, atoms, form="pair", sum_rule=True) -> dict:
    """:func:`~mace_lr.model.born.born_charges_multipole` on the model the
    calculator runs (e3nn, the host graph, the PME mesh frozen by its "once"
    rule, as the engine sizes it): the charge part per edge in ``form`` and
    the exact non-local ``Z_dq`` and ``Z_u``. The model's own mesh would not
    do for the slab: its fixed 24 points along the 30 A open axis are coarser
    than the 1/(2.7 alpha) the engine keeps; it moved ``Z_dq`` by up to 4.5e-4 e."""
    from mace_lr.model.born import born_charges_multipole

    calc = LongRangeCalculator(
        models=[copy.deepcopy(model)],
        device="cuda",
        default_dtype="float64",
        enable_cueq=False,
        neighbor_list="cpu",
    )
    moved = atoms.copy()
    moved.calc = calc
    moved.get_potential_energy()  # freezes the mesh
    return born_charges_multipole(
        calc.models[0], atoms, neighbor_list="cpu", form=form, sum_rule=sum_rule
    )


@pytest.mark.parametrize(
    "system,n",
    [
        ("box", 1),
        ("box", 2),
        ("charged box", 1),
        ("slab", 1),
        ("slab", 2),
        ("cluster", 1),
    ],
)
@pytest.mark.parametrize("form", ["pair", "moment"])
def test_the_engine_born_charges_are_the_reference_s(system, n, form):
    """Every part, the sum rule imposed on each as ``born_charges_multipole``
    imposes it, the charge part in either form (the pair form by default)."""
    atoms = SYSTEMS[system]()
    model = model_of(system)
    calc = reference_born(model, atoms, form)
    eng = engine_results(model, atoms, n=n, compute_born=True, born_form=form)
    for engine_key, key in (
        ("born_charge_q", "Z_q"),
        ("born_charge_dq", "Z_dq"),
        ("born_charge_u", "Z_u"),
        ("born_charge", "Z"),
    ):
        np.testing.assert_allclose(eng[engine_key], calc[key], atol=1e-9, err_msg=key)
    assert np.abs(calc["Z_dq"]).max() > 1e-4 and np.abs(calc["Z_u"]).max() > 1e-3


def test_the_raw_born_charges_too():
    atoms = SYSTEMS["box"]()
    model = model_of("box", neutral=False)
    calc = reference_born(model, atoms, sum_rule=False)
    eng = engine_results(model, atoms, compute_born=True, born_sum_rule=False)
    for engine_key, key in (("born_charge_dq", "Z_dq"), ("born_charge_u", "Z_u")):
        np.testing.assert_allclose(eng[engine_key], calc[key], atol=1e-9, err_msg=key)


def test_the_field_force_of_a_multipole_model():
    """``F = Zᵀ E`` with the total tensor; it sums to zero in a neutral cell."""
    atoms = SYSTEMS["box"]()
    model = model_of("box")
    atype, cell = atype_of(model, atoms), atoms.cell.array
    e = np.array([0.02, -0.01, 0.03])

    def run(**kw):
        ev = DistributedEvaluator(
            model, atype, cell, devices=[DEVICE], memory_headroom=None,
            charge_sign=1.0, **kw,
        )  # fmt: skip
        _, forces = ev(atoms.get_positions())
        return forces.cpu().numpy().copy(), ev

    f0, _ = run()
    f1, ev = run(efield=e)
    z = np.asarray(ev.results["born_charge"])
    np.testing.assert_allclose(f1 - f0, np.einsum("iab,a->ib", z, e), atol=1e-10)
    np.testing.assert_allclose((f1 - f0).sum(0), 0.0, atol=1e-10)


def test_born_charges_need_the_retained_graphs():
    atoms = SYSTEMS["box"]()
    model = model_of("box")
    with pytest.raises(ValueError, match="recompute"):
        engine_results(model, atoms, n=2, compute_born=True, response_mode="recompute")
