"""``LongRangeCalculator(stress="auto")`` evaluates the stress only when ASE asks.

MACE's calculator evaluates the stress on every call, which at 41k atoms costs
as much as the forces (docs/evaluation.md). With ``stress="auto"`` (the
default) a call evaluates it when ``properties`` holds ``"stress"``, and every
call after the first such request; ``"always"`` is MACE's rule. Pinned here:

* without a request, every other result equals ``"always"``'s to round-off,
  for short-range, charge-only and multipole models, and no stress is kept;
* a request gives ``"always"``'s stress, and from then on every call carries
  it: ASE's NPT and a cell filter pay at most one extra evaluation (none when
  they ask for the stress first, as both do), not one per step, and follow
  ``"always"``'s trajectory;
* a committee's ``stress_var`` alone is a request too;
* NVT (``MelchionnaNPT`` with ``pfactor=None``) and NVE never evaluate it;
* atoms that are not fully periodic never evaluate it (their stress was
  always dropped), and asking for it is refused as before;
* a direct ``calculate(atoms)`` (``properties=None``) evaluates it.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
from ase import units
from ase.calculators.calculator import PropertyNotImplementedError
from ase.filters import FrechetCellFilter
from ase.md.melchionna import MelchionnaNPT
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.md.verlet import VelocityVerlet
from ase.optimize import BFGS

from mace_lr.ase import LongRangeCalculator
from tests.model_utils import (
    PME_LR,
    make_model,
    make_short_range_model,
    rocksalt_slab,
    water_box,
    water_cluster,
)
from tests.test_multipole_model import multipole_lr, multipole_model

TOL = 1e-10


def _model(kind: str, device: str, slab: bool = False):
    if kind == "short-range":
        return make_short_range_model(device=device)
    if kind == "charge-only":
        lr = copy.deepcopy(PME_LR)
        if slab:
            lr["reciprocal"].update(slab_correction=True, slab_open_axis_length=30.0)
        return make_model(lr_arguments=lr, device=device)
    model = multipole_model(multipole_lr(method="pme", slab=slab), num_interactions=1)
    return model.to(device=device)


def _calc(model, device: str, **kwargs) -> LongRangeCalculator:
    return LongRangeCalculator(
        models=[copy.deepcopy(model)], device=device, default_dtype="float64", **kwargs
    )


def _counted(calc: LongRangeCalculator) -> list[bool]:
    """``compute_stress`` of every evaluation ``calc`` makes from now on."""
    calls: list[bool] = []
    evaluate = calc._evaluate

    def counting(atoms, compute_stress):
        calls.append(compute_stress)
        return evaluate(atoms, compute_stress)

    calc._evaluate = counting
    return calls


def _assert_same(a: dict, b: dict, skip=()) -> None:
    keys = set(a) - set(skip)
    assert keys == set(b) - set(skip)
    for key in keys:
        np.testing.assert_allclose(
            np.asarray(a[key]), np.asarray(b[key]), rtol=TOL, atol=TOL, err_msg=key
        )


def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="stress must be one of"):
        LongRangeCalculator(models=[make_short_range_model()], stress="never")


@pytest.mark.parametrize("kind", ["short-range", "charge-only", "multipole"])
def test_forces_alone_skip_the_stress_and_change_nothing_else(kind, device):
    model = _model(kind, device)
    atoms = water_box(6, 7.0, 0)
    # eps_inf needs a model with charges
    extra = {} if kind == "short-range" else {"eps_inf": 1.78}
    auto, always = (
        _calc(model, device, **extra),
        _calc(model, device, stress="always", **extra),
    )
    calls = _counted(auto)
    results = {}
    for name, calc in (("auto", auto), ("always", always)):
        a = atoms.copy()
        a.calc = calc
        a.get_forces()
        results[name] = dict(calc.results)
    assert calls == [False]
    assert "stress" not in results["auto"] and "stress" in results["always"]
    _assert_same(results["auto"], results["always"], skip=("stress",))


@pytest.mark.parametrize("kind", ["charge-only", "multipole"])
def test_a_request_gives_the_stress_and_keeps_it_on(kind, device):
    model = _model(kind, device)
    atoms = water_box(6, 7.0, 0)
    ref = atoms.copy()
    ref.calc = _calc(model, device, stress="always")
    auto = _calc(model, device)
    calls = _counted(auto)
    atoms.calc = auto
    atoms.get_forces()
    np.testing.assert_allclose(atoms.get_stress(), ref.get_stress(), rtol=TOL, atol=TOL)
    assert calls == [False, True] and auto.stress_requested
    for a in (atoms, ref):
        a.positions += 0.01
    atoms.get_forces()
    assert calls[-1] is True and "stress" in auto.results  # still on
    np.testing.assert_allclose(atoms.get_stress(), ref.get_stress(), rtol=TOL, atol=TOL)
    assert len(calls) == 3  # the stress came with the forces


def test_a_committee_stress_variance_is_a_request(device):
    """``stress_var`` is made from the stress, so asking for it alone turns the stress on."""
    models = [copy.deepcopy(_model("charge-only", device)) for _ in range(2)]
    for parameter in models[1].parameters():
        parameter.data.mul_(1.01)
    atoms = water_box(6, 7.0, 0)
    ref = atoms.copy()
    ref.calc = LongRangeCalculator(
        models=models, device=device, default_dtype="float64", stress="always"
    )
    auto = LongRangeCalculator(models=models, device=device, default_dtype="float64")
    atoms.calc = auto
    atoms.get_forces()
    variance = auto.get_property("stress_var", atoms)
    assert auto.stress_requested and np.asarray(variance).shape == (3, 3)
    np.testing.assert_allclose(
        variance, ref.calc.get_property("stress_var", ref), rtol=TOL, atol=TOL
    )


def _at_most_one_extra(auto: list[bool], always: list[bool]) -> None:
    """At most one evaluation more than ``"always"``, and the stress on from
    the first request to the end."""
    assert len(always) <= len(auto) <= len(always) + 1
    assert all(always) and all(auto[auto.index(True) :])


def test_a_cell_relaxation_pays_at_most_one_extra_evaluation(device):
    model = _model("charge-only", device)
    runs = {}
    for mode in ("auto", "always"):
        atoms = water_box(6, 7.0, 0)
        atoms.calc = _calc(model, device, stress=mode)
        calls = _counted(atoms.calc)
        BFGS(FrechetCellFilter(atoms), logfile=None).run(fmax=1e-6, steps=3)
        runs[mode] = (calls, atoms)
    auto_calls, auto_atoms = runs["auto"]
    always_calls, always_atoms = runs["always"]
    _at_most_one_extra(auto_calls, always_calls)
    np.testing.assert_allclose(
        auto_atoms.cell.array, always_atoms.cell.array, atol=1e-8
    )
    np.testing.assert_allclose(auto_atoms.positions, always_atoms.positions, atol=1e-8)


def _melchionna(atoms, pfactor):
    MaxwellBoltzmannDistribution(atoms, temperature_K=300, rng=np.random.default_rng(0))
    return MelchionnaNPT(
        atoms,
        0.5 * units.fs,
        temperature_K=300,
        ttime=10 * units.fs,
        pfactor=pfactor,
        externalstress=0.0,
    )


def test_npt_pays_at_most_one_extra_evaluation_and_follows_the_same_path(device):
    model = _model("charge-only", device)
    pfactor = (75 * units.fs) ** 2 * 2.2 * units.GPa
    runs = {}
    for mode in ("auto", "always"):
        atoms = water_box(6, 7.0, 0)
        atoms.calc = _calc(model, device, stress=mode)
        calls = _counted(atoms.calc)
        _melchionna(atoms, pfactor).run(3)
        runs[mode] = (calls, atoms)
    _at_most_one_extra(runs["auto"][0], runs["always"][0])
    a, b = runs["auto"][1], runs["always"][1]
    np.testing.assert_allclose(a.cell.array, b.cell.array, atol=1e-8)
    np.testing.assert_allclose(a.positions, b.positions, atol=1e-8)


@pytest.mark.parametrize("integrator", ["nvt", "nve"])
def test_nvt_and_nve_never_evaluate_the_stress(integrator, device):
    atoms = water_box(6, 7.0, 0)
    atoms.calc = _calc(_model("multipole", device), device)
    calls = _counted(atoms.calc)
    if integrator == "nvt":
        _melchionna(atoms, None).run(3)
    else:
        VelocityVerlet(atoms, 0.5 * units.fs).run(3)
    assert calls and not any(calls)


@pytest.mark.parametrize("system", ["slab", "cluster"])
def test_atoms_without_three_periodic_axes_never_evaluate_it(system, device):
    slab = system == "slab"
    atoms = rocksalt_slab(reps=2) if slab else water_cluster(3)
    model = _model("charge-only", device, slab=slab)
    for mode in ("auto", "always"):
        a = atoms.copy()
        a.calc = _calc(model, device, stress=mode)
        calls = _counted(a.calc)
        a.get_forces()
        with pytest.raises(PropertyNotImplementedError):
            a.get_stress()
        assert not any(calls)


def test_a_direct_call_evaluates_everything(device):
    calc = _calc(_model("charge-only", device), device)
    calls = _counted(calc)
    calc.calculate(water_box(6, 7.0, 0))
    assert calls == [True] and "stress" in calc.results
    assert not calc.stress_requested  # a direct call is not a request to keep
