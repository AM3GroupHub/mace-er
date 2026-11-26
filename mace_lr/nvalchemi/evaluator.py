# SPDX-License-Identifier: LGPL-3.0-or-later
# Ported from deepmd-lr (dev-md @ 3967793), deepmd_lr/nvalchemi/evaluator.py.
"""Evaluate the model across several devices: energy, forces, virial.

This is the driver an MD engine calls. It owns the partitioning, the ghost
halo, the per-device model replicas and the decision of when the halo needs
rebuilding -- and nothing else. It has no timestep, no ensemble, no
thermostat and no velocities: those belong to whoever is integrating.

Energy and forces always; the virial and stress on request, since they cost
an extra strain leaf per partition and an extra target in the charge-response
backward. The ``(energy, forces)`` return signature does not change either way,
so an integrator is unaffected by the choice.

nvalchemiops' integrators are half-step kernels with no driver of their own,
so the caller composes the loop and asks this for the force term:

    from nvalchemiops.dynamics.integrators import (
        velocity_verlet_position_update,
        velocity_verlet_velocity_finalize,
    )

    driver = DistributedEvaluator(model, atype, cell, devices=["cuda:0", "cuda:1"])
    energy, forces = driver(positions)
    for _ in range(steps):
        velocity_verlet_position_update(r, v, f, m, dt)   # Warp views
        energy, forces = driver(positions)
        velocity_verlet_velocity_finalize(v, f, m, dt)

Forces come back as a float64 torch tensor on the model's device, which
``wp.from_torch`` turns into a zero-copy Warp view -- so the trajectory never
has to leave the GPU for the integrator's sake.

There is deliberately no ASE calculator here. ASE's interface returns energy
and forces for one configuration at a time and its integrators cannot use
on-device state, which is the whole point of this path.
"""

import traceback
import warnings
from typing import (
    Any,
)

import ase.data
import numpy as np
import torch

from mace_lr.fitting.charge import PAULING_ELECTRONEGATIVITY, check_charge_filter
from mace_lr.lr.cell import inverse_3x3
from mace_lr.model.born import BORN_FORMS
from mace_lr.nvalchemi.born import (
    field_force,
    screening_factor,
)
from mace_lr.nvalchemi.driver import (
    _check_options,
    _indexed_device,
    _to_host,
    check_multipole_options,
    device_replicas,
    evaluate_partitioned,
)
from mace_lr.nvalchemi.model_api import as_engine_model
from mace_lr.nvalchemi.nlist import (
    STATUS_EDGE_OVERFLOW,
    STATUS_LEN,
    STATUS_MATRIX_OVERFLOW,
)
from mace_lr.nvalchemi.partition import (
    _pbc_flags,
    _perpendicular_widths,
    default_skin,
    partition_system,
    skin_for_node_ratio,
    whole_system,
)

__all__ = [
    "DistributedEvaluator",
    "atomic_masses",
]


#: Below this the halo is no longer what is using the memory, so backing off
#: further would trade real speed for nothing.
MIN_AUTO_SKIN = 0.1

#: Results that change sign with the charges: on the other branch of a
#: trained head the charges, dipoles, potential, field and induced moments all
#: flip together and the energy does not (``charge_sign``).
ODD_IN_CHARGE = (
    "charge",
    "dE_dq",
    "born_charge",
    "born_charge_q",
    "born_charge_dq",
    "born_charge_u",
    "dipoles",
    "quadrupoles",
    "potential",
    "field",
    "field_gradient",
    "induced_charges",
    "induced_dipoles",
)

#: Slot of the status word that the evaluator owns: a slab atom outside the
#: cell along an open axis (the list's own slots are the ``STATUS_*`` ones).
STATUS_OPEN_FACE = 2

#: How many times one call may widen the neighbour list and redo the step
#: before giving up: each widening is 1.25x, so this is a factor of about 3.
MAX_LIST_GROWTHS = 5


def _is_out_of_memory(exc: BaseException) -> bool:
    """Whether ``exc`` is a device that ran out of memory.

    Torch raises its own class; warp and the allocator behind the neighbour
    search raise a plain ``RuntimeError`` whose message is the only signal.
    """
    if isinstance(exc, torch.cuda.OutOfMemoryError | MemoryError):
        return True
    if not isinstance(exc, RuntimeError):
        return False
    text = str(exc).lower()
    return "out of memory" in text or "failed to allocate" in text


def atomic_masses(model: Any, atype: np.ndarray) -> np.ndarray:
    """Standard atomic masses in amu, ordered like ``atype``.

    A convenience for setting up an integrator: the mapping from type index
    to element is the model's own ``type_map``, so the caller does not have
    to reconstruct it.
    """
    from ase.data import atomic_masses as table
    from ase.data import atomic_numbers

    type_map = model.get_type_map()
    masses = np.array([table[atomic_numbers[name]] for name in type_map])
    return masses[np.asarray(atype, dtype=np.int64).reshape(-1)]


class _LazyNumpy(dict):
    """A result dict whose tensors become numpy arrays on first access.

    The lazy twin of :func:`~mace_lr.nvalchemi.driver.to_numpy`: the driver
    returns device tensors, and this defers each download to the moment the
    entry is actually read.

    The evaluator assembles everything on the GPU; most callers read one or
    two entries per step, if any, so converting all of them eagerly would
    reintroduce the host traffic the device gather removed. 0-d tensors become
    Python floats, exactly as :func:`~mace_lr.nvalchemi.driver.to_numpy`
    converts them.
    """

    def __getitem__(self, key):
        value = dict.__getitem__(self, key)
        if isinstance(value, torch.Tensor):
            value = _to_host(value)
            dict.__setitem__(self, key, value)
        return value

    def get(self, key, default=None):
        return self[key] if key in self else default

    def items(self):
        return [(k, self[k]) for k in self]

    def values(self):
        return [self[k] for k in self]


_VIRIAL_UNDER_FIELD = (
    "compute_virial and efield cannot be combined: the field's contribution "
    "to the stress is a separate derivation, and reporting the field-free "
    "virial under a field would be quietly wrong."
)


_VIRIAL_ISOLATED = (
    "compute_virial needs a cell to strain, and a cluster (pbc all False) has "
    "none: its box is only the neighbour list's. Run it in NVE or NVT."
)


def _checked_pbc(pbc: Any) -> tuple[bool, bool, bool]:
    """A bulk cell, a slab or a cluster: the boundaries the engine handles."""
    flags = _pbc_flags(pbc)
    if sum(flags) == 1:
        raise ValueError(
            f"pbc={list(flags)}: one periodic axis (a wire) is not supported. The "
            "engine handles a bulk cell, a slab (one open axis) and a cluster (no "
            "periodic axis)."
        )
    return flags


class DistributedEvaluator:
    """Evaluate a MACE / MACELR model over spatial partitions, one per device.

    Parameters
    ----------
    model
        A ``MACELR`` or a plain ``ScaleShiftMACE`` (or an
        :class:`~mace_lr.nvalchemi.model_api.EngineModel` wrapping one),
        already on its home device. It is never changed, so several
        evaluators, and ASE calculators, may share it. Two or more devices
        (partitions), Born charges and a field need a receptive field of one
        ``r_max`` (``EngineModel.receptive_hops == 1``: one layer, or local
        blocks for layers 2+); one device takes any depth.
    atype
        Atom types: indices into the model's ``atomic_numbers`` (sorted), i.e.
        into ``EngineModel.get_type_map()``.
    cell
        The cell ``(3, 3)``. The types are fixed
        for the life of the driver; a barostat changes the cell through
        :meth:`set_cell`.
    pbc
        Which cell axes are periodic; all three by default. One open axis is
        a slab: no periodic images along it, and the long-range term takes its
        slab form (the Yeh-Berkowitz correction). The term's PME mesh is set
        from ``cell`` as well, once, for the life of the driver. The term is
        this evaluator's own, :attr:`long_range_energy`
        (:meth:`~mace_lr.model.MACELR.long_range_energy_for`).
        A slab's atoms must stay inside the cell along the open axis; see
        :meth:`_check_open_axes`. No periodic axis is a cluster: ``cell`` is
        then never read (the atoms' own, all zero, is fine), the neighbour
        list searches its own bounding box of the atoms (fixed at the first
        search; an atom that later leaves it is clamped into an edge cell,
        which keeps the search complete), the long-range term is the direct
        erf sum over every pair (:class:`~mace_lr.lr.system.SystemIsolatedEnergy`,
        one device, no virial), and nothing is summed over images.
    long_range
        Reciprocal-space settings to adapt instead of the model's, as
        ``set_long_range`` takes them (alpha is the model's and cannot
        change). For this evaluator only.
    devices
        One device per partition. Repeats are accepted and exercise the
        partitioning arithmetic, but only distinct devices test placement.
    skin
        Halo padding beyond ``rcut``. The partitioning is reused until an atom
        has moved far enough to invalidate it, so this trades ghost work
        against how often the (host-side, serial) rebuild runs. ``"auto"``,
        the default, sizes it from the cell, the cutoff and the partition
        count -- see :func:`~mace_lr.nvalchemi.partition.default_skin`, which
        documents why a constant is the wrong answer at both ends of the size
        range. The value actually used is :attr:`skin`. An ``"auto"`` skin is
        also fitted to the device, since the geometry rule cannot see how many
        bytes a node costs: the first step measures that cost (see
        ``memory_headroom``), and a device that runs out anyway halves and caps
        the skin (see :meth:`_evaluate`). An explicit value is never overridden.
    repartition_every
        Force a rebuild every N calls regardless. ``None`` uses the skin
        criterion alone, which is exact rather than merely usually right.
    compute_born
        Also assemble Born effective charge tensors, available afterwards as
        ``results["born_charge"]`` with shape ``(natoms, 3, 3)``: the
        ``born_form`` of :mod:`mace_lr.model.born`, per edge
        (:mod:`mace_lr.nvalchemi.born`; docs/multipoles.md). The global
        total-charge projection is no obstacle: it enters the ``q_i delta``
        term, which arrives already projected; the derivative half uses the
        raw charges and is strictly local (the projection's moment is left
        out along every axis, :mod:`mace_lr.model.born`). A model with
        dipoles or induced terms also reports the parts ``born_charge_q``,
        ``born_charge_dq`` and ``born_charge_u``, whose sum is
        ``born_charge``, as :func:`mace_lr.model.born.born_charges_multipole`
        defines them. ``Z_dq`` and ``Z_u`` depend on every atom, so each
        tensor row takes one more backward through every partition.
    born_sum_rule
        Shift the Born tensors' mean so that ``Σ_i Z_i = Q I`` (default). The
        pair form obeys the rule as it is, so the shift is round-off there.
        The local ``∂P/∂r`` form leaves the projection's moment out, along
        every axis, and misses the rule by about 1e-3 e per atom; without the
        shift a neutral system in a field would feel a net force. ``False``
        reports the raw tensors.
    born_form
        The form of the Born tensors (:data:`mace_lr.model.born.BORN_FORMS`):
        ``"pair"`` (the default since 2026-11-24; form (B), qNEP's Eq. 28,
        ``q_i I + ½ Σ_{dst=i} r ⊗ g − ½ Σ_{src=i} r ⊗ g``, ``main``'s form) or
        ``"moment"`` (form (A), the local ``∂P/∂r``, the engine's from
        2026-11-11 to 2026-11-24). Form (A) misses the acoustic sum rule
        before the shift (``born_sum_rule``), so it is kept for tests and
        comparisons. Only the charge part depends on the form. The field
        force ``F_i = Z_iᵀ E`` takes the total ``Z``.
    compute_virial
        Also assemble the virial, exposed as :attr:`virial` (eV) and
        :attr:`stress` (eV/angstrom^3, ASE sign convention) after each call.
        Off by default because it costs an extra strain leaf per partition
        and an extra target in the charge-response backward.
    efield
        Uniform external field in V/angstrom, or ``None``. Adds the response
        force ``F_ib = E_a Z_iab`` to every returned force and implies
        ``compute_born``. The reported energy is left untouched: this force
        is NOT the gradient of a ``-M.E`` energy -- under periodic boundaries
        ``M`` is not even defined -- so a constant-field NVE run will not
        conserve ``E - M.E``, by construction rather than by error. Use a
        thermostat and read structure and response, not a conserved quantity.
        Rejected together with ``compute_virial``, because the field's
        contribution to the stress is a separate derivation and returning the
        field-free value would be quietly wrong.
    total_charge
        The system's total charge in e (MACELR projects the latent charges
        onto it exactly). ``0.0`` by default.
    head
        The model head to evaluate (name or index); ``None`` picks the only
        head, or ``"Default"``.
    memory_headroom
        Fraction of usable device memory the halo may be sized for, ``0.8`` by
        default. The first evaluation is a probe: it runs at the floor skin,
        measures what a node costs in bytes there, and the skin is then set to
        the largest value that fits the budget, never above what the geometry
        rule asks for. ``None`` skips the probe and the measurement, which is
        what a run that wants the geometry rule and nothing else should pass.
        The out-of-memory backoff stays either way, since a prediction can
        still be wrong when another process is sharing the device.
    edge_padding
        ``"compact"`` (default) hands the model only the real edges, which
        costs one host read per partition and step; ``"masked"`` keeps the
        neighbour list's fixed capacity with inert padding edges and reads
        nothing (refused for an interaction block whose padding would leak).
    response_mode
        ``"retain"`` (default) keeps each partition's graph until the global
        long-range step; ``"recompute"`` evaluates the charges without a graph
        first and recomputes each partition before its backward, holding one
        graph at a time (about one more forward per step, much less memory).
    report_terms
        Report ``force_short_range`` / ``force_charge_response`` (and the
        virial parts) separately, at the cost of one more backward.

    eps_inf
        High-frequency dielectric constant of the medium, default ``1.0``
        (vacuum). The reported charges and Born tensors are multiplied by
        ``sqrt(eps_inf)``: the model's Coulomb energy ``q_i q_j / (4 pi eps_0 r)``
        is the screened ``q~_i q~_j / (4 pi eps_0 eps_inf r)`` with
        ``q~ = sqrt(eps_inf) q``. The field force, built from ``Z``, scales with
        it; energies and field-free forces do not change.

    charge_sign
        The energy is bilinear in the latent charges, so a trained head sits
        on one of two exactly degenerate sign branches, and on the flipped one
        the Born tensors -- and with them the force an external field exerts
        -- point the wrong way. ``"auto"`` (default) picks, at the first
        evaluation, the sign on which the most electronegative element
        present carries a negative mean charge (the rule
        :func:`~mace_lr.fitting.charge.unflip_sign_for_reporting` and
        ``mace_lr_diagnose`` use), decided on the device without a host read,
        and keeps it for the run; ``+1``/``-1`` fix it. The reported
        ``charge``, ``dE_dq`` and ``born_charge`` -- and hence the field force
        -- carry the sign; energies and field-free forces never change. One
        element alone has no convention, and a non-zero ``total_charge`` pins
        the branch (the projection onto it breaks the ``q -> -q`` symmetry):
        the sign is then +1.

    charge_filter
        ``(c_t, delta)`` in e; ``False`` for none; None (the default) for the
        model's own ``long_range.charge_filter``, if it was trained with one.
        Charges with ``|q| <= c_t - delta`` are set exactly to zero, those
        above ``c_t + delta`` kept, with a C^3 polynomial between, and the
        total is restored on the atoms that keep charge
        (:func:`~mace_lr.fitting.charge.filter_charges`). It removes the
        small charge a model can leave on every bulk atom, which adds up over
        a thick slab. Applying it to a model trained without it changes the
        interface electrostatics that model learned. Refused with Born charges
        and fields.

    Notes
    -----
    The reciprocal sum is gathered onto one device rather than decomposed,
    because it does not survive spatial decomposition. The charge-response
    force stays partitioned: ``dq_j/dr_i`` is nonzero only within ``rcut``,
    so although the energy is long-ranged its charge derivative is short.
    """

    def __init__(
        self,
        model: Any,
        atype: np.ndarray,
        cell: np.ndarray,
        *,
        devices: list[Any],
        pbc: Any = (True, True, True),
        long_range: dict | None = None,
        skin: float | str = "auto",
        repartition_every: int | None = None,
        compute_virial: bool = False,
        compute_born: bool = False,
        efield: Any = None,
        total_charge: float = 0.0,
        head: Any = None,
        eps_inf: float = 1.0,
        memory_headroom: float | None = 0.8,
        born_sum_rule: bool = True,
        born_form: str = "pair",
        charge_filter: Any = None,
        edge_padding: str = "compact",
        response_mode: str = "retain",
        report_terms: bool = False,
        charge_sign: float | str = "auto",
    ) -> None:
        self._parse_options(devices, charge_sign, skin, memory_headroom)
        model = as_engine_model(model, head)
        _check_options(model, edge_padding, response_mode)
        self.edge_padding = edge_padding
        self.response_mode = response_mode
        self.report_terms = bool(report_terms)
        self._cell_host = np.asarray(cell, dtype=np.float64).reshape(3, 3)
        self._cell_host_stale = False
        #: Bumped by every cell change, host or device path, so that a
        #: :class:`~mace_lr.nvalchemi.thermo.Thermo` can tell whether the
        #: cell is still the one it set without comparing host copies.
        self.cell_version = 0
        self._skin_stale = False
        self.pbc = _checked_pbc(pbc)
        #: No periodic axis: the isolated sum, one device, no virial.
        self.isolated = not any(self.pbc)
        self._set_model(model, long_range, devices)
        self._set_physics(
            compute_virial, compute_born, efield, total_charge, charge_filter, eps_inf
        )
        #: Whether the Born tensors obey ``Σ_i Z_i = Q I`` (class docstring).
        self.born_sum_rule = bool(born_sum_rule)
        if born_form not in BORN_FORMS:
            raise ValueError(
                f"born_form must be one of {BORN_FORMS}, got {born_form!r}"
            )
        #: The form of the Born tensors' charge part (class docstring).
        self.born_form = born_form
        #: The model's device: the results are assembled and the forces kept here.
        self.home = next(model.parameters()).device
        self.atype = np.asarray(atype, dtype=np.int64).reshape(-1)
        n_types = len(model.get_type_map())
        if self.atype.size and (self.atype.min() < 0 or self.atype.max() >= n_types):
            raise ValueError(
                f"atype must index the model's type map {model.get_type_map()}, got "
                f"values {sorted(set(self.atype.tolist()))}"
            )
        self._sign_atoms = self._charge_sign_atoms()
        model.check_supported(len(self.devices), born=self.compute_born)
        self._set_device_buffers()
        self._set_halo(skin, memory_headroom, repartition_every)

        # One deepcopy per non-home device, held for the life of the driver
        # rather than rebuilt per call.
        self._replicas = device_replicas(model, self.devices)
        self._partitions = None
        self._reference_positions = None
        self._calls_since_rebuild = 0
        #: The halo the current partitions were built with, and the cell and
        #: per-atom fold images they were built in (see :meth:`_needs_rebuild`).
        self._halo_skin = 0.0
        self._images = None
        self._reach = 0.0

        self.rebuild_count = 0
        #: Completed evaluations. Several MD objects may share this evaluator,
        #: one after another, and all of them view the same forces buffer; a
        #: Thermo compares this count with the one it saw at its own last
        #: evaluation to know whether the forces are still its own.
        self.calls = 0
        self.results: dict[str, Any] = {}
        self.virial: np.ndarray | None = None
        self._virial_dev: torch.Tensor | None = None
        self.forces = torch.zeros(
            (len(self.atype), 3), dtype=torch.float64, device=self.home
        )

    def _parse_options(
        self, devices: list[Any], charge_sign: Any, skin: Any, memory_headroom: Any
    ) -> None:
        """Refuse malformed options before anything is built; keep the sign."""
        if not devices:
            raise ValueError("DistributedEvaluator needs at least one device")
        if isinstance(charge_sign, str):
            if charge_sign != "auto":
                raise ValueError(
                    f"charge_sign must be 'auto', 1 or -1, got {charge_sign!r}"
                )
        elif isinstance(charge_sign, bool) or float(charge_sign) not in (1.0, -1.0):
            raise ValueError(
                f"charge_sign must be 'auto', 1 or -1, got {charge_sign!r}"
            )
        #: ``"auto"`` or the fixed sign (see the class docstring).
        self.charge_sign_setting: float | str = (
            charge_sign if charge_sign == "auto" else float(charge_sign)
        )
        self._charge_sign_t: Any = (
            None if charge_sign == "auto" else self.charge_sign_setting
        )
        if isinstance(skin, str):
            if skin != "auto":
                raise ValueError(f"skin must be a number or 'auto', got {skin!r}")
        elif skin < 0:
            raise ValueError(f"skin must be non-negative, got {skin}")
        if memory_headroom is not None and not 0.0 < memory_headroom <= 1.0:
            raise ValueError(
                f"memory_headroom must be in (0, 1], got {memory_headroom}"
            )

    def _set_model(
        self, model: Any, long_range: dict | None, devices: list[Any]
    ) -> None:
        """The long-range term for this cell and boundary, the model, and the
        devices it runs on."""
        # The term holds no weights, so this evaluator builds its own: its pbc
        # picks the 3D or the slab sum, its cell the PME mesh. The mesh is
        # fixed here for the life of the driver, so the small cell changes of
        # a barostat keep the energy smooth. The model is left alone: another
        # evaluator built from it, for another cell or boundary, would
        # otherwise change the term under this one.
        #: The long-range term this evaluator evaluates, or None for a model
        #: without one.
        self.long_range_energy = None
        if model.has_long_range:
            self.long_range_energy = model.long_range_energy_for(
                self.cell, self.pbc, long_range
            )
        elif long_range is not None:
            raise ValueError(
                f"long_range= needs the long-range term, but {model.no_long_range_reason}"
            )
        if self.long_range_energy is not None:
            # The cell is validated here and in `set_cell`, on the host; the
            # term's own per-call check would read the device every step.
            self.long_range_energy.check_cell = False
        self.model = model
        # A bare "cuda" means the current device; spelled out here so the
        # list, the partition views and the model agree on one device object.
        self.devices = [_indexed_device(d) for d in devices]
        #: One device and the GPU-direct list: the node set is the system
        #: itself, periodic through the list's image shifts, and nothing is
        #: partitioned, probed or rebuilt
        #: (:func:`~mace_lr.nvalchemi.partition.whole_system`).
        self._whole_system = len(self.devices) == 1
        #: Slab axes whose faces atoms must stay inside. A cluster has none:
        #: nothing is summed over images, and its neighbour list searches its
        #: own bounding box (an atom past it is clamped into an edge cell,
        #: which keeps the search complete).
        self._open_axes = (
            [] if self.isolated else [k for k in range(3) if not self.pbc[k]]
        )
        self._check_cell(self.cell)
        if self.isolated and len(self.devices) > 1:
            raise ValueError(
                "a cluster (pbc all False) runs on one device: its long-range "
                "sum runs over every pair and does not partition"
            )

    def _set_physics(
        self,
        compute_virial: bool,
        compute_born: bool,
        efield: Any,
        total_charge: float,
        charge_filter: Any,
        eps_inf: float,
    ) -> None:
        """What an evaluation computes besides energy and forces, and for which
        total charge, field, filter and screening."""
        model = self.model
        self.compute_virial = bool(compute_virial)
        if self.isolated and self.compute_virial:
            raise ValueError(_VIRIAL_ISOLATED)
        #: Also assemble Born effective charge tensors, exposed as
        #: ``results['born_charge']`` ``(natoms, 3, 3)``. Costs one extra
        #: backward pass per partition; needed for MD in a field.
        self.compute_born = bool(compute_born)
        #: Uniform external field in V/angstrom, or None. See the class
        #: docstring: the force it adds is a local response, not the gradient
        #: of a field energy.
        self.efield = (
            None if efield is None else np.asarray(efield, dtype=np.float64).reshape(3)
        )
        if self.efield is not None:
            if not model.has_long_range:
                raise ValueError(
                    "an external field needs Born effective charges, which "
                    f"need the charge head -- {model.no_long_range_reason}, so "
                    "it predicts no charges."
                )
            if self.compute_virial:
                raise ValueError(_VIRIAL_UNDER_FIELD)
            # The field force is built from Z, so Z has to be assembled.
            self.compute_born = True
        self.total_charge = float(total_charge)
        self.head = model.head_name
        #: ``(c_t, delta)`` or None; see the class docstring. Absent, the
        #: model's own (``long_range.charge_filter``); ``False``, none.
        self.charge_filter = (
            model.trained_charge_filter
            if charge_filter is None
            else check_charge_filter(charge_filter)
        )
        if self.charge_filter is not None:
            if not model.has_long_range:
                raise ValueError(
                    f"charge_filter needs the long-range term, but {model.no_long_range_reason}"
                )
            if self.compute_born:
                raise ValueError(
                    "charge_filter cannot be combined with Born charges or an "
                    "efield yet: the Born tensor is built from unfiltered charges"
                )
        #: High-frequency dielectric constant. ``results['charge']`` and
        #: ``results['born_charge']`` -- and therefore the field force -- are
        #: scaled by sqrt(eps_inf); energies and field-free forces are not.
        #: Validated here so a typo fails at construction, not mid-run.
        screening_factor(eps_inf)
        self.eps_inf = float(eps_inf)
        if model.has_long_range and model.has_multipoles:
            check_multipole_options(self.compute_born, self.eps_inf, self.response_mode)

    def _charge_sign_atoms(self) -> torch.Tensor | None:
        """Atoms of the most electronegative element present: the ``"auto"``
        sign is read off their mean charge at the first evaluation (device
        only). None when there is no sign to choose."""
        present = sorted(set(self.atype.tolist()))
        # A net charge pins the branch: the projection onto Q breaks the q -> -q
        # symmetry, so "auto" flips nothing there.
        if not (
            self.charge_sign_setting == "auto"
            and self.model.has_long_range
            and len(present) >= 2
            and self.total_charge == 0.0
        ):
            return None
        type_map = self.model.get_type_map()
        target = max(
            present,
            key=lambda t: PAULING_ELECTRONEGATIVITY.get(
                ase.data.atomic_numbers[type_map[t]], 0.0
            ),
        )
        return torch.as_tensor(np.flatnonzero(self.atype == target), device=self.home)

    def _set_device_buffers(self) -> None:
        """What a step reads on the home device: the total charge, the types,
        the cell and its inverse, and the pinned ring the cell goes up through."""
        self._total_charge_dev = torch.full(
            (1,), self.total_charge, dtype=torch.float64, device=self.home
        )
        #: The cell and its inverse on the home device. A barostat replaces
        #: the cell every step; the copies go through pinned memory with
        #: `non_blocking`, a ring of four slots so a copy still in flight is
        #: never overwritten, instead of a pageable upload that stalls the host.
        self._cell_dev = torch.as_tensor(
            self.cell, dtype=torch.float64, device=self.home
        )
        self._cell_inv_dev = torch.as_tensor(
            self._cell_inverse(), dtype=torch.float64, device=self.home
        )
        self._reference_cell_dev: torch.Tensor | None = None
        self._pinned = (
            torch.empty((4, 2, 3, 3), dtype=torch.float64).pin_memory()
            if self.home.type == "cuda"
            else None
        )
        self._pin_slot = 0
        if self.long_range_energy is not None:
            # The k-vectors follow the cell, which only `set_cell` changes.
            self.long_range_energy.set_k_vectors(self._cell_dev)

    def _set_halo(
        self,
        skin: float | str,
        memory_headroom: float | None,
        repartition_every: int | None,
    ) -> None:
        """The halo skin, its memory ceiling and probe, and the rebuild period."""
        self.repartition_every = repartition_every
        #: Whether the caller asked for the geometry rule. Kept because the
        #: rule reads the cell, and `set_cell` can replace it mid-run: under a
        #: barostat a contraction would otherwise keep a skin that no longer
        #: honours the halo bound, and an expansion would keep one too small
        #: to buy the rebuild reduction it was chosen for.
        self._skin_is_auto = isinstance(skin, str)
        self._rcut = float(self.model.get_rcut())
        #: A ceiling the geometry rule may not exceed, lowered every time a
        #: device runs out of memory. Infinite until that happens, so a run
        #: that fits pays nothing for this.
        self._skin_cap = float("inf")
        #: How often the halo has been given back to free memory.
        self.skin_backoffs = 0
        self.list_growths = 0
        #: Fraction of usable device memory the halo may be sized for, or
        #: ``None`` to skip the measurement entirely.
        self.memory_headroom = (
            None if memory_headroom is None else float(memory_headroom)
        )
        #: Bytes the footprint costs per node, filled in by the probe step.
        self.bytes_per_node: float | None = None
        self.skin = self._auto_skin() if self._skin_is_auto else float(skin)
        #: Whether the first evaluation is still the probe. It runs at the
        #: floor skin, which is the smallest halo there is, so that the step
        #: that measures the footprint is also the one least likely to fail.
        # No probe on one device with the GPU list: the node count is the
        # atom count whatever the skin, so there is no halo to size.
        self._probe_pending = (
            self._skin_is_auto
            and not self._whole_system
            and self.memory_headroom is not None
            and any(torch.device(d).type == "cuda" for d in self.devices)
        )
        if self._probe_pending:
            self.skin = min(self.skin, MIN_AUTO_SKIN)

    @property
    def n_atoms(self) -> int:
        return len(self.atype)

    @property
    def cell(self) -> np.ndarray:
        """The cell ``(3, 3)``, lattice vectors as rows: the host copy.

        Under a barostat the device leads (:meth:`set_cell_device`) and this
        copy is refreshed on demand, which costs the one read of the device
        a log row, a checkpoint or a repartition then makes; a step reads
        nothing.
        """
        if self._cell_host_stale:
            self._cell_host = self._cell_dev.detach().cpu().numpy().reshape(3, 3)
            self._cell_host_stale = False
        return self._cell_host

    @cell.setter
    def cell(self, value) -> None:
        self._cell_host = np.asarray(value, dtype=np.float64).reshape(3, 3)
        self._cell_host_stale = False

    @property
    def virial_dev(self) -> torch.Tensor | None:
        """The last virial as a ``(3, 3)`` device tensor (``None`` without
        ``compute_virial``): what a barostat's pressure kernel should read,
        instead of re-uploading :attr:`virial`."""
        return self._virial_dev

    @property
    def volume(self) -> float:
        return abs(float(np.linalg.det(self.cell)))

    @property
    def stress(self) -> np.ndarray | None:
        """Stress in eV/angstrom^3, ``-virial / volume`` as ASE defines it.

        ``None`` until a call has run with ``compute_virial``.
        """
        if self.virial is None:
            return None
        return -self.virial / self.volume

    def masses(self) -> np.ndarray:
        """Standard masses for this system, in amu."""
        return atomic_masses(self.model, self.atype)

    def clear_results(self) -> None:
        """Discard a failed evaluation without rebinding the shared force buffer."""
        self.results.clear()
        self.virial = None
        self._virial_dev = None
        self.forces.fill_(float("nan"))

    def set_compute_virial(self, flag: bool) -> None:
        """Switch the virial on or off for the evaluations that follow.

        One evaluator can then carry a relaxation and an NVT stage without
        paying for the virial, and an NPT stage with it, instead of a second
        evaluator copying the model onto every device again. Refused under a
        field, for the reason the constructor refuses the combination. The
        first-step memory probe did not price the virial; should switching it
        on outgrow a device, the out-of-memory backoff shrinks the skin.
        """
        flag = bool(flag)
        if flag and self.efield is not None:
            raise ValueError(_VIRIAL_UNDER_FIELD)
        if flag and self.isolated:
            raise ValueError(_VIRIAL_ISOLATED)
        self.compute_virial = flag
        if not flag:
            self.virial = None
            self._virial_dev = None

    def _auto_skin(self) -> float:
        """The geometry rule, never above a ceiling memory has forced on us.

        The rule sizes the halo from the cell, the cutoff and the partition
        count, because those are what decide how much ghost work a skin buys
        and how often the rebuild runs. What it cannot see is how many bytes a
        node costs: that is a property of the model -- e3nn MACE holds several
        times what it holds with cuEquivariance kernels -- and of the step, so no geometric rule can predict it. Memory therefore enters
        as a cap set by measurement: the first-step probe
        (:meth:`_fit_skin_to_memory`), lowered again whenever a device runs out.
        """
        if self.isolated:
            # One device, the list searched afresh every step: no halo, no skin.
            return 0.0
        return min(
            default_skin(self.cell, self._rcut, len(self.devices)), self._skin_cap
        )

    def _cell_inverse(self) -> np.ndarray:
        """``inv(cell)`` on the host; the identity for a cluster, whose cell
        (possibly all zero) nothing reads: the list has its own box and no
        open-face check runs."""
        if self.isolated:
            return np.eye(3)
        return np.linalg.inv(self.cell)

    def _check_cell(self, cell: np.ndarray) -> None:
        """Refuse a cell the engine cannot use, before anything stores it: a
        degenerate one, and on one device a left-handed one (nvalchemiops'
        cell list refuses it). A cluster's cell is never read."""
        if self.isolated:
            return
        det = np.linalg.det(cell)
        if not np.isfinite(det) or abs(det) <= 0:
            raise ValueError("the cell is degenerate (zero volume)")
        if self._whole_system and det <= 0.0:
            raise ValueError(
                "the cell is left-handed or degenerate (det <= 0); nvalchemiops' "
                "cell list refuses it. Swap two lattice vectors."
            )

    def set_cell(self, cell: Any) -> None:
        """Replace the cell, keeping the partitioning while it still holds.

        A barostat deforms the cell a little every step. The partitions keep
        their nodes -- the same atoms and lattice images -- and re-express the
        images' offsets in the new cell (:meth:`Partition.set_cell`); the
        Verlet bound in :meth:`_needs_rebuild` counts the cell's change as well
        as the atoms', so a small deformation costs no repartition and a large
        one rebuilds at the next call.

        An ``"auto"`` skin is recomputed for the next rebuild, since the rule
        is a function of the cell; the current halo keeps the skin it was
        built with. An explicitly chosen skin is the caller's and is left
        alone.
        """
        cell = np.asarray(cell, dtype=np.float64).reshape(3, 3)
        self._check_cell(cell)
        self.cell = cell
        self._upload_cell()
        self.cell_version += 1
        if self.long_range_energy is not None:
            self.long_range_energy.set_k_vectors(self._cell_dev)
        for part in self._partitions or ():
            part.set_cell(self.cell, device_cell=self._cell_dev)
        for nlist, _device in self._lists():
            nlist.cell_changed_device()
        if self._skin_is_auto:
            self.skin = self._auto_skin()
            self._skin_stale = False

    def set_cell_device(self, cell: torch.Tensor) -> None:
        """Replace the cell from a device tensor, reading nothing back.

        The barostats' path: the cell they integrate lives on the device and
        changes every step. This copies it device-to-device into the
        evaluator's cell, inverts it there, re-expresses the partitions' images
        and the long-range term's k-vectors on the device, and leaves the host
        copy stale: :attr:`cell` refreshes it when something on the host asks.
        An ``"auto"`` skin is recomputed at the next rebuild rather than here.
        The neighbour list refreshes its search radius on the device at the
        next search, using the new cell and bin counts.
        """
        h = cell.detach().to(device=self.home, dtype=torch.float64).reshape(3, 3)
        self._cell_dev.copy_(h)
        if not self.isolated:
            self._cell_inv_dev.copy_(inverse_3x3(self._cell_dev))
        self._cell_host_stale = True
        self.cell_version += 1
        self._skin_stale = self._skin_is_auto
        if self.long_range_energy is not None:
            self.long_range_energy.set_k_vectors(self._cell_dev)
        for part in self._partitions or ():
            part.set_cell_device(self._cell_dev)
        for nlist, _device in self._lists():
            nlist.cell_changed_device()

    def _upload_cell(self) -> None:
        """The host cell and its inverse onto the home device, without a stall."""
        inverse = self._cell_inverse()
        if self._pinned is None:
            self._cell_dev.copy_(torch.as_tensor(self.cell))
            self._cell_inv_dev.copy_(torch.as_tensor(inverse))
            return
        slot = self._pinned[self._pin_slot]
        self._pin_slot = (self._pin_slot + 1) % self._pinned.shape[0]
        slot[0].copy_(torch.from_numpy(self.cell))
        slot[1].copy_(torch.from_numpy(inverse))
        self._cell_dev.copy_(slot[0], non_blocking=True)
        self._cell_inv_dev.copy_(slot[1], non_blocking=True)

    def _needs_rebuild(self, positions: torch.Tensor) -> bool:
        """Standard Verlet criterion on the cached halo.

        The halo covers ``rcut + skin``, and two atoms approaching each other
        can each contribute, so the pair separation shrinks by up to twice
        the largest displacement. Rebuilding once that exceeds the skin keeps
        every real neighbour inside the halo.
        """
        if self._partitions is None or self._reference_positions is None:
            return True
        if (
            self.repartition_every is not None
            and self._calls_since_rebuild >= self.repartition_every
        ):
            return True
        if self._whole_system:
            # Searched afresh every step: nothing can go stale.
            return False
        # Raw displacement, not minimum image, on purpose. The halo was built
        # around each atom's folded position at the last rebuild; a caller that
        # wraps an atom moves it by a lattice vector, and a minimum-image check
        # would call that no motion and keep a halo built around the old image.
        # A node moves by df_i + S dH: folded atom motion plus its image's
        # share of the cell deformation. Include one extra lattice step for
        # images just outside the halo. The Frobenius norm bounds ||dH||_2
        # without a decomposition.
        moved = positions - self._reference_positions
        dh = self._cell_dev - self._reference_cell_dev
        moved = moved - self._images @ dh.to(moved.dtype)
        drift = moved.norm(dim=1).max() + self._reach * dh.norm()
        # The one host read the halo needs: a bool, not the positions.
        return bool(2.0 * drift > self._halo_skin)

    def _check_open_axes(self, coord: np.ndarray) -> None:
        """Keep every atom inside the cell along an open axis.

        Nothing folds an open axis, but the reciprocal sum is still taken over
        the whole cell, so an atom that crossed a face would be summed as its
        image at the opposite face, across the vacuum. An atom moves less than
        half the skin before the next rebuild, so being that far inside the
        faces now keeps it inside until then.
        """
        if not self._open_axes:
            return
        depth, i, k = self._open_face_depth(coord)
        margin = 0.5 * self.skin
        if depth < margin:
            raise ValueError(
                f"atom {i} is {depth:.2f} A inside a face of the cell "
                f"along the open axis {k}, and must stay {margin:.2f} A "
                "inside (half the skin): past the face the long-range sum "
                "would put it across the vacuum. Give the slab more vacuum, "
                "e.g. read_structure(..., vacuum=30.0)."
            )

    def _open_face_depth(self, coord: np.ndarray) -> tuple[float, int, int]:
        """The atom nearest a face along an open axis: ``(depth, atom, axis)``,
        the depth in angstrom inside the cell (negative outside it)."""
        frac = coord @ np.linalg.inv(self.cell)
        widths = _perpendicular_widths(self.cell)
        worst = None
        for k in self._open_axes:
            depth = np.minimum(frac[:, k], 1.0 - frac[:, k]) * widths[k]
            i = int(np.argmin(depth))
            if worst is None or depth[i] < worst[0]:
                worst = (float(depth[i]), i, k)
        return worst

    def _rebuild(self, tracked: torch.Tensor) -> None:
        """Re-partition at the current skin and restart the displacement clock."""
        if self._skin_stale:
            # Deferred from `set_cell_device`: the rule reads the host cell,
            # and a rebuild reads the host anyway.
            self.skin = self._auto_skin()
            self._skin_stale = False
        if self._whole_system:
            # Nothing to partition and nothing to copy to the host: the one
            # node set is the system, built once; a forced "rebuild"
            # (`repartition_every`) only restarts the counters.
            if self._partitions is None:
                self._partitions = [whole_system(self.n_atoms, self.pbc, self.cell)]
            self._reference_positions = tracked
            self._calls_since_rebuild = 0
            self.rebuild_count += 1
            return
        # The only host copy of the coordinates: the spatial decomposition is
        # a numpy/scipy routine, and it runs only when the skin says so.
        host = tracked.cpu().numpy()
        self._check_open_axes(host)
        self._partitions = partition_system(
            host,
            self.cell,
            self._rcut,
            len(self.devices),
            pbc=self.pbc,
            skin=self.skin,
        )
        self._reference_positions = tracked.clone()
        self._reference_cell_dev = self._cell_dev.clone()
        self._halo_skin = self.skin
        # Every atom is owned once, and its owned node is its fold image undone.
        images = np.zeros((self.n_atoms, 3))
        for part in self._partitions:
            images[part.owned] = -part.owned_image
        self._images = torch.as_tensor(images, dtype=torch.float64, device=self.home)
        shifts = [
            part.ghost_image + images[part.ghost]
            for part in self._partitions
            if len(part.ghost)
        ]
        widest = max(
            (float(np.linalg.norm(s, axis=1).max()) for s in shifts), default=0.0
        )
        self._reach = widest + np.sqrt(3.0)
        self._calls_since_rebuild = 0
        self.rebuild_count += 1

    def _nodes_per_device(self) -> dict[torch.device, int]:
        """How many nodes each device is holding under the current halo."""
        nodes: dict[torch.device, int] = {}
        for part, device in zip(self._partitions, self.devices, strict=True):
            key = torch.device(device)
            nodes[key] = nodes.get(key, 0) + int(part.n_node)
        return nodes

    def _fit_skin_to_memory(self) -> None:
        """Choose the halo the device can actually hold, from one measurement.

        The geometry rule knows how many *nodes* a skin costs but not what a
        node costs in bytes, and that coefficient depends on the model, its
        dtype and kernels. So it is measured rather than assumed. The probe
        step runs at the floor skin, the smallest halo there is; its peak
        allocation divided by its node count is the coefficient, and the
        footprint is linear in the node count to better than a percent across
        sizes and skins, which is what makes the extrapolation to another skin
        sound.

        Density is what turns a skin into a node count, and it enters through
        the node count this step actually *counted* rather than through
        ``N/V``: for a slab, an interface or anything with a void, the counted
        occupancy is right where a uniform density is not.

        The budget is a fraction of what this process could hold on the device
        -- free memory plus what its own allocator is already caching -- so a
        co-tenant process is accounted for. The result is only ever a ceiling:
        the geometry rule still decides the skin whenever memory is not the
        binding constraint, which on a half-empty device it never is.
        """
        nodes = self._nodes_per_device()
        ratios = []
        for device, count in nodes.items():
            if device.type != "cuda" or count == 0:
                continue
            peak = float(torch.cuda.max_memory_allocated(device))
            if peak <= 0.0:
                continue
            free, _total = torch.cuda.mem_get_info(device)
            usable = float(free) + float(torch.cuda.memory_reserved(device))
            ratios.append(self.memory_headroom * usable / peak)
            self.bytes_per_node = max(self.bytes_per_node or 0.0, peak / count)
        if not ratios:
            return
        affordable = skin_for_node_ratio(
            self.cell,
            self._rcut,
            len(self.devices),
            min(ratios),
            skin_from=self.skin,
        )
        wanted = default_skin(self.cell, self._rcut, len(self.devices))
        if affordable < wanted:
            warnings.warn(
                f"the halo the geometry rule asks for ({wanted:.2f} A) does not "
                f"fit in {self.memory_headroom:.0%} of this device's memory at "
                f"{self.bytes_per_node / 1024:.0f} kB per node, so it is capped "
                f"at {max(affordable, MIN_AUTO_SKIN):.2f} A. response_mode='recompute' "
                f"or more partitions would buy the halo back.",
                RuntimeWarning,
                stacklevel=3,
            )
        self._skin_cap = min(self._skin_cap, max(affordable, MIN_AUTO_SKIN))

    def _evaluate(self, tracked: torch.Tensor) -> dict[str, Any]:
        """One evaluation, giving the halo back if a device runs out of memory.

        The halo is the one part of the footprint this object chooses, and the
        geometry rule chooses it blind to bytes: it grants the same 25 % of
        extra nodes whatever each node costs.

        The first-step probe predicts the footprint from a measured cost per
        node; this is the net under it, and it needs no prediction at all:
        on an out-of-memory the skin is halved, the decomposition rebuilt and
        the step retried, and the new value becomes a ceiling the geometry
        rule may not climb back over -- including through ``set_cell`` under a
        barostat. A run with memory to spare never enters this path.

        An explicitly chosen skin is the caller's and is never overridden; so
        is a skin already down at :data:`MIN_AUTO_SKIN`, where the halo is no
        longer what is filling the device.

        Expect it to overshoot by one halving. Measured at 41,472 atoms with
        the allocator capped between the two footprints, the retry took two
        reductions (3.34 -> 1.67 -> 0.84 A) where a fresh process fits at
        1.67: the retry runs in an allocator that has already been fragmented
        by the failed step, and a collection before it does not change that.
        The cap is one-way, so a run pays this once and keeps the smaller
        halo; forces are unaffected (2e-6 eV/A against an unconstrained run,
        which is the nondeterminism floor).
        """
        # The retry runs after the `except` block on purpose: leaving it unbinds
        # `exc`, which frees the failed step's traceback -- and every tensor its
        # frames hold -- before `empty_cache()` is asked to hand memory back.
        while True:
            try:
                return evaluate_partitioned(
                    self.model,
                    tracked,
                    self.atype,
                    self._cell_dev,
                    n_partitions=len(self.devices),
                    devices=self.devices,
                    partitions=self._partitions,
                    replicas=self._replicas,
                    compute_virial=self.compute_virial,
                    compute_born=self.compute_born,
                    born_sum_rule=self.born_sum_rule,
                    born_form=self.born_form,
                    total_charge=self.total_charge,
                    total_charge_device=self._total_charge_dev,
                    eps_inf=self.eps_inf,
                    pbc=self.pbc,
                    long_range_energy=self.long_range_energy,
                    charge_filter=self.charge_filter,
                    edge_padding=self.edge_padding,
                    response_mode=self.response_mode,
                    report_terms=self.report_terms,
                )
            except Exception as exc:
                if (
                    not _is_out_of_memory(exc)
                    or not self._skin_is_auto
                    or self._whole_system
                ):
                    # On one device there is no halo to give back.
                    raise
                if self.skin <= MIN_AUTO_SKIN:
                    warnings.warn(
                        f"out of memory with the halo already at its floor "
                        f"({self.skin:.2f} A) after {self.skin_backoffs} "
                        f"reduction(s): the halo is not what is filling the "
                        f"device. Fewer atoms per device, response_mode='recompute', float32 or "
                        f"more partitions are the levers left.",
                        RuntimeWarning,
                        stacklevel=3,
                    )
                    raise
                # The traceback holds every frame of the failed forward, and
                # every frame holds tensors. Dropping them is what makes the
                # memory the retry needs available again.
                traceback.clear_frames(exc.__traceback__)
                shrunk = max(0.5 * self.skin, MIN_AUTO_SKIN)
            self._skin_cap = shrunk
            self.skin = shrunk
            self.skin_backoffs += 1
            torch.cuda.empty_cache()
            self._rebuild(tracked)
            warnings.warn(
                f"a device ran out of memory, so the halo skin was reduced to "
                f"{shrunk:.2f} A and the step retried; the geometry rule will "
                f"not exceed that for the rest of this run. Pass an explicit "
                f"`skin=` to take the decision yourself.",
                RuntimeWarning,
                stacklevel=3,
            )

    def __call__(self, positions: Any) -> tuple[float, torch.Tensor]:
        """Energy in eV and forces in eV/angstrom at ``positions``.

        ``positions`` may be a torch tensor -- including the one an integrator
        is mutating in place -- or anything ``np.asarray`` accepts. The
        returned tensor is reused between calls, so copy it if you need to
        keep a previous step's forces.

        With ``compute_virial``, :attr:`virial` and :attr:`stress` are also
        refreshed. They are not returned, so the ``(energy, forces)``
        signature an integrator consumes stays the same either way.
        """
        if isinstance(positions, torch.Tensor):
            tracked = positions.detach().to(device=self.home, dtype=torch.float64)
        else:
            tracked = torch.as_tensor(
                np.asarray(positions, dtype=np.float64).reshape(-1, 3),
                device=self.home,
            )
        if tracked.shape != (self.n_atoms, 3):
            raise ValueError(
                f"expected positions of shape {(self.n_atoms, 3)}, "
                f"got {tuple(tracked.shape)}"
            )

        if self._probe_pending:
            # A clean peak for the probe: this object's own first step, not
            # whatever else has run in this process. The one side effect the
            # measurement has, and it happens once.
            for device in {torch.device(d) for d in self.devices}:
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)

        if self._needs_rebuild(tracked):
            self._rebuild(tracked)
        self._calls_since_rebuild += 1

        out = self._evaluate(tracked)
        # The one download of the step: energy, the device status word and,
        # when asked for, the virial, in a single small copy. A list that
        # overflowed a buffer truncated the graph, so that step is redone
        # after the buffer has grown; this happens on the first steps of a
        # run, if at all, and the growth is kept.
        for _ in range(MAX_LIST_GROWTHS):
            energy, flags, virial = self._readback(out, tracked)
            if not (flags[STATUS_MATRIX_OVERFLOW] or flags[STATUS_EDGE_OVERFLOW]):
                break
            self._grow_lists()
            warnings.warn(
                "a neighbour-list buffer was too small for this step; it was "
                "widened and the step repeated",
                RuntimeWarning,
                stacklevel=2,
            )
            out = self._evaluate(tracked)
        else:
            raise RuntimeError(
                f"the neighbour list overflowed {MAX_LIST_GROWTHS} times in one "
                "step; the system's density is not what the list was sized for"
            )
        # After the overflow check: a truncated graph's charges must not
        # decide the "auto" sign for the rest of the run.
        self._apply_charge_sign(out)
        if flags[STATUS_OPEN_FACE]:
            self._raise_open_face(tracked)

        if self._probe_pending:
            self._probe_pending = False
            self._fit_skin_to_memory()
            self.skin = self._auto_skin()
            # The probe ran on the floor skin; the halo the rest of the run
            # wants is a different one, so the decomposition is rebuilt on the
            # next call rather than kept.
            self._reference_positions = None
        # Results stay on the device; `_LazyNumpy` hands out numpy on access,
        # so a caller that reads `results["charge"]` pays for that copy and a
        # caller that reads nothing pays for none.
        self.results = _LazyNumpy(out)
        self.virial = virial
        self._virial_dev = out.get("virial")
        # INVARIANT: this writes INTO the preallocated buffer and never
        # rebinds `self.forces`, so a warp view taken once stays live for the
        # life of the object -- which is what lets `Thermo` bind it a single
        # time instead of rewrapping every step. Turning either this or the
        # `+=` below into an assignment would silently freeze the forces every
        # MD driver sees. `tests/test_thermo.py` pins the pointer.
        self.forces.copy_(out["force"].to(device=self.home, dtype=torch.float64))
        if self.efield is not None:
            # Through `field_force`, the one definition of which index of Z
            # contracts with E.
            born = out["born_charge"].to(device=self.home, dtype=torch.float64)
            response = field_force(born, self.efield)
            self.forces += response
            # Kept separately so a caller can watch the field term without
            # re-deriving it, and so `out["force"]` stays the field-free force.
            # A tensor, like the rest: downloaded only if read.
            self.results["field_force"] = response
        self.calls += 1
        return energy, self.forces

    # ------------------------------------------------------------ the readback

    def _lists(self):
        """The GPU neighbour lists the partitions hold, with their devices."""
        if self._partitions is None:
            return
        for part, device in zip(self._partitions, self.devices, strict=True):
            nlist = part.neighbor_list_on(device)
            if nlist is not None:
                yield nlist, device

    @property
    def list_resizes(self) -> int:
        """How often a neighbour list's buffers were resized (host syncs)."""
        return sum(nlist.resizes for nlist, _ in self._lists())

    def _device_status(self, tracked: torch.Tensor) -> torch.Tensor:
        """The step's status word on the home device: the lists' flags OR-ed
        together, plus the evaluator's own open-face check."""
        flags = torch.zeros(STATUS_LEN, dtype=torch.int64, device=self.home)
        for nlist, _device in self._lists():
            flags |= nlist.status.to(self.home)
        if self._whole_system and self._open_axes:
            # Nothing folds an open axis, and the reciprocal sum is taken over
            # the whole cell: an atom past a face would be summed as its image
            # at the opposite face, across the vacuum. The halo path checks
            # this on the host at every rebuild; here it is checked on the
            # device at every step and read back with the energy.
            frac = tracked @ self._cell_inv_dev
            open_frac = frac[:, self._open_axes]
            outside = ((open_frac < 0.0) | (open_frac > 1.0)).any()
            flags[STATUS_OPEN_FACE : STATUS_OPEN_FACE + 1] |= outside.to(
                torch.int64
            ).reshape(1)
        return flags

    @property
    def charge_sign(self) -> float | None:
        """The sign the reported charges carry: ``+1`` or ``-1`` once known;
        ``None`` before the first evaluation under ``"auto"``, and for a
        model without charges."""
        sign = self._charge_sign_t
        return None if sign is None else float(sign)

    def _apply_charge_sign(self, out: dict) -> None:
        """Put the results odd in the charges (:data:`ODD_IN_CHARGE`) on the
        conventional branch."""
        if out.get("charge") is None:
            return
        sign = self._charge_sign_t
        if sign is None:
            if self._sign_atoms is None:
                sign = 1.0
            else:
                charge = out["charge"]
                mean = charge.index_select(0, self._sign_atoms).mean()
                sign = torch.where(mean > 0, -1.0, 1.0).to(charge.dtype)
            self._charge_sign_t = sign
        if isinstance(sign, float) and sign == 1.0:
            return
        for key in ODD_IN_CHARGE:
            if out.get(key) is not None:
                out[key] = out[key] * sign

    def _readback(self, out: dict, tracked: torch.Tensor):
        """Energy (float), status flags (list of int) and the virial (numpy or
        None), downloaded together in one copy."""
        pieces = [
            out["energy"].reshape(1).to(torch.float64),
            self._device_status(tracked).to(torch.float64),
        ]
        virial = out.get("virial")
        if virial is not None:
            pieces.append(virial.detach().reshape(9).to(torch.float64))
        host = torch.cat(pieces).cpu()
        flags = [int(x) for x in host[1 : 1 + STATUS_LEN]]
        vir = (
            None
            if virial is None
            else host[1 + STATUS_LEN :].reshape(3, 3).numpy().copy()
        )
        return float(host[0]), flags, vir

    def _grow_lists(self) -> None:
        for nlist, _device in self._lists():
            if bool(nlist.status[:2].any()):
                nlist.grow()
        self.list_growths += 1

    def _raise_open_face(self, tracked: torch.Tensor) -> None:
        """Name the atom that left the cell along an open axis (the step has
        already been found wrong, so a host copy costs nothing that matters)."""
        depth, i, k = self._open_face_depth(tracked.detach().cpu().numpy())
        raise ValueError(
            f"atom {i} is {-depth:.2f} A outside the cell along the open axis "
            f"{k}: past the face the long-range sum would put it across the "
            "vacuum. Give the slab more vacuum, e.g. read_structure(..., "
            "vacuum=30.0)."
        )
