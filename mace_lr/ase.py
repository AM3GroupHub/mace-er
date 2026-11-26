"""``LongRangeCalculator``: MACE's ASE calculator with the long-range extras.

Differences from :class:`mace.calculators.MACECalculator`:

* ``results`` gains ``charges``, ``charges_raw``, ``energy_short_range``,
  ``energy_long_range`` and ``node_lr_energy`` (``energies``/``node_energy``
  already include the long-range part, by project decision);
* the total charge is read from ``atoms.info["charge"]`` (MACE's default) or
  ``atoms.info["total_charge"]`` (the training key) -- both present and
  unequal is an error; an explicit ``info_keys["total_charge"]`` selects a
  custom key instead;
* ``long_range={...}`` swaps the runtime reciprocal settings of every MACELR
  model (``method``, mesh, ``slab_correction``, ``slab_open_axis_length`` ...);
  ``alpha`` and ``charge_scale`` are refused;
* ``enable_cueq``: ``None`` (default) runs the models with cuEquivariance
  on a CUDA device when it is installed (exact to round-off, 5–11x faster
  calls at 41k atoms, docs/multipoles.md), e3nn otherwise; ``True``
  requires it, ``False`` keeps e3nn (:mod:`mace_lr.cueq`);
* ``compile_mode`` is refused before anything is compiled (MACELR cannot be
  TorchScripted or ``torch.compile``d for training);
* stress is reported only for fully periodic atoms; a 2D-periodic system needs
  a model (or ``long_range``) with ``slab_correction: true``;
* ``stress="auto"`` (default) evaluates the stress only when ASE asks for it
  (``get_stress``: NPT, cell relaxations), and on every call after the first
  request, because a run that asks once asks at every step: a barostat or a
  cell filter then pays for one extra evaluation, not one per step. MACE's
  calculator evaluates it on every call, which at 41k atoms costs as much as
  the forces (docs/evaluation.md); ``"always"`` restores that. Energies,
  forces and every other result do not depend on it (to round-off). A run
  that never asks (NVT, NVE) therefore writes no stress to its trajectory:
  use ``"always"`` to record the pressure of such a run;
* ``mesh_follow_cell=`` (PME): ``"once"`` (default) sizes the mesh from the
  first periodic cell -- per axis ``max(trained, ceil(2 alpha L))``, so
  a supercell is never meshed coarser than ``1/(2 alpha)`` (``2.7 alpha`` and
  ``1/(2.7 alpha)`` for a model with dipoles or induced terms, ``3.8 alpha``
  and ``1/(3.8 alpha)`` for one with quadrupoles) -- and then freezes
  it, which keeps NPT smooth; a slab's open axis takes ``L =
  slab_open_axis_length``, which "once" then requires; ``"always"`` re-derives
  it every call; ``"never"`` keeps the model's settings;
* ``charge_filter=`` overrides the model's trained charge filter
  (``None``: the model's own, ``False``: off, ``(c_t, delta)``: that filter);
* ``eps_inf=`` (high-frequency dielectric constant of the medium; not given:
  1) reports a charge-only model's ``charges`` and ``charges_raw`` times
  ``sqrt(eps_inf)``, the MD engine's convention (the model's Coulomb energy
  ``q_i q_j / (4 pi eps_0 r)`` is the screened ``q~_i q~_j / (4 pi eps_0 eps_inf r)``
  with ``q~ = sqrt(eps_inf) q``); energies and forces are unchanged. A model
  with dipoles, quadrupoles or induced charges but no polarizability reports
  its dipoles, quadrupoles, induced charges and ``polarization`` times
  ``sqrt(eps_inf)`` too (its
  ``sqrt(eps_e)`` at ``chi = 0``); a model with a polarizability keeps them
  all latent and reports ``eps_e`` instead (last item);
* ``neighbor_list=``: ``"auto"`` (default) builds the graph on the GPU when
  ``device`` is CUDA (:mod:`mace_lr.gpu_graph`: the MD engine's neighbour
  list, MACE's edges, shifts and padded cell, no host round trip) and on the
  host otherwise; ``"gpu"`` insists on it; ``"cpu"`` keeps MACE's path
  (matscipy and ``AtomicData.from_config``). The two agree to round-off
  (``tests/test_gpu_graph.py``);
* ``product_chunk=`` runs every model's product blocks over that many atoms
  at a time (``None``, the default: the model's own setting, all at once
  unless ``set_product_chunk`` was called). Results are the same to
  round-off; the peak memory of a model with dipoles or an anisotropic α
  drops, because the temporaries of its last layer's l > 0 symmetric
  contraction set it (docs/multipoles.md);
* a plain ``ScaleShiftMACE`` (the short-range twin) is accepted and simply
  lacks the extras;
* a model with dipoles or induced terms (docs/multipoles.md) adds ``dipoles``,
  ``kappa``, ``atomic_polarizability``, ``potential``, ``field``,
  ``induced_charges`` and ``induced_dipoles`` (latent quantities, e, e·A, V,
  V/A, e·A²/V), with quadrupoles also ``quadrupoles`` (e·A², traceless) and
  ``field_gradient`` (V/A², traceless), and the frame's
  ``polarization`` (3,) e·A (Eq. 26: the
  dipoles, plus the charges' moment when nothing is periodic), and, given
  ``eps_inf=``, ``chi``, ``eps_e`` and the physical
  system ``polarizability`` (3, 3) in A³ (Eqs. 24-25, 30; MACE's key and
  meaning).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes
from ase.stress import full_3x3_to_voigt_6_stress
from mace.calculators import MACECalculator

from mace_lr.cueq import as_requested, rebuild
from mace_lr.fitting.charge import screening_factor
from mace_lr.gpu_graph import NEIGHBOR_LISTS, properties_of, resolve_neighbor_list
from mace_lr.io import resolve_total_charge_key
from mace_lr.lr.term import pme_mesh
from mace_lr.model import MACELR
from mace_lr.model.graph import set_product_chunk

MESH_FOLLOW_MODES = ("once", "always", "never")

#: When the stress is evaluated: "auto" once ASE asks for it, "always" every call.
STRESS_MODES = ("auto", "always")

#: Per-atom outputs of a model with dipoles or induced terms, in its own units
#: (no energy-unit conversion).
MULTIPOLE_RESULT_KEYS = (
    "dipoles",
    "quadrupoles",
    "kappa",
    "atomic_polarizability",
    "potential",
    "field",
    "field_gradient",
    "induced_charges",
    "induced_dipoles",
)

#: The moments among them, which ``eps_inf`` scales like the charges for a
#: model without a polarizability.
SCREENED_MULTIPOLE_KEYS = (
    "dipoles",
    "quadrupoles",
    "induced_charges",
    "induced_dipoles",
)

LR_RESULT_KEYS = (
    "charges",
    "charges_raw",
    "energy_short_range",
    "energy_long_range",
    "node_lr_energy",
)


class LongRangeCalculator(MACECalculator):
    def __init__(
        self,
        model_paths=None,
        models=None,
        device: str = "cpu",
        default_dtype: str = "",
        long_range: dict[str, Any] | None = None,
        charge_filter: Any = None,
        mesh_follow_cell: str = "once",
        eps_inf: float | None = None,
        compile_mode=None,
        neighbor_list: str = "auto",
        stress: str = "auto",
        product_chunk: int | None = None,
        **kwargs: Any,
    ) -> None:
        if neighbor_list not in NEIGHBOR_LISTS:
            raise ValueError(
                f"neighbor_list must be one of {NEIGHBOR_LISTS}, got {neighbor_list!r}"
            )
        if stress not in STRESS_MODES:
            raise ValueError(f"stress must be one of {STRESS_MODES}, got {stress!r}")
        if compile_mode is not None:
            raise ValueError(
                "LongRangeCalculator does not support compile_mode: MACELR cannot be "
                "TorchScripted and torch.compile cannot double-backward through the "
                "electrostatics kernels. Leave compile_mode=None."
            )
        if kwargs.get("enable_oeq"):
            raise ValueError("MACELR does not support OEQ conversion")
        enable_cueq = kwargs.pop("enable_cueq", None)
        if enable_cueq is not None and not isinstance(enable_cueq, bool):
            raise TypeError(
                f"enable_cueq must be None, True or False, got {enable_cueq!r}"
            )
        kwargs.setdefault("model_type", "MACE")
        info_keys = kwargs.get("info_keys")
        self._total_charge_key = (info_keys or {}).get("total_charge")
        kwargs["info_keys"] = (
            {"total_spin": "spin", "total_charge": "charge"}
            if info_keys is None
            else dict(info_keys)
        )
        super().__init__(
            model_paths=model_paths,
            models=models,
            device=device,
            default_dtype=default_dtype,
            compile_mode=None,
            **kwargs,
        )
        # Our converter, not MACECalculator's: it serialises the long-range
        # block and keeps the models on their device. A pickled cuEquivariance
        # model is rebuilt from its weights (it does not survive pickling).
        self.models = [
            as_requested(rebuild(m, device=self.device), enable_cueq, self.device)
            for m in self.models
        ]
        for key in (*LR_RESULT_KEYS, *MULTIPOLE_RESULT_KEYS):
            if key not in self.implemented_properties:
                self.implemented_properties.append(key)
        self.long_range_models = [m for m in self.models if isinstance(m, MACELR)]
        if long_range:
            for model in self.long_range_models:
                model.set_long_range(**long_range)
        if mesh_follow_cell not in MESH_FOLLOW_MODES:
            raise ValueError(
                f"mesh_follow_cell must be one of {MESH_FOLLOW_MODES}, got {mesh_follow_cell!r}"
            )
        self.mesh_follow_cell = mesh_follow_cell
        self._mesh_frozen = False
        if mesh_follow_cell == "always":
            for model in self._pme_models():
                model.set_long_range(mesh_follow_cell=True)
        if charge_filter is not None:
            if not self.long_range_models:
                raise ValueError(
                    "charge_filter needs a MACELR model (one with charges)"
                )
            for model in self.long_range_models:
                model.set_charge_filter(charge_filter)
        #: Whether ``eps_inf`` was given: a model with a polarizability then
        #: reports ``chi``, ``eps_e`` and the physical ``polarizability``.
        self._eps_inf_given = eps_inf is not None
        # validated here so a typo fails at construction
        screening = screening_factor(1.0 if eps_inf is None else eps_inf)
        #: The high-frequency dielectric constant (1.0 when not given).
        self.eps_inf = 1.0 if eps_inf is None else float(eps_inf)
        if screening != 1.0 and not self.long_range_models:
            raise ValueError("eps_inf needs a MACELR model (one with charges)")
        #: What the reported charges and moments are multiplied by:
        #: ``sqrt(eps_inf)``, which is ``sqrt(eps_e)`` without a polarizability
        #: (``chi = 0``). A model with one reports latent quantities and its
        #: frame's factor as ``eps_e``.
        self._screening = (
            1.0
            if any(
                m.lr_settings.induced_dipole is not None for m in self.long_range_models
            )
            else screening
        )
        if product_chunk is not None:
            for model in self.models:
                set_product_chunk(model, product_chunk)
        self._last_ret_tensors: dict[str, torch.Tensor] = {}
        #: "auto" or "always": when :meth:`calculate` evaluates the stress.
        self.stress_mode = stress
        #: Whether ASE has asked for the stress yet ("auto" then keeps it on).
        self.stress_requested = False
        #: "gpu" or "cpu": where :meth:`_atoms_to_batch` builds the graph.
        self.neighbor_list = resolve_neighbor_list(neighbor_list, self.device)
        self._gpu_graph = None
        if self.neighbor_list == "gpu":
            from mace_lr.gpu_graph import GpuGraph

            self._gpu_graph = GpuGraph(
                self.z_table.zs, self.r_max, self.available_heads, self.device
            )

    # ------------------------------------------------------------- helpers
    def _pme_models(self) -> list:
        return [
            m
            for m in self.long_range_models
            if m.lr_settings.reciprocal.get("method") == "pme"
        ]

    def _freeze_mesh(self, atoms) -> None:
        """``mesh_follow_cell="once"``: size the mesh from this cell and keep it.

        A slab is sized as the slab term sums it: its periodic rows, and
        ``slab_open_axis_length`` along the open axis. Without that length the
        open row is MACE's neighbour-list padding, which moves with the
        positions and fits no fixed mesh, so it is refused.
        """
        if self._mesh_frozen or self.mesh_follow_cell != "once":
            return
        periodic = np.asarray(atoms.pbc, dtype=bool)
        if not periodic.any():
            return  # molecules take the isolated sum
        lengths = np.linalg.norm(np.asarray(atoms.cell.array), axis=1)
        for model in self._pme_models():
            term = model.long_range_energy
            sizes = lengths.copy()
            if not periodic.all():
                if term.slab_open_axis_length is None:
                    raise ValueError(
                        "mesh_follow_cell='once' sizes a slab's PME mesh from "
                        "slab_open_axis_length, which is not set: pass "
                        "long_range={'slab_open_axis_length': L} (the cell's length "
                        "with its vacuum), or mesh_follow_cell='never' to keep the "
                        "model's mesh."
                    )
                sizes[~periodic] = term.slab_open_axis_length
            mesh = pme_mesh(
                sizes.tolist(),
                term.alpha,
                term.mesh_spacing,
                term.mesh_dimensions,
                follow=True,
                multipoles=model.lr_settings.multipoles,
                quadrupoles=getattr(model.lr_settings, "quadrupole_net", None)
                is not None,
            )
            model.set_long_range(mesh_dimensions=list(mesh), mesh_follow_cell=False)
        self._mesh_frozen = True

    def _atoms_to_batch(self, atoms):
        """MACE's one-graph batch on the device; on the GPU with ``neighbor_list="gpu"``."""
        if self._gpu_graph is None:
            return super()._atoms_to_batch(atoms)
        # config_from_atoms' properties: info_keys, then arrays_keys (with
        # MACE's charges key, which _atoms_to_batch adds the same way).
        self.arrays_keys.update({self.charges_key: "charges"})
        properties = properties_of(atoms, self.info_keys, self.arrays_keys)
        return self._gpu_graph.batch([atoms], self.head, [properties])

    @property
    def is_long_range(self) -> bool:
        return len(self.long_range_models) > 0

    def _check_pbc(self, atoms) -> None:
        n_periodic = int(np.sum(atoms.pbc))
        if n_periodic == 1:
            raise NotImplementedError(
                "1D-periodic (wire) systems are not supported by MACELR"
            )
        if n_periodic == 2:
            for model in self.long_range_models:
                if not model.lr_settings.reciprocal.get("slab_correction", False):
                    raise ValueError(
                        "2D-periodic atoms need slab_correction: true (and usually "
                        "slab_open_axis_length); pass long_range={'slab_correction': True, "
                        "'slab_open_axis_length': L} to the calculator or set it on the model."
                    )

    def _create_result_tensors(
        self, num_models: int, num_atoms: int, batch, out: dict
    ) -> tuple[dict, Any]:
        dict_of_tensors, node_e0 = super()._create_result_tensors(
            num_models, num_atoms, batch, out
        )
        extra_shapes = {
            "charges": [num_atoms],
            "charges_raw": [num_atoms],
            "energy_short_range": [],
            "energy_long_range": [],
            "node_lr_energy": [num_atoms],
        }
        for key in (*MULTIPOLE_RESULT_KEYS, "polarization"):
            if out.get(key) is not None:
                extra_shapes[key] = list(out[key].shape)
        for key, shape in extra_shapes.items():
            if key not in dict_of_tensors and out.get(key) is not None:
                dict_of_tensors[key] = torch.zeros(
                    num_models, *shape, device=self.device
                )
        self._last_ret_tensors = (
            dict_of_tensors  # filled in place by MACECalculator.calculate
        )
        return dict_of_tensors, node_e0

    # ------------------------------------------------------------ calculate
    def _wants_stress(self, atoms, properties) -> bool:
        """Whether this call evaluates the stress (module docstring, ``stress=``).

        MACE's rule first (stock models only; always with atomic stresses).
        Then never for atoms that are not fully periodic, whose stress is
        dropped anyway; otherwise when ASE asks for it now or asked before, or
        with ``stress="always"``. ``properties=None``, a direct call, asks for
        everything.
        """
        if self.model_type not in ("MACE", "EnergyDipoleMACE") or self.use_compile:
            return False
        if self.compute_atomic_stresses:
            return True
        if not bool(np.all(atoms.pbc)):
            return False
        # "stress", and a committee's "stress_var", which is made from it
        if properties is not None and any(p.startswith("stress") for p in properties):
            self.stress_requested = True
        return (
            properties is None or self.stress_mode == "always" or self.stress_requested
        )

    def _evaluate(self, atoms, compute_stress: bool) -> None:
        """``MACECalculator.calculate`` with the stress as a choice.

        The body of mace-torch 0.3.15's ``MACECalculator.calculate``
        (``mace/calculators/mace.py``; MIT) verbatim, except that
        ``compute_stress`` is the argument instead of ``not self.use_compile``.
        """
        # ---- MACECalculator.calculate (mace/calculators/mace.py) ----------------
        Calculator.calculate(self, atoms)

        batch_base = self._atoms_to_batch(atoms)

        ret_tensors = None
        node_e0 = None
        # copy from output of model() call to ret_tensors
        for i, model in enumerate(self.models):
            batch = self._clone_batch(batch_base)
            out = model(
                batch.to_dict(),
                compute_stress=compute_stress,
                training=self.use_compile,
                compute_edge_forces=self.compute_atomic_stresses,
                compute_atomic_stresses=self.compute_atomic_stresses,
            )
            if i == 0:
                ret_tensors, node_e0 = self._create_result_tensors(
                    self.num_models, len(atoms), batch, out
                )
            for key, val in ret_tensors.items():
                if out.get(key) is not None:
                    val[i] = out[key].detach()

        # covert from ret_tensors to calculator results dict
        self.results = {}
        scalar_tensors = {"energy"}
        results_store_ensemble = {"energy", "forces", "stress", "dipole"}
        for results_key, ret_key, unit_conv in [
            ("energy", "energy", self.energy_units_to_eV),
            ("node_energy", "node_energy", self.energy_units_to_eV),
            ("forces", "forces", self.energy_units_to_eV / self.length_units_to_A),
            ("stress", "stress", self.energy_units_to_eV / self.length_units_to_A**3),
            (
                "stresses",
                "atomic_stresses",
                self.energy_units_to_eV / self.length_units_to_A**3,
            ),
            (
                "virials",
                "atomic_virials",
                self.energy_units_to_eV / self.length_units_to_A**3,
            ),
            ("dipole", "dipole", 1.0),
            ("charges", "charges", 1.0),
            ("polarizability", "polarizability", 1.0),
            ("polarizability_sh", "polarizability_sh", 1.0),
        ]:
            if ret_tensors.get(ret_key) is not None:
                data = torch.mean(ret_tensors[ret_key], dim=0).cpu()
                if ret_key in scalar_tensors:
                    data = data.item()
                else:
                    data = data.numpy()
                self.results[results_key] = data * unit_conv

                if self.num_models > 1 and results_key in results_store_ensemble:
                    data = ret_tensors[results_key].cpu().numpy()
                    data *= unit_conv
                    self.results[results_key + "_comm"] = data

                    data = torch.var(
                        ret_tensors[results_key], dim=0, unbiased=False
                    ).cpu()
                    if ret_key in scalar_tensors:
                        data = data.item()
                    else:
                        data = data.numpy()
                    data *= unit_conv
                    self.results[results_key + "_var"] = data

        # special cases
        if self.results.get("energy") is not None:
            self.results["free_energy"] = self.results["energy"]
        if self.results.get("node_energy") is not None:
            self.results["energies"] = self.results["node_energy"].copy()
            self.results["node_energy"] -= node_e0
        if self.results.get("stress") is not None:
            self.results["stress"] = full_3x3_to_voigt_6_stress(self.results["stress"])
        if self.results.get("stresses") is not None:
            self.results["stresses"] = np.asarray(
                [
                    full_3x3_to_voigt_6_stress(stress)
                    for stress in self.results["stresses"]
                ]
            )
        # ---- end of MACECalculator.calculate ------------------------------------

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):  # noqa: B006
        if atoms is None:
            atoms = self.atoms
        self.info_keys["total_charge"] = (
            self._total_charge_key or resolve_total_charge_key(atoms.info)
        )
        self._check_pbc(atoms)
        self._freeze_mesh(atoms)
        self._evaluate(atoms, self._wants_stress(atoms, properties))
        ret = self._last_ret_tensors
        for key in LR_RESULT_KEYS:
            if ret.get(key) is None:
                continue
            value = torch.mean(ret[key], dim=0).cpu()
            if key in ("charges", "charges_raw"):
                value = value * self._screening
            else:
                value = value * self.energy_units_to_eV
            self.results[key] = float(value) if value.ndim == 0 else value.numpy()
        for key in MULTIPOLE_RESULT_KEYS:
            if ret.get(key) is not None:
                value = torch.mean(ret[key], dim=0).cpu()
                if key in SCREENED_MULTIPOLE_KEYS:
                    value = value * self._screening
                self.results[key] = value.numpy()
        if ret.get("polarization") is not None:
            value = torch.mean(ret["polarization"], dim=0).cpu() * self._screening
            self.results["polarization"] = value.numpy().reshape(3)
        if self._eps_inf_given and "atomic_polarizability" in self.results:
            self._physical_polarizability(atoms)
        if not bool(np.all(atoms.pbc)):
            # Ewald stress is only defined for a fully periodic cell; MACE would
            # otherwise report the short-range virial over a dummy cell.
            self.results.pop("stress", None)
            self.results.pop("stress_var", None)
            self.results.pop("stress_comm", None)

    def _physical_polarizability(self, atoms) -> None:
        """``chi``, ``eps_e`` and the system ``polarizability`` (A³) from the latent α."""
        from mace_lr.lr.induced import frame_polarizability

        chi, eps_e, total = frame_polarizability(
            self.results["atomic_polarizability"],
            atoms.cell.array,
            atoms.pbc,
            self.eps_inf,
        )
        self.results["chi"] = chi
        self.results["eps_e"] = eps_e
        self.results["polarizability"] = total.numpy()

    def get_hessian(self, atoms=None):
        """``[3N, N, 3]`` Hessian (eV/A^2, MACE's layout; ``hessian_matrix`` gives the matrix).

        Also fills ``results["hessian_short_range"]`` / ``["hessian_long_range"]``.
        A committee returns a list, as MACE does. Costs ``3N`` backward passes
        for the long-range part (see ``mace_lr.model.hessian``).
        """
        if atoms is None and self.atoms is None:
            raise ValueError("atoms not set")
        if atoms is None:
            atoms = self.atoms
        self.info_keys["total_charge"] = (
            self._total_charge_key or resolve_total_charge_key(atoms.info)
        )
        self._check_pbc(atoms)
        self._freeze_mesh(atoms)
        batch = self._atoms_to_batch(atoms)
        scale = self.energy_units_to_eV / self.length_units_to_A**2
        parts = {
            key: [] for key in ("hessian", "hessian_short_range", "hessian_long_range")
        }
        for model in self.models:
            out = model(
                self._clone_batch(batch).to_dict(),
                compute_hessian=True,
                compute_force=not isinstance(model, MACELR),
                compute_stress=False,
                training=False,
            )
            for key, values in parts.items():
                value = out.get(key)
                values.append(
                    None if value is None else value.detach().cpu().numpy() * scale
                )
            del out  # release each committee member's graph before evaluating the next
        if self.num_models == 1:
            parts = {key: values[0] for key, values in parts.items()}
        if self.check_state(atoms):
            self.results = {}
        self.atoms = atoms.copy()
        self.results.update(parts)
        return parts["hessian"]

    def set_long_range(self, **runtime: Any) -> None:
        """Swap runtime reciprocal settings on every MACELR model (see :meth:`MACELR.set_long_range`)."""
        for model in self.long_range_models:
            model.set_long_range(**runtime)
        self.results = {}
