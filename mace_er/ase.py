"""``LongRangeCalculator``: MACE's ASE calculator with the long-range extras.

Differences from :class:`mace.calculators.MACECalculator`:

* ``results`` gains ``charges``, ``charges_raw``, ``energy_short_range``,
  ``energy_long_range`` and ``node_lr_energy`` (``energies``/``node_energy``
  already include the long-range part, by project decision);
* the total charge is read from ``atoms.info["charge"]`` (MACE's default) or
  ``atoms.info["total_charge"]`` (the training key) -- both present and
  unequal is an error; an explicit ``info_keys["total_charge"]`` selects a
  custom key instead;
* ``long_range={...}`` swaps the runtime reciprocal settings of every MACEER
  model (``method``, mesh, ``slab_correction``, ``slab_open_axis_length`` ...);
  ``alpha`` and ``charge_scale`` are refused;
* ``enable_cueq=True`` converts the models to cuEquivariance (exact to
  round-off, faster);
* ``compile_mode`` is refused before anything is compiled (MACEER cannot be
  TorchScripted or ``torch.compile``d for training);
* stress is reported only for fully periodic atoms; a 2D-periodic system needs
  a model (or ``long_range``) with ``slab_correction: true``;
* ``mesh_follow_cell=`` (PME): ``"once"`` (default) sizes the mesh from the
  first fully periodic cell -- per axis ``max(trained, ceil(2 alpha L))``, so
  a supercell is never meshed coarser than ``1/(2 alpha)`` -- and then freezes
  it, which keeps NPT smooth; ``"always"`` re-derives it every call;
  ``"never"`` keeps the model's settings;
* ``charge_filter=`` overrides the model's trained charge filter
  (``None``: the model's own, ``False``: off, ``(c_t, delta)``: that filter);
* ``eps_inf=`` (high-frequency dielectric constant of the medium, default
  ``1.0``) reports ``charges`` and ``charges_raw`` times ``sqrt(eps_inf)``,
  the MD engine's convention (the model's Coulomb energy
  ``q_i q_j / (4 pi eps_0 r)`` is the screened ``q~_i q~_j / (4 pi eps_0 eps_inf r)``
  with ``q~ = sqrt(eps_inf) q``); energies and forces are unchanged;
* a plain ``ScaleShiftMACE`` (the short-range twin) is accepted and simply
  lacks the extras.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from ase.calculators.calculator import all_changes
from mace.calculators import MACECalculator

from mace_er.cueq import is_cueq, rebuild, to_cueq
from mace_er.fitting.charge import screening_factor
from mace_er.io import resolve_total_charge_key
from mace_er.model import MACEER

MESH_FOLLOW_MODES = ("once", "always", "never")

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
        eps_inf: float = 1.0,
        compile_mode=None,
        **kwargs: Any,
    ) -> None:
        if compile_mode is not None:
            raise ValueError(
                "LongRangeCalculator does not support compile_mode: MACEER cannot be "
                "TorchScripted and torch.compile cannot double-backward through the "
                "electrostatics kernels. Leave compile_mode=None."
            )
        if kwargs.get("enable_oeq"):
            raise ValueError("MACEER does not support OEQ conversion")
        enable_cueq = bool(kwargs.pop("enable_cueq", False))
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
            to_cueq(m, device=self.device)
            if enable_cueq
            else (rebuild(m, device=self.device) if is_cueq(m) else m)
            for m in self.models
        ]
        for key in LR_RESULT_KEYS:
            if key not in self.implemented_properties:
                self.implemented_properties.append(key)
        self.long_range_models = [m for m in self.models if isinstance(m, MACEER)]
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
                    "charge_filter needs a MACEER model (one with charges)"
                )
            for model in self.long_range_models:
                model.set_charge_filter(charge_filter)
        #: ``sqrt(eps_inf)``, validated here so a typo fails at construction.
        self._screening = screening_factor(eps_inf)
        #: The high-frequency dielectric constant the reported charges assume.
        self.eps_inf = float(eps_inf)
        if self._screening != 1.0 and not self.long_range_models:
            raise ValueError("eps_inf needs a MACEER model (one with charges)")
        self._last_ret_tensors: dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------- helpers
    def _pme_models(self) -> list:
        return [
            m
            for m in self.long_range_models
            if m.lr_settings.reciprocal.get("method") == "pme"
        ]

    def _freeze_mesh(self, atoms) -> None:
        """``mesh_follow_cell="once"``: size the mesh from this cell and keep it."""
        if self._mesh_frozen or self.mesh_follow_cell != "once":
            return
        if not bool(np.all(atoms.pbc)):
            return  # slabs and molecules keep the model's settings
        cell = torch.tensor(np.asarray(atoms.cell.array), dtype=torch.float64)
        for model in self._pme_models():
            mesh = model.long_range_energy.mesh_for_cell(cell, follow=True)
            model.set_long_range(mesh_dimensions=list(mesh), mesh_follow_cell=False)
        self._mesh_frozen = True

    @property
    def is_long_range(self) -> bool:
        return len(self.long_range_models) > 0

    def _check_pbc(self, atoms) -> None:
        n_periodic = int(np.sum(atoms.pbc))
        if n_periodic == 1:
            raise NotImplementedError(
                "1D-periodic (wire) systems are not supported by MACEER"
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
    def calculate(self, atoms=None, properties=None, system_changes=all_changes):  # noqa: B006
        if atoms is None:
            atoms = self.atoms
        self.info_keys["total_charge"] = (
            self._total_charge_key or resolve_total_charge_key(atoms.info)
        )
        self._check_pbc(atoms)
        self._freeze_mesh(atoms)
        super().calculate(atoms, properties, system_changes)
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
        if not bool(np.all(atoms.pbc)):
            # Ewald stress is only defined for a fully periodic cell; MACE would
            # otherwise report the short-range virial over a dummy cell.
            self.results.pop("stress", None)
            self.results.pop("stress_var", None)
            self.results.pop("stress_comm", None)

    def get_hessian(self, atoms=None):
        """``[3N, N, 3]`` Hessian (eV/A^2, MACE's layout; ``hessian_matrix`` gives the matrix).

        Also fills ``results["hessian_short_range"]`` / ``["hessian_long_range"]``.
        A committee returns a list, as MACE does. Costs ``3N`` backward passes
        for the long-range part (see ``mace_er.model.hessian``).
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
                compute_force=not isinstance(model, MACEER),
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
        """Swap runtime reciprocal settings on every MACEER model (see :meth:`MACEER.set_long_range`)."""
        for model in self.long_range_models:
            model.set_long_range(**runtime)
        self.results = {}
