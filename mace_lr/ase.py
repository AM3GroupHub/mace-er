"""``LongRangeCalculator``: MACE's ASE calculator with the long-range extras.

Differences from :class:`mace.calculators.MACECalculator`:

* ``results`` gains ``charges``, ``charges_raw``, ``energy_short_range``,
  ``energy_long_range`` and ``node_lr_energy`` (``energies``/``node_energy``
  already include the long-range part, by project decision);
* the total charge is read from ``atoms.info["charge"]`` (MACE's default) or
  ``atoms.info["total_charge"]`` (the training key) -- both present and
  unequal is an error;
* ``long_range={...}`` swaps the runtime reciprocal settings of every MACELR
  model (``method``, mesh, ``slab_correction``, ``slab_open_axis_length`` ...);
  ``alpha`` and ``charge_scale`` are refused;
* ``compile_mode`` is refused before anything is compiled (MACELR cannot be
  TorchScripted or ``torch.compile``d for training);
* stress is reported only for fully periodic atoms; a 2D-periodic system needs
  a model (or ``long_range``) with ``slab_correction: true``;
* ``charge_filter=`` overrides the model's trained charge filter
  (``None``: the model's own, ``False``: off, ``(c_t, delta)``: that filter);
* a plain ``ScaleShiftMACE`` (the short-range twin) is accepted and simply
  lacks the extras.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from ase.calculators.calculator import all_changes
from mace.calculators import MACECalculator

import mace_lr  # noqa: F401  (registers the patches so pickled MACELR files load)
from mace_lr.model import MACELR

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
        compile_mode=None,
        **kwargs: Any,
    ) -> None:
        if compile_mode is not None:
            raise ValueError(
                "LongRangeCalculator does not support compile_mode: MACELR cannot be "
                "TorchScripted and torch.compile cannot double-backward through the "
                "electrostatics kernels. Leave compile_mode=None."
            )
        if kwargs.get("enable_cueq") or kwargs.get("enable_oeq"):
            raise ValueError("MACELR does not support cuEquivariance / OEQ conversion")
        kwargs.setdefault("model_type", "MACE")
        if kwargs.get("info_keys") is None:
            kwargs["info_keys"] = {"total_spin": "spin", "total_charge": "charge"}
        super().__init__(
            model_paths=model_paths,
            models=models,
            device=device,
            default_dtype=default_dtype,
            compile_mode=None,
            **kwargs,
        )
        for key in LR_RESULT_KEYS:
            if key not in self.implemented_properties:
                self.implemented_properties.append(key)
        self.long_range_models = [m for m in self.models if isinstance(m, MACELR)]
        if long_range:
            for model in self.long_range_models:
                model.set_long_range(**long_range)
        if charge_filter is not None:
            if not self.long_range_models:
                raise ValueError(
                    "charge_filter needs a MACELR model (one with charges)"
                )
            for model in self.long_range_models:
                model.set_charge_filter(charge_filter)
        self._last_ret_tensors: dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------- helpers
    @property
    def is_long_range(self) -> bool:
        return len(self.long_range_models) > 0

    def _resolve_total_charge_key(self, atoms) -> None:
        present = [k for k in ("charge", "total_charge") if k in atoms.info]
        if len(present) == 2 and float(atoms.info["charge"]) != float(
            atoms.info["total_charge"]
        ):
            raise ValueError(
                f"atoms.info carries charge={atoms.info['charge']} and "
                f"total_charge={atoms.info['total_charge']}; they disagree."
            )
        self.info_keys["total_charge"] = present[0] if present else "charge"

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
        self._resolve_total_charge_key(atoms)
        self._check_pbc(atoms)
        super().calculate(atoms, properties, system_changes)
        ret = self._last_ret_tensors
        for key in ("charges", "charges_raw", "node_lr_energy"):
            if ret.get(key) is not None:
                self.results[key] = torch.mean(ret[key], dim=0).cpu().numpy()
        for key in ("energy_short_range", "energy_long_range"):
            if ret.get(key) is not None:
                self.results[key] = (
                    float(torch.mean(ret[key], dim=0).cpu()) * self.energy_units_to_eV
                )
        if not bool(np.all(atoms.pbc)):
            # Ewald stress is only defined for a fully periodic cell; MACE would
            # otherwise report the short-range virial over a dummy cell.
            self.results.pop("stress", None)
            self.results.pop("stress_var", None)
            self.results.pop("stress_comm", None)

    def set_long_range(self, **runtime: Any) -> None:
        """Swap runtime reciprocal settings on every MACELR model (see :meth:`MACELR.set_long_range`)."""
        for model in self.long_range_models:
            model.set_long_range(**runtime)
        self.results = {}
