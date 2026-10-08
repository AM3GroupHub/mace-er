# SPDX-License-Identifier: LGPL-3.0-or-later
"""The long-range term the MD engine evaluates: one system, no host reads.

Ported from deepmd-lr (``dev-md`` @ ``3967793``, ``deepmd_lr/lr/term.py``:
``LongRangeEnergy``, ``system_mesh``, ``system_reciprocal``). The training
term, :class:`mace_lr.lr.term.LongRangeEnergy`, dispatches per graph on
``pbc`` and validates every batch on the host -- right for training, a dozen
device reads per call in MD. This class evaluates one fully periodic cell or
one slab (one open axis, Yeh-Berkowitz on the real, padded cell), with
optional cached PME k-vectors (:meth:`SystemLongRangeEnergy.set_k_vectors`)
and an optional degenerate-cell check (``check_cell``), so a step reads
nothing back. Same physics and units as the training term: the reciprocal
sum minus the self term (and the background for a charged cell), times
``k_e``, per atom, in eV.

Interface (deepmd-lr's): ``forward(coord (nf, nloc, 3), charge (nf, nloc),
box (nf, 3, 3), mask=None) -> (nf, nloc, 1)``.

:func:`system_reciprocal` maps a MACELR model's resolved ``reciprocal``
settings onto this class for a given system: ``alpha``, method and spline
order stay the model's; the system's ``pbc`` picks 3D or slab; the cell sets
the mesh (:func:`system_mesh`, never coarser than ``1/(2 alpha)``).
``method: reference`` maps to ``ewald`` (the same explicit sum on the GPU).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from nvalchemiops.torch.interactions.electrostatics.ewald import (
    ewald_reciprocal_space,
)
from nvalchemiops.torch.interactions.electrostatics.k_vectors import (
    generate_k_vectors_ewald_summation,
)
from nvalchemiops.torch.interactions.electrostatics.pme import (
    pme_reciprocal_space,
)
from nvalchemiops.torch.interactions.electrostatics.slab import (
    compute_slab_correction,
)

from mace_lr.lr.cell import inverse_3x3
from mace_lr.units import COULOMB_CONSTANT_EV_A

__all__ = ["SystemLongRangeEnergy", "system_mesh", "system_reciprocal", "METHODS"]


def _check_inputs(coord: torch.Tensor, charge: torch.Tensor) -> None:
    """Refuse coordinates and charges whose shapes do not describe frames."""
    if coord.ndim != 3 or coord.shape[-1] != 3:
        raise ValueError(f"coord must have shape (nf, nloc, 3), got {coord.shape}")
    if charge.shape != coord.shape[:2]:
        raise ValueError(
            f"charge must have shape (nf, nloc) = {coord.shape[:2]}, got {charge.shape}"
        )


#: Ewald's default truncation: ``exp(-k^2 / 4 alpha^2)`` falls to this at
#: ``k_cutoff``.
DEFAULT_ACCURACY = 1e-6


def _check_inputs(coord: torch.Tensor, charge: torch.Tensor) -> None:
    """Refuse coordinates and charges whose shapes do not describe frames."""
    if coord.ndim != 3 or coord.shape[-1] != 3:
        raise ValueError(f"coord must have shape (nf, nloc, 3), got {coord.shape}")
    if charge.shape != coord.shape[:2]:
        raise ValueError(
            f"charge must have shape (nf, nloc) = {coord.shape[:2]}, got {charge.shape}"
        )


#: Highest B-spline interpolation order nvalchemiops computes correctly.
#:
#: At order >= 7 ``pme_reciprocal_space`` silently drops the entire
#: reciprocal-space sum and returns minus the self-energy term alone, raising
#: nothing. The result stays plausible and still varies with alpha, so it
#: reads as a convergence problem rather than a bug -- in testing it produced
#: a 7% error in the NaCl Madelung constant that was invariant to mesh size.
#: Validated by ``mace-lr tests/test_pme_physics.py``; a hard ceiling, not a tunable.
MAX_SPLINE_ORDER = 6

#: Default B-spline order: the highest that is correct.
DEFAULT_SPLINE_ORDER = 6

#: Default Ewald splitting parameter, in inverse angstrom. Chosen so that
#: erfc(alpha * 6 A) = 7e-4 for a 6 A descriptor cutoff -- i.e. the part left
#: to the network dies inside its own reach. A modelling choice, not a fitted
#: parameter, and it must match between training and MD (see
#: docs/conventions.md).
DEFAULT_ALPHA = 0.4

#: Supported ways of evaluating the reciprocal sum.
METHODS = ("pme", "ewald")

#: Parameters that only mean something for one method. Passing one to the
#: other method raises, rather than being silently ignored -- a setting that
#: looks applied but is not is the worst kind of configuration bug.
_PME_ONLY = ("mesh_spacing", "mesh_dimensions", "spline_order")
_EWALD_ONLY = ("k_cutoff", "accuracy")


class SystemLongRangeEnergy(torch.nn.Module):
    r"""Per-atom reciprocal-space electrostatic energy, in eV.

    Parameters
    ----------
    alpha
        Ewald splitting parameter in inverse angstrom. Not arbitrary here --
        see the module docstring.
    mesh_spacing
        Reciprocal-mesh spacing in angstrom; the mesh is
        ``ceil(cell_length / mesh_spacing)``. This makes the mesh a *step
        function* of the cell, so the energy is only piecewise smooth in the
        cell -- see ``mesh_dimensions``.
    mesh_dimensions
        Fixed mesh ``(nx, ny, nz)``, overriding ``mesh_spacing``. Prefer this
        whenever the cell can change (NPT, or any strain derivative): a
        spacing-derived mesh jumps a whole grid point as a cell length crosses
        a multiple of the spacing, which makes the energy discontinuous there.
        The jump is small but real -- it moved a virial by 2% in testing.
    spline_order
        B-spline interpolation order; must not exceed :data:`MAX_SPLINE_ORDER`.
    """

    def __init__(
        self,
        alpha: float = DEFAULT_ALPHA,
        method: str = "pme",
        mesh_spacing: float | None = None,
        mesh_dimensions: tuple[int, int, int] | list[int] | None = None,
        spline_order: int = DEFAULT_SPLINE_ORDER,
        k_cutoff: float | None = None,
        accuracy: float = DEFAULT_ACCURACY,
        slab_correction: bool = False,
        pbc: tuple[bool, bool, bool] | list[bool] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        # Reject unknown keys rather than absorb them. This term used to take
        # a real-space `rcut`; dropping the real-space half made it
        # meaningless, and a permissive **kwargs silently accepted stale
        # configs that then ran with different physics than they asked for.
        if kwargs:
            raise TypeError(
                f"unexpected long-range parameters: {sorted(kwargs)}. "
                f"Supported: alpha, method, {', '.join(_PME_ONLY)}, "
                f"{', '.join(_EWALD_ONLY)}. Note `rcut` was removed: this "
                "term computes only the reciprocal-space half of the Ewald "
                "sum, which needs no real-space cutoff."
            )
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        if alpha is None or alpha <= 0:
            raise ValueError(f"alpha must be positive, got {alpha}")

        # Reject cross-method parameters. Both evaluate the same sum, but
        # their knobs are not interchangeable, and a mesh setting silently
        # ignored under `ewald` would be indistinguishable from one applied.
        supplied_pme = [
            name
            for name, value in (
                ("mesh_spacing", mesh_spacing),
                ("mesh_dimensions", mesh_dimensions),
            )
            if value is not None
        ]
        if spline_order != DEFAULT_SPLINE_ORDER:
            supplied_pme.append("spline_order")
        supplied_ewald = [
            name for name, value in (("k_cutoff", k_cutoff),) if value is not None
        ]
        if accuracy != DEFAULT_ACCURACY:
            supplied_ewald.append("accuracy")

        if method == "ewald" and supplied_pme:
            raise ValueError(
                f"{supplied_pme} only apply to method='pme'; with "
                "method='ewald' the k-vectors are summed explicitly and "
                "there is no mesh. Use k_cutoff (or accuracy) instead."
            )
        if method == "pme" and supplied_ewald:
            raise ValueError(
                f"{supplied_ewald} only apply to method='ewald'; with "
                "method='pme' the reciprocal sum is evaluated on a mesh. "
                "Use mesh_dimensions (or mesh_spacing) instead."
            )

        if method == "pme":
            if spline_order > MAX_SPLINE_ORDER:
                raise ValueError(
                    f"spline_order={spline_order} exceeds the maximum order "
                    f"nvalchemiops computes correctly ({MAX_SPLINE_ORDER}). At "
                    "order >= 7 the reciprocal-space sum is silently dropped "
                    "and only the self-energy is returned, with no error."
                )
            if spline_order < 3:
                raise ValueError(f"spline_order must be at least 3, got {spline_order}")
            if mesh_dimensions is not None:
                mesh_dimensions = tuple(int(m) for m in mesh_dimensions)
                if len(mesh_dimensions) != 3 or any(m < 2 for m in mesh_dimensions):
                    raise ValueError(
                        "mesh_dimensions must be three integers >= 2, got "
                        f"{mesh_dimensions}"
                    )
            if mesh_dimensions is None and mesh_spacing is None:
                mesh_spacing = 1.0
            if mesh_spacing is not None and mesh_spacing <= 0:
                raise ValueError(f"mesh_spacing must be positive, got {mesh_spacing}")
        else:
            if not 0 < accuracy < 1:
                raise ValueError(f"accuracy must be in (0, 1), got {accuracy}")
            if k_cutoff is None:
                # Standard Ewald reciprocal cutoff: the Gaussian
                # exp(-k^2 / 4 alpha^2) has fallen to `accuracy` by here.
                # Measured: alpha=0.4 with accuracy=1e-6 gives k_cutoff=3.0,
                # which reaches 1e-10 against the reference.
                k_cutoff = 2.0 * alpha * math.sqrt(-math.log(accuracy))
            if k_cutoff <= 0:
                raise ValueError(f"k_cutoff must be positive, got {k_cutoff}")

        if pbc is None:
            pbc = (True, True, True)
        pbc = tuple(bool(p) for p in pbc)
        if len(pbc) != 3:
            raise ValueError(f"pbc must have three entries, got {pbc}")
        if slab_correction and sum(pbc) != 2:
            raise ValueError(
                "slab_correction expects exactly one non-periodic axis, but "
                f"pbc={pbc}. Set pbc with False on the slab normal, e.g. "
                "[true, true, false] for a slab stacked along z."
            )
        if not slab_correction and sum(pbc) != 3:
            raise ValueError(
                f"pbc={pbc} marks a non-periodic axis but slab_correction is "
                "off. Running a plain 3D sum on a slab leaves each image "
                "interacting through the vacuum; set slab_correction: true."
            )

        self.alpha = float(alpha)
        self.method = method
        self.slab_correction = slab_correction
        self.pbc = pbc
        #: Refuse a degenerate cell at every call. That check reads the device,
        #: so a driver that validates the cell on the host when it changes
        #: (``DistributedEvaluator``) switches it off for its own term.
        self.check_cell = True
        #: PME k-vectors fixed by :meth:`set_k_vectors`, or None to generate
        #: them at every call.
        self._k_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        self.mesh_spacing = mesh_spacing
        self.mesh_dimensions = mesh_dimensions
        self.spline_order = int(spline_order)
        self.k_cutoff = None if k_cutoff is None else float(k_cutoff)

    #: This term is only defined under periodic boundary conditions.
    needs_cell = True

    def extra_repr(self) -> str:
        if self.method == "pme":
            return (
                f"method='pme', alpha={self.alpha}, "
                f"mesh_spacing={self.mesh_spacing}, "
                f"mesh_dimensions={self.mesh_dimensions}, "
                f"spline_order={self.spline_order}"
            )
        return f"method='ewald', alpha={self.alpha}, k_cutoff={self.k_cutoff}"

    def serialize(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "alpha": self.alpha,
            "method": self.method,
            "slab_correction": self.slab_correction,
            "pbc": list(self.pbc),
        }
        if self.method == "pme":
            data.update(
                mesh_spacing=self.mesh_spacing,
                mesh_dimensions=self.mesh_dimensions,
                spline_order=self.spline_order,
            )
        else:
            data.update(k_cutoff=self.k_cutoff)
        return data

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> SystemLongRangeEnergy:
        return cls(**data)

    def _pbc_on(self, device) -> torch.Tensor:
        """The periodicity flags as a device tensor, uploaded once per device.

        Building them from the Python tuple at every call is a pageable
        host-to-device copy, which blocks the host until the device has
        drained -- one of the per-step synchronisations the MD engine removes.
        """
        cache = self.__dict__.setdefault("_pbc_cache", {})
        key = str(torch.device(device))
        pbc = cache.get(key)
        if pbc is None:
            pbc = torch.tensor(self.pbc, dtype=torch.bool, device=device)
            cache[key] = pbc
        return pbc

    def set_k_vectors(self, cell: torch.Tensor | None) -> None:
        """Fix the PME k-vectors for ``cell`` until the next call.

        nvalchemiops regenerates them at every evaluation, which includes a
        small upload from host memory that stalls the host until the device
        has drained. A driver that evaluates the same cell step after step --
        the MD engine -- computes them once here, when it sets the cell, and
        the term reuses them. The caller owns the cell: it must call again
        whenever the cell changes (``DistributedEvaluator.set_cell`` does),
        and pass ``None`` to go back to per-call generation. ``cell`` is
        ``(3, 3)`` or ``(1, 3, 3)`` on the device the term runs on. Only the
        PME method has them; the Ewald sum builds its own vectors per call.
        """
        if cell is None or self.method != "pme":
            self._k_cache = None
            return
        self._k_cache = self._k_vectors_for(cell.detach().reshape(1, 3, 3))

    def _k_vectors_for(self, cell: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """nvalchemiops' ``generate_k_vectors_pme``, without its host upload.

        The Miller-index grid depends only on the mesh and is cached per mesh,
        device and dtype; the reciprocal cell is a 3 x 3 inverse written out
        (:func:`mace_lr.lr.cell.inverse_3x3`); and the floor under ``k^2`` is a
        clamp rather than a scalar tensor built from a Python float at every
        call, which is the pageable upload a barostat step would otherwise
        pay. Same convention as nvalchemiops: ``k = h @ (2 pi inv(H))^T``
        with ``H`` rows as lattice vectors and ``h`` the Miller indices.
        """
        mesh = tuple(int(m) for m in self._mesh(cell))
        key = (mesh, str(cell.device), cell.dtype)
        cache = self.__dict__.setdefault("_miller_cache", {})
        grid = cache.get(key)
        if grid is None:
            nx, ny, nz = mesh
            kx = torch.fft.fftfreq(nx, d=1.0, device=cell.device, dtype=cell.dtype) * nx
            ky = torch.fft.fftfreq(ny, d=1.0, device=cell.device, dtype=cell.dtype) * ny
            kz = torch.fft.rfftfreq(nz, d=1.0, device=cell.device, dtype=cell.dtype)
            kz = kz * nz
            grid = torch.stack(torch.meshgrid(kx, ky, kz, indexing="ij"), dim=-1)
            cache[key] = grid
        reciprocal = 2.0 * math.pi * inverse_3x3(cell.reshape(3, 3))
        k_vectors = grid @ reciprocal.transpose(0, 1)
        k_squared = (k_vectors * k_vectors).sum(-1)
        return k_vectors, k_squared.clamp(min=1e-12)

    def _mesh(self, cell: torch.Tensor) -> tuple[int, int, int]:
        """PME mesh dimensions for this cell."""
        if self.mesh_dimensions is not None:
            return self.mesh_dimensions
        lengths = torch.linalg.norm(cell.detach(), dim=-1).max(dim=0).values
        return tuple(
            max(int(math.ceil(float(length) / self.mesh_spacing)), 2)
            for length in lengths
        )

    def forward(
        self,
        coord: torch.Tensor,
        charge: torch.Tensor,
        box: torch.Tensor | None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Per-atom long-range electrostatic energy, in eV.

        Parameters
        ----------
        coord
            Coordinates in angstrom, shape ``(nf, nloc, 3)``.
        charge
            Per-atom charges in elementary-charge units, shape ``(nf, nloc)``,
            already satisfying the total-charge constraint.
        box
            Cell vectors as rows, shape ``(nf, 3, 3)``. Required.
        mask
            Optional ``(nf, nloc)`` mask of real atoms. Padding atoms are
            given zero charge, which removes them from the reciprocal sum and
            from the self term exactly -- both are quadratic in charge.

        Returns
        -------
        torch.Tensor
            Per-atom energy in eV, shape ``(nf, nloc, 1)``.
        """
        if box is None:
            raise ValueError(
                "The long-range term requires a periodic cell, but box is "
                "None. Ewald summation is only defined under periodic "
                "boundary conditions; for an isolated system use a real-space "
                "Coulomb or DSF term instead."
            )
        _check_inputs(coord, charge)

        nf, nloc = coord.shape[0], coord.shape[1]
        cell = box.reshape(nf, 3, 3)

        if self.check_cell:
            volume = torch.abs(torch.linalg.det(cell.detach()))
            if bool((volume <= 0).any()):
                raise ValueError(
                    "The long-range term requires a non-degenerate cell, but at "
                    "least one frame has zero volume. A collapsed or unset box "
                    "cannot define periodic images."
                )

        positions = coord.reshape(nf * nloc, 3)
        charges = charge.reshape(nf * nloc)
        if mask is not None:
            charges = charges * mask.reshape(nf * nloc).to(charges.dtype)
        # The energy is quadratic in the charges, so the unit conversion goes
        # onto them rather than onto the energy afterwards. Not cosmetic: the
        # MD driver differentiates the summed energy, and nvalchemiops'
        # backward takes its fast, read-free path only when the cotangent it
        # receives is a plain expanded constant. A multiply after the sum
        # turns that into a tensor it inspects on the host at every step.
        charges = charges * math.sqrt(COULOMB_CONSTANT_EV_A)

        batch_idx = torch.repeat_interleave(
            torch.arange(nf, dtype=torch.int32, device=coord.device), nloc
        )
        pbc = self._pbc_on(coord.device)

        # Both backends return the k-space sum MINUS the Ewald self term,
        # which is what we want: the bare k-space sum counts each Gaussian
        # interacting with itself, an artifact of the smearing rather than a
        # physical interaction. See the module docstring.
        if self.method == "pme":
            cached = self._k_cache
            energy = pme_reciprocal_space(
                positions,
                charges,
                cell,
                alpha=self.alpha,
                mesh_dimensions=self._mesh(cell),
                spline_order=self.spline_order,
                batch_idx=batch_idx,
                energy_reduction="atom",
                k_vectors=None if cached is None else cached[0],
                k_squared=None if cached is None else cached[1],
            )
        else:
            # The explicit sum wants alpha per system as a tensor, not a
            # float, and its own k-vector set for this cell.
            alpha = torch.full(
                (nf,), self.alpha, dtype=coord.dtype, device=coord.device
            )
            # Keep the reciprocal vectors connected to the strained cell.
            # Treating them as fixed Cartesian metadata gives correct energies
            # and position forces but an unphysical cell derivative/virial.
            # The integer Miller bounds are still discrete setup metadata; the
            # returned Cartesian vectors themselves must deform with the cell.
            k_vectors = generate_k_vectors_ewald_summation(cell, self.k_cutoff)
            energy = ewald_reciprocal_space(
                positions,
                charges,
                cell,
                k_vectors,
                alpha,
                batch_idx=batch_idx,
                energy_reduction="atom",
            )
        if self.slab_correction:
            # Yeh-Berkowitz: cancels the interaction between a slab and its
            # periodic images across the vacuum. Added to the 3D result, as
            # nvalchemiops' own docstring prescribes.
            energy = energy + compute_slab_correction(
                positions,
                charges,
                cell,
                pbc.expand(nf, 3),
                batch_idx=batch_idx,
                energy_reduction="atom",
            )

        return energy.reshape(nf, nloc, 1)


def system_mesh(settings: dict[str, Any], cell: Any) -> tuple[int, int, int]:
    """The PME mesh a cell needs: at least ``ceil(2 alpha L)`` points along
    each cell vector, and never fewer than ``settings`` asks for.

    ``1 / (2 alpha)`` is the spacing the screening Gaussian needs -- 1.25 A at
    alpha 0.4. A fixed mesh is right for the cell it was chosen for and for no
    other: the water model's (10, 10, 10), exact on its 12.43 A training box,
    was 0.49 meV/atom and 0.0077 eV/A rms off on the 49.7 A 4x4x4 supercell of
    that same box, where this rule's (40, 40, 40) is exact.
    """
    if torch.is_tensor(cell):
        cell = cell.detach().cpu().numpy()
    lengths = np.linalg.norm(np.asarray(cell, dtype=np.float64).reshape(3, 3), axis=1)
    alpha = float(settings.get("alpha", DEFAULT_ALPHA))
    spacing = settings.get("mesh_spacing") or 1.0  # the term's own default
    dims = settings.get("mesh_dimensions") or [None, None, None]
    asked = [
        int(n) if n is not None else math.ceil(length / spacing - 1e-9)
        for n, length in zip(dims, lengths, strict=True)
    ]
    return tuple(
        max(n, math.ceil(2.0 * alpha * length - 1e-9), 2)
        for n, length in zip(asked, lengths, strict=True)
    )


def system_reciprocal(settings: dict[str, Any], cell: Any, pbc: Any) -> dict[str, Any]:
    """The reciprocal-space settings a system needs, from a model's own.

    The term holds no weights, so how the sum is taken is a property of the
    system, not of the checkpoint. The system's ``pbc`` picks the sum -- all
    three axes periodic is the 3D sum, one open axis a slab with the
    Yeh-Berkowitz correction -- and its cell the PME mesh
    (:func:`system_mesh`). ``alpha``, the method and the spline order stay
    the model's.

    ``method: reference`` maps to ``ewald``; training-only keys are dropped
    (:func:`normalise_settings`).
    """
    settings = normalise_settings(settings)
    method = settings.get("method", "pme")
    if method not in METHODS:
        return dict(settings)
    periodic = [bool(p) for p in np.broadcast_to(np.asarray(pbc, dtype=bool), (3,))]
    out = dict(settings)
    if all(periodic):
        out.update(slab_correction=False, pbc=[True, True, True])
    elif sum(periodic) == 2:
        out.update(slab_correction=True, pbc=periodic)
    else:
        raise ValueError(
            f"pbc={periodic} leaves {3 - sum(periodic)} axes open. The periodic "
            "sum covers a bulk cell and a slab (one open axis); a molecule or a "
            "wire runs through the ASE calculator (mace_lr.ase.LongRangeCalculator)."
        )
    if method == "pme":
        out["mesh_dimensions"] = list(system_mesh(settings, cell))
        out["mesh_spacing"] = None
    return out


#: Keys of a MACELR ``reciprocal`` block that describe how the training term
#: handles batches, not the sum itself; the engine drops them.
_TRAINING_ONLY = (
    "isolated",
    "slab_open_axis_length",
    "max_isolated_atoms",
    "mesh_follow_cell",
    "accuracy",
)


def normalise_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """A MACELR model's resolved ``reciprocal`` dict, as this class takes it."""
    out = {k: v for k, v in dict(settings).items() if k not in _TRAINING_ONLY}
    if out.get("method", "pme") == "reference":
        out["method"] = "ewald"
    if out.get("method", "pme") == "pme":
        out.pop("k_cutoff", None)
    else:
        for key in ("mesh_spacing", "mesh_dimensions", "spline_order"):
            out.pop(key, None)
    if out.get("pbc") is None:
        out.pop("pbc", None)
    return out
