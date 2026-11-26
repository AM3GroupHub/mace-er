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

A system with no periodic axis (a molecule, a cluster, a droplet) gets
:class:`SystemIsolatedEnergy` instead (:func:`system_long_range_energy`
picks): the direct erf sum over every pair on the chunked kernel of
:mod:`mace_lr.lr.isolated`, same interface, no mesh, no cell.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import numpy as np
import torch

from mace_lr.lr.cell import inverse_3x3
from mace_lr.lr.induced import induced_charges, induced_dipoles
from mace_lr.lr.isolated import DEFAULT_CHUNK, isolated_erf_energy_chunked
from mace_lr.lr.term import (
    _BATCH_SETTINGS,
    _SUM_SETTINGS,
    DEFAULT_ACCURACY,
    DEFAULT_ALPHA,
    DEFAULT_SPLINE_ORDER,
    _check_pbc_pairing,
    _ewald_per_atom,
    _pme_per_atom,
    _refuse_unknown,
    _require_nvalchemiops,
    _slab_per_atom,
    check_reciprocal_settings,
    pme_mesh,
)
from mace_lr.units import COULOMB_CONSTANT_EV_A

__all__ = [
    "METHODS",
    "SystemIsolatedEnergy",
    "SystemLongRangeEnergy",
    "SystemMultipoleEnergy",
    "system_long_range_energy",
    "system_mesh",
    "system_reciprocal",
]


def _check_inputs(coord: torch.Tensor, charge: torch.Tensor) -> None:
    """Refuse coordinates and charges whose shapes do not describe frames."""
    if coord.ndim != 3 or coord.shape[-1] != 3:
        raise ValueError(f"coord must have shape (nf, nloc, 3), got {coord.shape}")
    if charge.shape != coord.shape[:2]:
        raise ValueError(
            f"charge must have shape (nf, nloc) = {coord.shape[:2]}, got {charge.shape}"
        )


#: The engine's ways of evaluating the reciprocal sum (training's pure-torch
#: ``reference`` maps to ``ewald``, see :func:`normalise_settings`).
METHODS = ("pme", "ewald")


@functools.cache
def _pbc_on(pbc: tuple[bool, bool, bool], device: torch.device) -> torch.Tensor:
    """The periodicity flags as a device tensor, uploaded once per device.

    Building them from the Python tuple at every call is a pageable
    host-to-device copy, which blocks the host until the device has
    drained -- one of the per-step synchronisations the MD engine removes.
    """
    return torch.tensor(pbc, dtype=torch.bool, device=device)


@functools.cache
def _miller_grid(
    mesh: tuple[int, int, int], device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """The ``(nx, ny, nz // 2 + 1, 3)`` Miller indices of a PME mesh (rfft layout)."""
    nx, ny, nz = mesh
    kx = torch.fft.fftfreq(nx, d=1.0, device=device, dtype=dtype) * nx
    ky = torch.fft.fftfreq(ny, d=1.0, device=device, dtype=dtype) * ny
    kz = torch.fft.rfftfreq(nz, d=1.0, device=device, dtype=dtype) * nz
    return torch.stack(torch.meshgrid(kx, ky, kz, indexing="ij"), dim=-1)


class SystemLongRangeEnergy(torch.nn.Module):
    r"""Per-atom reciprocal-space electrostatic energy, in eV.

    Parameters
    ----------
    alpha
        Ewald splitting parameter in inverse angstrom. Not arbitrary here --
        see :mod:`mace_lr.lr.term`.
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
    spline_order
        B-spline interpolation order; must not exceed
        :data:`~mace_lr.lr.term.MAX_SPLINE_ORDER`.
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
        _refuse_unknown(kwargs, _SUM_SETTINGS)
        resolved = check_reciprocal_settings(
            method,
            alpha,
            mesh_spacing=mesh_spacing,
            mesh_dimensions=mesh_dimensions,
            spline_order=spline_order,
            k_cutoff=k_cutoff,
            accuracy=accuracy,
            methods=METHODS,
        )
        _require_nvalchemiops(method)
        pbc = _check_pbc_pairing(
            (True, True, True) if pbc is None else pbc,
            slab_correction,
            allow_isolated=False,
        )

        self.alpha = resolved["alpha"]
        self.method = method
        self.slab_correction = bool(slab_correction)
        self.pbc = pbc
        #: Refuse a degenerate cell at every call. That check reads the device,
        #: so a driver that validates the cell on the host when it changes
        #: (``DistributedEvaluator``) switches it off for its own term.
        self.check_cell = True
        #: PME k-vectors fixed by :meth:`set_k_vectors`, or None to generate
        #: them at every call.
        self._k_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        self.mesh_spacing = resolved["mesh_spacing"]
        self.mesh_dimensions = resolved["mesh_dimensions"]
        self.spline_order = resolved["spline_order"]
        self.k_cutoff = resolved["k_cutoff"]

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
        grid = _miller_grid(mesh, cell.device, cell.dtype)
        reciprocal = 2.0 * math.pi * inverse_3x3(cell.reshape(3, 3))
        k_vectors = grid @ reciprocal.transpose(0, 1)
        k_squared = (k_vectors * k_vectors).sum(-1)
        return k_vectors, k_squared.clamp(min=1e-12)

    def _mesh(self, cell: torch.Tensor) -> tuple[int, int, int]:
        """PME mesh dimensions for this cell (fixed dimensions read nothing back)."""
        dims = self.mesh_dimensions or (None, None, None)
        if all(m is not None for m in dims):
            return tuple(dims)
        lengths = torch.linalg.norm(cell.detach(), dim=-1).max(dim=0).values
        return pme_mesh(lengths.tolist(), self.alpha, self.mesh_spacing, dims, False)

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
                "boundary conditions. A molecule or cluster takes the direct "
                "isolated sum instead: give it pbc all False "
                "(system_long_range_energy then builds SystemIsolatedEnergy)."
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
        pbc = _pbc_on(self.pbc, coord.device)

        # Both backends return the k-space sum MINUS the Ewald self term,
        # which is what we want: the bare k-space sum counts each Gaussian
        # interacting with itself, an artifact of the smearing rather than a
        # physical interaction (see mace_lr.lr.term).
        if self.method == "pme":
            cached = self._k_cache
            energy = _pme_per_atom(
                positions,
                charges,
                cell,
                self.alpha,
                self._mesh(cell),
                self.spline_order,
                batch_idx,
                k_vectors=None if cached is None else cached[0],
                k_squared=None if cached is None else cached[1],
            )
        else:
            energy = _ewald_per_atom(
                positions, charges, cell, self.alpha, self.k_cutoff, batch_idx, nf
            )
        if self.slab_correction:
            # Yeh-Berkowitz: cancels the interaction between a slab and its
            # periodic images across the vacuum.
            energy = energy + _slab_per_atom(
                positions, charges, cell, pbc.expand(nf, 3), batch_idx
            )

        return energy.reshape(nf, nloc, 1)


_KERNEL_DTYPES = {"float32": torch.float32, "float64": torch.float64}


def _as_dtype(value: Any) -> torch.dtype | None:
    if value is None:
        return None
    name = str(value).removeprefix("torch.")
    if name not in _KERNEL_DTYPES:
        raise ValueError(
            f"kernel_dtype must be one of {sorted(_KERNEL_DTYPES)} or None, got {value!r}"
        )
    return _KERNEL_DTYPES[name]


def _dtype_name(dtype: torch.dtype | None) -> str | None:
    return None if dtype is None else str(dtype).removeprefix("torch.")


class SystemIsolatedEnergy(torch.nn.Module):
    r"""The long-range term of a system with no periodic axis: the direct sum.

    The same quantity as :class:`~mace_lr.lr.term.IsolatedLongRangeEnergy`,
    which the periodic sum converges onto as 1/L^3 (no self term, no
    background, no cutoff), on the chunked kernel of
    :mod:`mace_lr.lr.isolated`: a droplet of tens of thousands of atoms
    evaluates in O(chunk N) memory, and a step reads nothing back. Same
    interface as :class:`SystemLongRangeEnergy`; ``box`` is accepted and
    ignored, since a cluster's box is only the neighbour list's.

    Parameters
    ----------
    alpha
        The model's Ewald splitting parameter, in inverse angstrom.
    kernel_dtype
        The dtype the all-pairs kernel runs in: ``None`` for the inputs' own
        (the engine hands the term float64), or a dtype or its name
        (``"float32"``); the inputs are cast in and the energies back out.
        The engine's default is the model's dtype, so a float32 model pays
        float32 for the pair sum (8 + 37 ms per step at 27,000 atoms on a
        GB10, against 0.4 s in float64); ``long_range={"isolated_dtype":
        "float64"}`` asks for the precise sum.
    chunk
        Rows per block of the kernel.
    """

    #: No periodic images: the box is the neighbour list's, not this term's.
    needs_cell = False

    def __init__(
        self,
        alpha: float = DEFAULT_ALPHA,
        method: str = "isolated",
        pbc: tuple[bool, bool, bool] | list[bool] | None = None,
        kernel_dtype: Any = None,
        chunk: int = DEFAULT_CHUNK,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if kwargs:
            raise TypeError(
                f"unexpected isolated-term parameters: {sorted(kwargs)}. Supported: "
                "alpha, method, pbc, kernel_dtype, chunk. Meshes, k-vector cutoffs "
                "and the slab correction describe a sum over periodic images, "
                "which an isolated system has none of."
            )
        if method != "isolated":
            raise ValueError(
                f"SystemIsolatedEnergy is method 'isolated', got {method!r}"
            )
        if pbc is not None and any(bool(p) for p in pbc):
            raise ValueError(
                f"the isolated sum is for a system with no periodic axis, got pbc={list(pbc)}"
            )
        if not float(alpha) > 0.0:
            raise ValueError(f"alpha must be positive, got {alpha}")
        if int(chunk) < 1:
            raise ValueError(f"chunk must be >= 1, got {chunk}")
        self.alpha = float(alpha)
        self.method = "isolated"
        self.pbc = (False, False, False)
        self.slab_correction = False
        self.mesh_spacing = None
        self.mesh_dimensions = None
        self.spline_order = None
        self.k_cutoff = None
        #: Interface parity with the periodic term; there is no cell to check.
        self.check_cell = True
        self.kernel_dtype = _as_dtype(kernel_dtype)
        self.chunk = int(chunk)

    def extra_repr(self) -> str:
        return (
            f"method='isolated', alpha={self.alpha}, "
            f"kernel_dtype={_dtype_name(self.kernel_dtype)}, chunk={self.chunk}"
        )

    def serialize(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "method": self.method,
            "pbc": list(self.pbc),
            "kernel_dtype": _dtype_name(self.kernel_dtype),
            "chunk": self.chunk,
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> SystemIsolatedEnergy:
        return cls(**data)

    def set_k_vectors(self, cell: torch.Tensor | None) -> None:
        """Nothing to fix: the direct sum has no reciprocal vectors."""
        return None

    def forward(
        self,
        coord: torch.Tensor,
        charge: torch.Tensor,
        box: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Per-atom isolated electrostatic energy in eV, ``(nf, nloc, 1)``.

        ``coord`` ``(nf, nloc, 3)`` in angstrom, ``charge`` ``(nf, nloc)`` in
        e; each frame is its own cluster. ``box`` is ignored. ``mask`` zeroes
        the charge of padding atoms, which removes them exactly.
        """
        del box
        _check_inputs(coord, charge)
        nf, nloc = coord.shape[0], coord.shape[1]
        positions = coord.reshape(nf * nloc, 3)
        charges = charge.reshape(nf * nloc)
        if mask is not None:
            charges = charges * mask.reshape(nf * nloc).to(charges.dtype)
        batch = torch.repeat_interleave(
            torch.arange(nf, dtype=torch.long, device=coord.device), nloc
        )
        dtype = coord.dtype if self.kernel_dtype is None else self.kernel_dtype
        energy = isolated_erf_energy_chunked(
            positions.to(dtype),
            charges.to(dtype),
            self.alpha,
            batch=batch,
            chunk=self.chunk,
        )
        return (energy.to(coord.dtype) * COULOMB_CONSTANT_EV_A).reshape(nf, nloc, 1)


class SystemMultipoleEnergy(torch.nn.Module):
    """One system's long-range energy with latent dipoles and induced terms
    (docs/multipoles.md, docs/md.md).

    The MD engine's term for a MACELR model with dipoles or induced terms. It
    wraps the training term's multipole sum,
    :meth:`mace_lr.lr.term.LongRangeEnergy.multipoles` (PME or the explicit
    sum, a slab's Yeh-Berkowitz term, the isolated pair sum), built by
    :meth:`for_model` for one system, and adds the induced charges and dipoles
    as MACELR's forward does (:mod:`mace_lr.lr.induced`). Unlike
    :class:`SystemLongRangeEnergy` it validates its inputs on the host at
    every call.

    ``forward(coord (n, 3), charge (n,), moments, cell (3, 3))`` returns a
    dict: per-atom ``energy`` (eV, the induced energies included),
    ``potential`` Φ (V) and ``field`` E (V/A), ``field_gradient`` ∇E (V/A²,
    traceless) when the model has quadrupoles, and ``induced_charges`` and
    ``induced_dipoles`` when it has them. ``moments`` holds the local
    readouts :meth:`~mace_lr.model.MACELR.forward_graph` returns:
    ``dipoles`` ``(n, 3)``, ``quadrupoles`` ``(n, 3, 3)``, ``kappa``
    ``(n,)``, ``atomic_polarizability`` ``(n,)`` or ``(n, 3, 3)``.
    """

    def __init__(self, term: Any, pbc: Any, neutral: bool | None) -> None:
        super().__init__()
        self.term = term
        self.pbc = tuple(bool(p) for p in pbc)
        #: ``induced_charge.neutral``, or None for a model without induced charges.
        self.neutral = neutral
        #: The engine's switch for a per-call cell check; the training term
        #: wrapped here validates its batch at every call regardless.
        self.check_cell = True

    def set_k_vectors(self, cell: torch.Tensor | None) -> None:
        """Nothing to fix: the training term builds its k-vectors at every call."""
        return None

    @classmethod
    def for_model(
        cls, model: Any, cell: Any, pbc: Any, settings: dict[str, Any] | None = None
    ) -> SystemMultipoleEnergy:
        """``model``'s term for this system: its ``reciprocal`` block with
        ``settings`` applied (alpha may not change), a slab's open axis at the
        length of the cell's open row (the engine keeps the atoms inside it),
        and the PME mesh per axis ``max(trained, ceil(2.7 alpha L))``, or
        ``ceil(3.8 alpha L)`` with quadrupoles, the rule the ASE calculator
        applies to these models (:func:`pme_mesh`)."""
        periodic = [bool(p) for p in np.broadcast_to(np.asarray(pbc, dtype=bool), (3,))]
        if sum(periodic) == 1:
            raise ValueError(
                f"pbc={periodic}: one periodic axis (a wire) is not supported"
            )
        runtime = dict(settings or {})
        if any(periodic):
            lengths = np.linalg.norm(
                np.asarray(cell, dtype=np.float64).reshape(3, 3), axis=1
            )
            if not all(periodic):
                runtime.setdefault("slab_correction", True)
                runtime.setdefault(
                    "slab_open_axis_length", float(lengths[periodic.index(False)])
                )
            term = model.long_range_settings_with(**runtime)[1]
            if term.method == "pme":
                mesh = pme_mesh(
                    lengths.tolist(),
                    term.alpha,
                    term.mesh_spacing,
                    term.mesh_dimensions,
                    follow=True,
                    multipoles=True,
                    quadrupoles=getattr(model.lr_settings, "quadrupole_net", None)
                    is not None,
                )
                runtime.update(mesh_dimensions=list(mesh), mesh_follow_cell=False)
        term = model.long_range_settings_with(**runtime)[1]
        induced = model.lr_settings.induced_charge
        return cls(term, periodic, None if induced is None else bool(induced.neutral))

    def forward(
        self,
        coord: torch.Tensor,
        charge: torch.Tensor,
        moments: dict[str, torch.Tensor],
        cell: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        n = coord.shape[0]
        batch = torch.zeros(n, dtype=torch.long, device=coord.device)
        pbc = torch.tensor([self.pbc], device=coord.device)
        if not any(self.pbc):
            cell = torch.eye(3, dtype=coord.dtype, device=coord.device)
        terms = self.term.multipoles(
            coord,
            charge,
            moments.get("dipoles"),
            cell.reshape(1, 3, 3),
            batch,
            pbc,
            num_graphs=1,
            quadrupoles=moments.get("quadrupoles"),
        )
        energy = terms.energy
        out = {"potential": terms.potential, "field": terms.field}
        if terms.field_gradient is not None:
            out["field_gradient"] = terms.field_gradient
        if "kappa" in moments:
            dq, u_iq = induced_charges(
                terms.potential, moments["kappa"], batch, 1, neutral=self.neutral
            )
            out["induced_charges"] = dq
            energy = energy + u_iq
        if "atomic_polarizability" in moments:
            du, u_iu = induced_dipoles(terms.field, moments["atomic_polarizability"])
            out["induced_dipoles"] = du
            energy = energy + u_iu
        out["energy"] = energy
        return out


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
    return pme_mesh(
        lengths.tolist(),
        alpha,
        settings.get("mesh_spacing"),
        settings.get("mesh_dimensions"),
        follow=True,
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

    No periodic axis is a cluster: the result names ``method: isolated`` with
    the model's ``alpha`` (and ``kernel_dtype`` from a runtime
    ``isolated_dtype``), for :class:`SystemIsolatedEnergy`; a model whose own
    method is ``isolated`` runs on clusters only. One periodic axis (a wire)
    is refused, as is ``isolated_dtype`` on a periodic system.
    """
    kernel_dtype = settings.get("isolated_dtype")
    settings = normalise_settings(settings)
    method = settings.get("method", "pme")
    periodic = [bool(p) for p in np.broadcast_to(np.asarray(pbc, dtype=bool), (3,))]
    if not any(periodic) or method == "isolated":
        if any(periodic):
            raise ValueError(
                f"method 'isolated' sums no periodic images, but pbc={periodic} "
                "marks a periodic axis; a model trained with method 'isolated' "
                "runs on clusters (pbc all False)."
            )
        out: dict[str, Any] = {
            "method": "isolated",
            "alpha": float(settings.get("alpha", DEFAULT_ALPHA)),
            "pbc": [False, False, False],
        }
        if kernel_dtype is not None:
            out["kernel_dtype"] = kernel_dtype
        return out
    if kernel_dtype is not None:
        raise ValueError(
            "isolated_dtype sets the dtype of the isolated sum, which a periodic "
            f"system (pbc={periodic}) does not take"
        )
    if method not in METHODS:
        return dict(settings)
    out = dict(settings)
    if all(periodic):
        out.update(slab_correction=False, pbc=[True, True, True])
    elif sum(periodic) == 2:
        out.update(slab_correction=True, pbc=periodic)
    else:
        raise ValueError(
            f"pbc={periodic} leaves two axes open: a wire (one periodic axis) is "
            "not supported. The engine sums a bulk cell, a slab (one open axis) "
            "and a cluster (no periodic axis)."
        )
    if method == "pme":
        out["mesh_dimensions"] = list(system_mesh(settings, cell))
        out["mesh_spacing"] = None
    return out


def system_long_range_energy(
    settings: dict[str, Any],
    cell: Any,
    pbc: Any,
    default_kernel_dtype: Any = None,
) -> SystemLongRangeEnergy | SystemIsolatedEnergy:
    """The engine's long-range term for one system, from a model's settings.

    :class:`SystemIsolatedEnergy` for a system with no periodic axis (its
    kernel in ``default_kernel_dtype`` unless the settings carry
    ``isolated_dtype``), :class:`SystemLongRangeEnergy` otherwise; the
    settings go through :func:`system_reciprocal`.
    """
    out = system_reciprocal(settings, cell, pbc)
    if out.get("method") == "isolated":
        if default_kernel_dtype is not None:
            out.setdefault("kernel_dtype", default_kernel_dtype)
        return SystemIsolatedEnergy(**out)
    return SystemLongRangeEnergy(**out)


def normalise_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """A MACELR model's resolved ``reciprocal`` dict, as this class takes it.

    The training term's batch handling (:data:`~mace_lr.lr.term._BATCH_SETTINGS`)
    and the isolated term's ``isolated_dtype`` are dropped.
    """
    out = {k: v for k, v in dict(settings).items() if k not in _BATCH_SETTINGS}
    out.pop("isolated_dtype", None)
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
