r"""The long-range (reciprocal-space) electrostatic energy, in MACE's batch layout.

Port of deepmd-lr's ``deepmd_lr/lr/term.py`` -- same constants, same
constructor keys and refusals, same conventions -- for MACE's flat batches:
atoms of all graphs concatenated, ``batch`` (N,) naming each atom's graph,
cells ``(B, 3, 3)`` (or MACE's ``(3B, 3)``), per-graph ``pbc`` ``(B, 3)``.

What this computes, and what it deliberately does not
-----------------------------------------------------
Ewald splits the Coulomb energy into a screened real-space part, a smooth
reciprocal-space part and a self term:

.. math::
    E = \underbrace{\sum_{i<j} \frac{q_i q_j \operatorname{erfc}(\alpha r_{ij})}{r_{ij}}}_{\text{short-ranged}}
      + \underbrace{\frac{2\pi}{V}\sum_{k \neq 0} \frac{e^{-k^2/4\alpha^2}}{k^2}|S(k)|^2}_{\text{long-ranged}}
      - \frac{\alpha}{\sqrt{\pi}}\sum_i q_i^2
      - \frac{\pi Q^2}{2\alpha^2 V}

This module supplies **only the reciprocal sum minus the self term minus the
neutralising background** -- exactly what nvalchemiops returns -- times the
Coulomb constant. The real-space part decays like ``erfc(alpha r)/r`` and is
inside the message-passing cutoff, so the short-range MACE represents it
directly. No neighbour list is needed.

Per-graph boundary dispatch (the MACE addition)
-----------------------------------------------
A MACE batch may mix bulk cells, slabs and molecules. Each graph is classified
from ``pbc``: three periodic axes -> 3D Ewald/PME; two -> the same sum plus
the Yeh-Berkowitz slab correction (``slab_correction=True`` required); none ->
the infinite-volume limit of the same split, ``½ Σ_{j≠i} q_i q_j erf(α r)/r``
summed densely (``isolated="erf"``); one (a wire) -> ``NotImplementedError``.
Periodic and slab graphs are gathered, re-indexed and sent to nvalchemiops in
one call; isolated graphs -- and the dummy cells MACE gives them -- never reach
it. Disabled graphs (``graph_mask`` False, e.g. a ``pt_head`` replay graph)
get zero charges and an identity cell, which is exact: every term is quadratic
in the charges.

Three ways to evaluate the same sum
-----------------------------------
``method="pme"`` (mesh + FFT, O(N log N)) is the training backend.
``method="ewald"`` (explicit k-sum, no interpolation error) is the oracle used
to validate a mesh. ``method="reference"`` is a pure-torch explicit k-sum that
needs no nvalchemiops: slow, exactly consistent between energy and gradient,
the fallback and the tight-tolerance test oracle. Note that nvalchemiops'
PME energy culls B-spline stencil weights below 1e-8 while its gradient path
does not, so PME forces are the exact gradient of a function that differs
from the returned PME energy at the ~1e-7-relative level
(docs/conventions.md); tight finite-difference checks use ``ewald`` or
``reference``.

The self term stays subtracted (deepmd-lr's convention): the bare k-sum
counts each Gaussian interacting with itself, positive-definite in ``q²`` and
biasing charges toward zero.

Slabs
-----
Ewald assumes 3D periodicity; a slab in a padded box still interacts with its
images through the vacuum, and for a polar slab that error decays only as
``exp(−2π L_vac/L_∥)``. ``slab_correction=True`` adds the Yeh-Berkowitz term
(Ballenegger form for charged slabs) to graphs with exactly one open axis.
MACE inflates the open-axis cell row for its neighbour list, so
``slab_open_axis_length`` fixes the length actually used by the sum; the slab
must be contiguous along the open axis (it is unwrapped around the vacuum gap,
and refused if it fills more than half the axis), because the correction uses
raw normal coordinates.

Choosing alpha
--------------
In a full Ewald sum ``alpha`` is arbitrary; here it decides the division of
labour and must leave the network a remainder that dies inside ``r_max``:
``erfc(alpha r_max) ≲ 1e-3`` (6 A -> 0.4, 5 A -> 0.48, 4 A -> 0.6). It must
match between training and MD.
"""

from __future__ import annotations

import math
import sys
import warnings
from typing import Any

import torch

from mace_lr.lr.isolated import isolated_erf_energy_chunked
from mace_lr.lr.reference.ewald_torch import (
    batched_reciprocal_energy_per_atom,
    isolated_erf_energy_per_atom,
    k_cutoff_from_accuracy,
    open_axis_normal,
    slab_correction_per_atom,
)
from mace_lr.lr.reference.multipole_torch import (
    MultipoleTerms,
    batched_multipole_reciprocal,
    isolated_multipole,
    multipole_slab_correction,
)
from mace_lr.units import COULOMB_CONSTANT_EV_A

#: Methods that sum point dipoles as well as charges (docs/multipoles.md).
MULTIPOLE_METHODS = ("pme", "reference")

try:  # nvalchemiops is required for "pme" and "ewald"; "reference" works without it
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

    HAVE_NVALCHEMIOPS = True
except ImportError:  # pragma: no cover - exercised only in a bare environment
    HAVE_NVALCHEMIOPS = False

#: Highest B-spline interpolation order nvalchemiops computes correctly.
#:
#: At order >= 7 ``pme_reciprocal_space`` silently drops the entire
#: reciprocal-space sum and returns minus the self-energy term alone, raising
#: nothing. A hard ceiling, not a tunable.
MAX_SPLINE_ORDER = 6

#: Default B-spline order: the highest that is correct.
DEFAULT_SPLINE_ORDER = 6
#: Quadrupoles need order >= 5: their forces use the third
#: B-spline derivative, which is continuous from order 5 on.
MIN_QUADRUPOLE_SPLINE_ORDER = 5

#: Default Ewald splitting parameter, 1/A: erfc(0.4 * 6 A) = 7e-4 for r_max = 6.
DEFAULT_ALPHA = 0.4

#: Default Ewald k-space accuracy (sets k_cutoff = 2 alpha sqrt(-ln accuracy)).
DEFAULT_ACCURACY = 1e-6

#: Supported ways of evaluating the reciprocal sum.
METHODS = ("pme", "ewald", "reference")

#: Parameters that only mean something for one family of methods. Passing one
#: to the other raises rather than being silently ignored.
_PME_ONLY = ("mesh_spacing", "mesh_dimensions", "spline_order")
_EWALD_ONLY = ("k_cutoff", "accuracy")

#: The reciprocal settings that describe the sum itself; the MD engine's term
#: (:mod:`mace_lr.lr.system`) takes these too.
_SUM_SETTINGS = ("alpha", "method", *_PME_ONLY, *_EWALD_ONLY, "slab_correction", "pbc")

#: The settings that say how the training term treats a batch (graphs without
#: a periodic axis, the slab's open axis, a mesh that follows the cell); the
#: engine drops them.
_BATCH_SETTINGS = (
    "isolated",
    "slab_open_axis_length",
    "max_isolated_atoms",
    "mesh_follow_cell",
    "isolated_kernel",
)

#: The settings that belong to one family of methods (``mesh_follow_cell`` is
#: PME's too): what switching the method at runtime drops.
_METHOD_SETTINGS = (*_PME_ONLY, "mesh_follow_cell", *_EWALD_ONLY)

#: How graphs without any periodic axis are treated.
ISOLATED_MODES = ("erf", "refuse")

#: Which kernel evaluates the isolated sum: the dense definition (any
#: derivative order, (N, N, 3) intermediates), the chunked one
#: (:mod:`mace_lr.lr.isolated`: O(chunk N) memory, first derivatives only),
#: or dense up to ``max_isolated_atoms`` and chunked beyond.
ISOLATED_KERNELS = ("auto", "dense", "chunked")

#: Largest batch the dense O(N^2) isolated kernel takes (``isolated_kernel``).
DEFAULT_MAX_ISOLATED_ATOMS = 5000


def isolated_energy_per_atom(
    positions: torch.Tensor,
    charges: torch.Tensor,
    alpha: float,
    batch: torch.Tensor | None,
    kernel: str = "auto",
    max_dense_atoms: int = DEFAULT_MAX_ISOLATED_ATOMS,
) -> torch.Tensor:
    """The isolated erf sum in e^2/A, ``(N,)``, by the kernel ``isolated_kernel`` names.

    ``"dense"`` is the definition
    (:func:`~mace_lr.lr.reference.ewald_torch.isolated_erf_energy_per_atom`)
    and refuses more than ``max_dense_atoms`` atoms; ``"chunked"`` is
    :func:`~mace_lr.lr.isolated.isolated_erf_energy_chunked`; ``"auto"`` is
    dense up to ``max_dense_atoms`` and chunked beyond, so Hessians and force
    training keep their double backward on small clusters while a droplet
    still evaluates.
    """
    n = positions.shape[0]
    if kernel == "auto":
        kernel = "dense" if n <= max_dense_atoms else "chunked"
    if kernel == "dense":
        if n > max_dense_atoms:
            raise ValueError(
                f"{n} isolated atoms in one batch exceed max_isolated_atoms="
                f"{max_dense_atoms} for the dense O(N^2) kernel; set "
                "isolated_kernel: chunked (first derivatives only) or raise "
                "max_isolated_atoms"
            )
        return isolated_erf_energy_per_atom(positions, charges, alpha, batch=batch)
    return isolated_erf_energy_chunked(positions, charges, alpha, batch=batch)


#: Warn when the vacuum of a slab is thinner than this multiple of the largest
#: in-plane cell length (Yeh-Berkowitz residual ~ exp(-2 pi L_vac / L_par)).
SLAB_VACUUM_RATIO = 1.5


#: ``c`` of the mesh rule ``h <= 1/(c alpha)``: deepmd-lr's 2 for charges.
MESH_RULE = 2.0
#: The rule for dipoles and induced terms: their field needs the B-spline
#: derivative and carries the largest mesh error. On water at alpha 0.71 the
#: charge rule leaves 2.0 meV/A of force error, c = 2.7 (the 24^3 mesh the
#: water models trained on) 0.4 meV/A.
MULTIPOLE_MESH_RULE = 2.7
#: The rule for models with quadrupoles (the user's choice of 2026-11-24):
#: their term weighs the mesh by k². On water at alpha 0.71 with
#: quadrupoles of rms norm 0.3 e·A², c = 2.7 leaves 1.6 meV/A of force
#: error and c = 3.8 about 0.4 meV/A, the dipole rule's level without them
#: (docs/multipoles.md).
QUADRUPOLE_MESH_RULE = 3.8


def _rule(multipoles: bool, quadrupoles: bool = False) -> float:
    if quadrupoles:
        return QUADRUPOLE_MESH_RULE
    return MULTIPOLE_MESH_RULE if multipoles else MESH_RULE


def default_mesh_spacing(
    alpha: float, multipoles: bool = False, quadrupoles: bool = False
) -> float:
    """``min(1.0 A, 1/(c alpha))`` -- deepmd-lr's 1.0 A default, never coarser than the rule
    (``c`` 2, 2.7 with ``multipoles``, 3.8 with ``quadrupoles``)."""
    return min(1.0, 1.0 / (_rule(multipoles, quadrupoles) * alpha))


def follow_cell_mesh(
    alpha: float, length: float, multipoles: bool = False, quadrupoles: bool = False
) -> int:
    """Smallest mesh with spacing <= 1/(c alpha) along an axis of ``length`` A (>= 2);
    ``c`` 2, 2.7 with ``multipoles``, 3.8 with ``quadrupoles``."""
    c = _rule(multipoles, quadrupoles)
    return max(int(math.ceil(c * alpha * length - 1e-9)), 2)


def pme_mesh(
    lengths: Any,
    alpha: float,
    spacing: float | None,
    dims: Any,
    follow: bool,
    multipoles: bool = False,
    quadrupoles: bool = False,
) -> tuple[int, int, int]:
    """The PME mesh for cell vectors of ``lengths`` A: the one rule of the
    training term, the ASE calculator and the MD engine.

    Without ``follow`` (training): a fixed ``dims`` entry as given, else
    ``ceil(L / spacing)``, at least 2. With ``follow`` (simulation, the
    calculator's ``mesh_follow_cell`` and the engine): every axis at least
    ``ceil(c alpha L)``, so never coarser than ``1/(c alpha)``; a fixed entry
    never shrinks and a spacing-derived one is taken with a 1e-9 tolerance
    at exact multiples of the spacing. ``c`` is 2, 2.7 with ``multipoles``
    (:data:`MULTIPOLE_MESH_RULE`) and 3.8 with ``quadrupoles``
    (:data:`QUADRUPOLE_MESH_RULE`).
    """
    dims = dims if dims is not None else (None, None, None)
    spacing = spacing or default_mesh_spacing(alpha, multipoles, quadrupoles)
    if not follow:
        return tuple(
            int(m) if m is not None else max(int(math.ceil(length / spacing)), 2)
            for m, length in zip(dims, lengths, strict=True)
        )
    return tuple(
        max(
            int(m) if m is not None else int(math.ceil(length / spacing - 1e-9)),
            follow_cell_mesh(alpha, length, multipoles, quadrupoles),
        )
        for m, length in zip(dims, lengths, strict=True)
    )


def check_reciprocal_settings(
    method: str,
    alpha: Any,
    *,
    mesh_spacing: float | None = None,
    mesh_dimensions: Any = None,
    spline_order: int = DEFAULT_SPLINE_ORDER,
    k_cutoff: float | None = None,
    accuracy: float = DEFAULT_ACCURACY,
    methods: tuple[str, ...] = METHODS,
    pme_only_extra: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Validate one reciprocal-sum configuration and resolve its defaults.

    Shared by the training term and the MD engine's term
    (:mod:`mace_lr.lr.system`). Cross-method parameters are refused, not
    ignored: a mesh setting silently ignored under ``ewald`` would look
    applied. ``pme_only_extra`` names further PME-only options the caller
    received. ``mesh_dimensions`` may hold ``None`` entries (that axis from
    ``mesh_spacing``, meant for a slab's open axis). Returns ``alpha``,
    ``mesh_spacing``, ``mesh_dimensions``, ``spline_order`` and ``k_cutoff``.
    """
    if method not in methods:
        raise ValueError(f"method must be one of {methods}, got {method!r}")
    if alpha is None or not (float(alpha) > 0.0):
        raise ValueError(f"alpha must be positive, got {alpha}")
    alpha = float(alpha)
    explicit = "/".join(repr(m) for m in methods if m != "pme")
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
    supplied_pme += list(pme_only_extra)
    supplied_ewald = ["k_cutoff"] if k_cutoff is not None else []
    if accuracy != DEFAULT_ACCURACY:
        supplied_ewald.append("accuracy")
    if method != "pme" and supplied_pme:
        raise ValueError(
            f"{supplied_pme} only apply to method='pme'; with method={method!r} "
            "the k-vectors are summed explicitly and there is no mesh. Use "
            "k_cutoff (or accuracy) instead."
        )
    if method == "pme" and supplied_ewald:
        raise ValueError(
            f"{supplied_ewald} only apply to method={explicit}; with method='pme' "
            "the reciprocal sum is evaluated on a mesh. Use mesh_dimensions (or "
            "mesh_spacing) instead."
        )
    if method == "pme":
        if spline_order > MAX_SPLINE_ORDER:
            raise ValueError(
                f"spline_order={spline_order} exceeds the maximum order nvalchemiops "
                f"computes correctly ({MAX_SPLINE_ORDER}). At order >= 7 the "
                "reciprocal-space sum is silently dropped and only the self-energy "
                "is returned, with no error."
            )
        if spline_order < 3:
            raise ValueError(f"spline_order must be at least 3, got {spline_order}")
        if mesh_dimensions is not None:
            dims = tuple(None if m is None else int(m) for m in mesh_dimensions)
            if len(dims) != 3 or any(m is not None and m < 2 for m in dims):
                raise ValueError(
                    "mesh_dimensions must be three integers >= 2 (or null to "
                    f"derive an axis from mesh_spacing), got {mesh_dimensions}"
                )
            mesh_dimensions = None if all(m is None for m in dims) else dims
        if mesh_spacing is None and (
            mesh_dimensions is None or any(m is None for m in mesh_dimensions)
        ):
            mesh_spacing = default_mesh_spacing(alpha)
        if mesh_spacing is not None and mesh_spacing <= 0:
            raise ValueError(f"mesh_spacing must be positive, got {mesh_spacing}")
    else:
        if k_cutoff is None:
            k_cutoff = k_cutoff_from_accuracy(alpha, accuracy)
        if k_cutoff <= 0:
            raise ValueError(f"k_cutoff must be positive, got {k_cutoff}")
    return {
        "alpha": alpha,
        "mesh_spacing": None if mesh_spacing is None else float(mesh_spacing),
        "mesh_dimensions": mesh_dimensions,
        "spline_order": int(spline_order),
        "k_cutoff": None if k_cutoff is None else float(k_cutoff),
    }


def classify_pbc(pbc: torch.Tensor) -> dict[str, torch.Tensor]:
    """Boolean (B,) masks ``periodic`` (3 axes), ``slab`` (2), ``wire`` (1), ``isolated`` (0)."""
    if pbc.ndim != 2 or pbc.shape[1] != 3:
        raise ValueError(f"pbc must have shape (num_graphs, 3), got {tuple(pbc.shape)}")
    n = pbc.to(torch.long).sum(dim=1)
    return {"periodic": n == 3, "slab": n == 2, "wire": n == 1, "isolated": n == 0}


def _require_nvalchemiops(method: str) -> None:
    if not HAVE_NVALCHEMIOPS:
        raise ImportError(
            f"method={method!r} needs nvalchemi-toolkit-ops >= 0.5.0, < 0.6 "
            "(nvalchemiops.torch.interactions.electrostatics); install it or use "
            "method='reference'."
        )


def _refuse_unknown(kwargs: dict[str, Any], supported: tuple[str, ...]) -> None:
    """Refuse unknown settings rather than absorb them.

    A permissive ``**kwargs`` would run a stale config with physics other than
    it asked for; ``rcut`` is the usual one.
    """
    if kwargs:
        raise TypeError(
            f"unexpected long-range parameters: {sorted(kwargs)}. Supported: "
            f"{', '.join(supported)}. Note `rcut` does not exist: this term "
            "computes only the reciprocal-space half of the Ewald sum."
        )


def _check_pbc_pairing(
    pbc: Any, slab_correction: bool, *, allow_isolated: bool = True
) -> tuple[bool, bool, bool]:
    """``pbc`` as three bools, refused unless it pairs with ``slab_correction``.

    One open axis needs the slab correction and the slab correction needs one
    open axis; a wire (one periodic axis) is refused. ``allow_isolated=False``
    (the engine's periodic term) also refuses no periodic axis.
    """
    pbc = tuple(bool(p) for p in pbc)
    if len(pbc) != 3:
        raise ValueError(f"pbc must have three entries, got {pbc}")
    n_periodic = sum(pbc)
    if slab_correction and n_periodic != 2:
        raise ValueError(
            "slab_correction expects exactly one non-periodic axis, but "
            f"pbc={pbc}. Set pbc with False on the slab normal, e.g. "
            "[true, true, false] for a slab stacked along z."
        )
    if not slab_correction and (
        n_periodic == 2 or (not allow_isolated and n_periodic != 3)
    ):
        raise ValueError(
            f"pbc={pbc} marks a non-periodic axis but slab_correction is off. "
            "Running a plain 3D sum on a slab leaves each image interacting "
            "through the vacuum; set slab_correction: true."
        )
    if n_periodic == 1:
        raise NotImplementedError("1D-periodic (wire) systems are not supported")
    return pbc


def _warn_caller(message: str) -> None:
    """``warnings.warn`` attributed to the first frame outside this module and
    ``torch.nn.Module.__call__``: the code that called the term, whatever the
    depth of helpers in between."""
    skip = (__file__, torch.nn.modules.module.__file__)
    frame, level = sys._getframe(0), 1  # noqa: SLF001
    while frame is not None and frame.f_code.co_filename in skip:
        frame, level = frame.f_back, level + 1
    warnings.warn(message, UserWarning, stacklevel=level)


def _supplied(value: Any, unset: Any) -> bool:
    """Whether ``value`` is something other than its unset marker. ``is`` for a
    None marker, so an array value (mesh_dimensions, pbc) is never compared
    elementwise."""
    if unset is None or value is None:
        return value is not unset
    return bool(value != unset)


def _check_isolated_kernel(max_isolated_atoms: int, isolated_kernel: str) -> None:
    if max_isolated_atoms < 1:
        raise ValueError(f"max_isolated_atoms must be >= 1, got {max_isolated_atoms}")
    if isolated_kernel not in ISOLATED_KERNELS:
        raise ValueError(
            f"isolated_kernel must be one of {ISOLATED_KERNELS}, got {isolated_kernel!r}"
        )


def _check_atoms(positions: torch.Tensor, charges: torch.Tensor) -> int:
    """The number of atoms; positions must be ``(N, 3)`` and charges ``(N,)``."""
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(
            f"positions must have shape (N, 3), got {tuple(positions.shape)}"
        )
    n_atoms = positions.shape[0]
    if charges.shape != (n_atoms,):
        raise ValueError(
            f"charges must have shape (N,) = ({n_atoms},), got {tuple(charges.shape)}"
        )
    return n_atoms


def _isolated_sum(
    term: torch.nn.Module,
    positions: torch.Tensor,
    charges: torch.Tensor,
    batch: torch.Tensor,
    graph_mask: torch.Tensor | None,
) -> torch.Tensor:
    """``term``'s isolated erf sum, e^2/A per atom (its ``alpha`` and kernel).

    ``graph_mask`` (``(B,)`` bool, or None) zeroes the charges of disabled
    graphs, which removes them exactly.
    """
    if graph_mask is not None:
        charges = charges * graph_mask[batch].to(charges.dtype)
    return isolated_energy_per_atom(
        positions,
        charges,
        term.alpha,
        batch,
        kernel=term.isolated_kernel,
        max_dense_atoms=term.max_isolated_atoms,
    )


def _isolated_multipoles(
    term: torch.nn.Module,
    positions: torch.Tensor,
    charges: torch.Tensor,
    dipoles: torch.Tensor,
    batch: torch.Tensor,
    graph_mask: torch.Tensor | None,
    quadrupoles: torch.Tensor | None = None,
) -> MultipoleTerms:
    """The isolated erf sum of charges, dipoles and quadrupoles, e^2/A, e/A,
    e/A^2, e/A^3 (dense only)."""
    if graph_mask is not None:
        enabled = graph_mask[batch].to(charges.dtype)
        charges = charges * enabled
        dipoles = dipoles * enabled[:, None]
        if quadrupoles is not None:
            quadrupoles = quadrupoles * enabled[:, None, None]
    n = positions.shape[0]
    if term.isolated_kernel == "chunked" or n > term.max_isolated_atoms:
        raise ValueError(
            f"{n} isolated atoms with dipoles or induced terms: only the dense kernel "
            f"sums dipoles, and it takes at most max_isolated_atoms="
            f"{term.max_isolated_atoms}; raise max_isolated_atoms"
        )
    return isolated_multipole(
        positions, charges, dipoles, term.alpha, batch=batch, quadrupoles=quadrupoles
    )


def _to_ev(terms: MultipoleTerms) -> MultipoleTerms:
    """e^2/A, e/A, e/A^2, e/A^3 -> eV, V, V/A, V/A^2 (a None field gradient stays None)."""
    return MultipoleTerms(
        *(None if t is None else t * COULOMB_CONSTANT_EV_A for t in terms)
    )


# ---------------------------------------------------------------------- kernels
# The nvalchemiops calls, shared by the training term and the MD engine's
# term. Each returns e^2/A per atom for the charges it is given, minus the
# self term (and the background of a charged cell) where that applies;
# ``batch_idx`` is int32.


def _pme_per_atom(
    positions: torch.Tensor,
    charges: torch.Tensor,
    cell: torch.Tensor,
    alpha: float,
    mesh: tuple[int, int, int],
    spline_order: int,
    batch_idx: torch.Tensor,
    k_vectors: torch.Tensor | None = None,
    k_squared: torch.Tensor | None = None,
) -> torch.Tensor:
    """The PME sum; ``k_vectors``/``k_squared`` are generated per call unless given."""
    return pme_reciprocal_space(
        positions,
        charges,
        cell,
        alpha=alpha,
        mesh_dimensions=mesh,
        spline_order=spline_order,
        batch_idx=batch_idx,
        energy_reduction="atom",
        k_vectors=k_vectors,
        k_squared=k_squared,
    )


def _ewald_per_atom(
    positions: torch.Tensor,
    charges: torch.Tensor,
    cell: torch.Tensor,
    alpha: float,
    k_cutoff: float,
    batch_idx: torch.Tensor,
    num_graphs: int,
) -> torch.Tensor:
    """The explicit k-sum (``alpha`` per graph as a tensor, as nvalchemiops wants it)."""
    alpha_per_graph = torch.full(
        (num_graphs,), alpha, dtype=positions.dtype, device=positions.device
    )
    # The k-vectors are generated from the (possibly strained) cell at every
    # call: k-vectors detached from the cell give correct energies and forces
    # but a wrong cell derivative, i.e. virial.
    k_vectors = generate_k_vectors_ewald_summation(cell, k_cutoff)
    return ewald_reciprocal_space(
        positions,
        charges,
        cell,
        k_vectors,
        alpha_per_graph,
        batch_idx=batch_idx,
        energy_reduction="atom",
    )


def _slab_per_atom(
    positions: torch.Tensor,
    charges: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    batch_idx: torch.Tensor,
) -> torch.Tensor:
    """The Yeh-Berkowitz slab correction, added to the 3D sum as nvalchemiops prescribes."""
    return compute_slab_correction(
        positions, charges, cell, pbc, batch_idx=batch_idx, energy_reduction="atom"
    )


class LongRangeEnergy(torch.nn.Module):
    r"""Per-atom reciprocal-space electrostatic energy, in eV.

    Holds **no parameters and no buffers**: settings are plain attributes, so
    the module adds nothing to a state dict and can be rebuilt from
    :meth:`serialize` with different runtime choices (method, mesh) while
    ``alpha`` stays with the model.

    Parameters
    ----------
    alpha
        Ewald splitting parameter, 1/A. Not arbitrary here (module docstring).
    method
        ``"pme"`` | ``"ewald"`` | ``"reference"``.
    mesh_spacing
        PME only. Mesh spacing in A; per-graph mesh ``max(2, ceil(|a_i|/h))``
        from the cell, a step function of the cell (see ``mesh_dimensions``).
        Default ``min(1.0, 1/(2 alpha))``.
    mesh_dimensions
        PME only. Fixed mesh ``(nx, ny, nz)``; an entry may be ``None`` to
        derive that axis from ``mesh_spacing`` (meant for a slab's open axis).
        Prefer a fixed mesh whenever the cell can change (NPT, any strain
        derivative): a spacing-derived mesh jumps a grid point when a cell
        length crosses a multiple of the spacing.
    spline_order
        PME only. B-spline order, 3..:data:`MAX_SPLINE_ORDER`.
    k_cutoff, accuracy
        Ewald/reference only. Largest |k| included, 1/A; derived from
        ``accuracy`` as ``2 alpha sqrt(-ln accuracy)`` when not given.
    slab_correction
        Add the Yeh-Berkowitz term to graphs with exactly one open axis. Off by
        default; a 2D-periodic graph is refused while it is off.
    pbc
        Optional explicit periodicity for deepmd-lr parity. When given, every
        graph's ``pbc`` must equal it. Leave ``None`` for per-graph dispatch.
    isolated
        ``"erf"`` (default): graphs with no periodic axis get the dense
        ``erf(alpha r)/r`` sum. ``"refuse"``: such graphs raise.
    slab_open_axis_length
        Length, in A, substituted for the open-axis cell row of slab graphs
        before the sum (MACE inflates that row for its neighbour list).
    max_isolated_atoms
        Largest batch of isolated atoms the dense O(N^2) kernel takes.
    isolated_kernel
        ``"auto"`` (default): the dense kernel up to ``max_isolated_atoms``
        atoms, the chunked one (:mod:`mace_lr.lr.isolated`) beyond;
        ``"dense"`` refuses larger batches; ``"chunked"`` always blocks.
        Only the dense kernel has second derivatives (Hessians, force
        training).
    """

    #: The periodic term is only defined with a cell (parity with deepmd-lr).
    needs_cell = True

    def __init__(
        self,
        alpha: float = DEFAULT_ALPHA,
        method: str = "pme",
        mesh_spacing: float | None = None,
        mesh_dimensions: tuple[int | None, ...] | list[int | None] | None = None,
        spline_order: int = DEFAULT_SPLINE_ORDER,
        k_cutoff: float | None = None,
        accuracy: float = DEFAULT_ACCURACY,
        slab_correction: bool = False,
        pbc: tuple[bool, bool, bool] | list[bool] | None = None,
        isolated: str = "erf",
        slab_open_axis_length: float | None = None,
        max_isolated_atoms: int = DEFAULT_MAX_ISOLATED_ATOMS,
        mesh_follow_cell: bool = False,
        isolated_kernel: str = "auto",
        **kwargs: Any,
    ) -> None:
        super().__init__()
        _refuse_unknown(kwargs, (*_SUM_SETTINGS, *_BATCH_SETTINGS))
        resolved = check_reciprocal_settings(
            method,
            alpha,
            mesh_spacing=mesh_spacing,
            mesh_dimensions=mesh_dimensions,
            spline_order=spline_order,
            k_cutoff=k_cutoff,
            accuracy=accuracy,
            pme_only_extra=("mesh_follow_cell",) if mesh_follow_cell else (),
        )
        if method in ("pme", "ewald"):
            _require_nvalchemiops(method)
        if pbc is not None:
            pbc = _check_pbc_pairing(pbc, slab_correction)
        if isolated not in ISOLATED_MODES:
            raise ValueError(
                f"isolated must be one of {ISOLATED_MODES}, got {isolated!r}"
            )
        if slab_open_axis_length is not None:
            if not slab_correction:
                raise ValueError(
                    "slab_open_axis_length only applies with slab_correction: true"
                )
            if slab_open_axis_length <= 0:
                raise ValueError(
                    f"slab_open_axis_length must be positive, got {slab_open_axis_length}"
                )
        _check_isolated_kernel(max_isolated_atoms, isolated_kernel)

        self.alpha = resolved["alpha"]
        self.method = method
        self.slab_correction = bool(slab_correction)
        self.pbc = pbc
        self.mesh_spacing = resolved["mesh_spacing"]
        self.mesh_dimensions = resolved["mesh_dimensions"]
        self.spline_order = resolved["spline_order"]
        self.k_cutoff = resolved["k_cutoff"]
        self.accuracy = float(accuracy)
        self.isolated = isolated
        self.slab_open_axis_length = (
            None if slab_open_axis_length is None else float(slab_open_axis_length)
        )
        self.max_isolated_atoms = int(max_isolated_atoms)
        self.mesh_follow_cell = bool(mesh_follow_cell)
        self.isolated_kernel = str(isolated_kernel)

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Models saved before mesh_follow_cell existed keep their mesh.
        state.setdefault("mesh_follow_cell", False)
        state.setdefault("isolated_kernel", "auto")
        super().__setstate__(state)

    # ------------------------------------------------------------------ config
    def extra_repr(self) -> str:
        if self.method == "pme":
            core = (
                f"method='pme', alpha={self.alpha}, mesh_spacing={self.mesh_spacing}, "
                f"mesh_dimensions={self.mesh_dimensions}, spline_order={self.spline_order}"
            )
        else:
            core = (
                f"method={self.method!r}, alpha={self.alpha}, k_cutoff={self.k_cutoff}"
            )
        return (
            core
            + f", slab_correction={self.slab_correction}, isolated={self.isolated!r}"
        )

    def serialize(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "alpha": self.alpha,
            "method": self.method,
            "slab_correction": self.slab_correction,
            "pbc": None if self.pbc is None else list(self.pbc),
            "isolated": self.isolated,
        }
        if self.method == "pme":
            data.update(
                mesh_spacing=self.mesh_spacing,
                mesh_dimensions=None
                if self.mesh_dimensions is None
                else list(self.mesh_dimensions),
                spline_order=self.spline_order,
            )
            if self.mesh_follow_cell:
                data["mesh_follow_cell"] = True
        else:
            data.update(k_cutoff=self.k_cutoff)
        if self.slab_open_axis_length is not None:
            data["slab_open_axis_length"] = self.slab_open_axis_length
        if self.max_isolated_atoms != DEFAULT_MAX_ISOLATED_ATOMS:
            data["max_isolated_atoms"] = self.max_isolated_atoms
        if self.isolated_kernel != "auto":
            data["isolated_kernel"] = self.isolated_kernel
        return data

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> LongRangeEnergy:
        return cls(**data)

    # --------------------------------------------------------------- helpers
    def mesh_for_cell(
        self,
        cell: torch.Tensor,
        follow: bool | None = None,
        multipoles: bool = False,
        quadrupoles: bool = False,
    ) -> tuple[int, int, int]:
        """PME mesh for one (3, 3) cell (:func:`pme_mesh`): fixed dimensions,
        or ceil(|a_i| / h); with ``follow`` (default: ``mesh_follow_cell``)
        never coarser than ``1/(2 alpha)`` on any axis, as in the MD engine,
        ``1/(2.7 alpha)`` with ``multipoles`` or ``1/(3.8 alpha)`` with
        ``quadrupoles``."""
        return pme_mesh(
            cell.detach().norm(dim=-1).tolist(),
            self.alpha,
            self.mesh_spacing,
            self.mesh_dimensions,
            self.mesh_follow_cell if follow is None else follow,
            multipoles,
            quadrupoles,
        )

    def unwrap_slabs(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor,
        pbc: torch.Tensor,
        batch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(positions, cell)`` as the slab term sees them (:meth:`_prepare_slabs`).

        Every graph with one open axis gets its open-axis row fixed and its
        atoms shifted by whole periods of that row, so that the slab is
        contiguous along its normal; other graphs are returned unchanged. The
        shifts are constants, so derivatives with respect to ``positions``
        are those of the raw positions. ``cell`` is ``(G, 3, 3)``, ``pbc``
        ``(G, 3)``.
        """
        slab = classify_pbc(pbc)["slab"]
        if not bool(slab.any()):
            return positions, cell
        return self._prepare_slabs(
            positions, cell, pbc, batch, slab, torch.ones_like(slab)
        )

    def _prepare_slabs(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor,
        pbc: torch.Tensor,
        batch: torch.Tensor,
        is_slab: torch.Tensor,
        enabled: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fix the open-axis row and unwrap slab graphs along their normal.

        Returns ``(positions, cell)`` with, for every enabled slab graph, the
        open-axis row replaced by ``n̂ · slab_open_axis_length`` (if set) and
        the atoms shifted by integer multiples of that row so the slab is
        contiguous. Raises if a slab fills more than half of the open axis.
        """
        cell = cell.clone()
        positions = positions.clone()
        for g in is_slab.nonzero(as_tuple=True)[0].tolist():
            if not bool(enabled[g]):
                continue
            open_axis = int((~pbc[g]).to(torch.long).argmax())
            normal = open_axis_normal(cell[g], open_axis)
            if self.slab_open_axis_length is not None:
                row = normal * self.slab_open_axis_length
                gi = torch.tensor([g], device=cell.device)
                ai = torch.tensor([open_axis], device=cell.device)
                cell = cell.index_put((gi, ai), row.unsqueeze(0))
            length = (cell[g, open_axis] * normal).sum()
            idx = (batch == g).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            frac = (positions[idx] @ normal) / length
            frac_det = frac.detach()
            wrapped = torch.remainder(frac_det, 1.0)
            order = torch.sort(wrapped).values
            gaps = torch.cat(
                [order[1:] - order[:-1], (order[0] + 1.0 - order[-1]).unsqueeze(0)]
            )
            largest = int(gaps.argmax())
            gap_end = order[
                (largest + 1) % order.numel()
            ]  # first atom above the vacuum gap
            extent = 1.0 - float(gaps[largest])
            if extent >= 0.5:
                raise ValueError(
                    f"slab graph {g} fills {extent:.0%} of its open axis (length "
                    f"{float(length):.2f} A); the slab must be contiguous and occupy "
                    "less than half of the axis. Increase slab_open_axis_length or "
                    "check the positions."
                )
            new_frac = torch.remainder(wrapped - gap_end, 1.0) + gap_end
            shift = torch.round(new_frac - frac_det)  # integer periods per atom
            if bool((shift != 0).any()):
                positions = positions.index_put(
                    (idx,),
                    positions[idx]
                    + shift.unsqueeze(1) * cell[g, open_axis].unsqueeze(0),
                )
            p1, p2 = (open_axis + 1) % 3, (open_axis + 2) % 3
            l_par = float(max(cell[g, p1].detach().norm(), cell[g, p2].detach().norm()))
            l_vac = (1.0 - extent) * float(length)
            if l_vac < SLAB_VACUUM_RATIO * l_par:
                _warn_caller(
                    f"slab graph {g}: vacuum {l_vac:.1f} A is less than "
                    f"{SLAB_VACUUM_RATIO} x the in-plane length {l_par:.1f} A; the "
                    "Yeh-Berkowitz residual scales as exp(-2 pi L_vac / L_par) -- "
                    "lengthen the open axis (slab_open_axis_length)."
                )
        return positions, cell

    def _periodic_energy(
        self,
        positions: torch.Tensor,
        charges: torch.Tensor,
        cell: torch.Tensor,
        batch_long: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        """``recip - self - background`` per atom (e^2/A) for re-indexed graphs."""
        batch_i32 = batch_long.to(torch.int32).contiguous()
        if self.method == "reference":
            return batched_reciprocal_energy_per_atom(
                positions,
                charges,
                cell,
                batch_long,
                self.alpha,
                self.k_cutoff,
                num_graphs,
            )
        if self.method == "ewald":
            return _ewald_per_atom(
                positions,
                charges,
                cell,
                self.alpha,
                self.k_cutoff,
                batch_i32,
                num_graphs,
            ).to(positions.dtype)
        # PME: one call per distinct mesh (fixed mesh or identical cells -> one call).
        meshes = [self.mesh_for_cell(cell[g]) for g in range(num_graphs)]
        groups: dict[tuple[int, int, int], list[int]] = {}
        for g, mesh in enumerate(meshes):
            groups.setdefault(mesh, []).append(g)
        if len(groups) == 1:
            return _pme_per_atom(
                positions,
                charges,
                cell,
                self.alpha,
                meshes[0],
                self.spline_order,
                batch_i32,
            )
        out = torch.zeros_like(charges)
        for mesh, graph_ids in groups.items():
            gid = torch.tensor(graph_ids, dtype=torch.long, device=positions.device)
            sel = torch.zeros(num_graphs, dtype=torch.bool, device=positions.device)
            sel[gid] = True
            atom_idx = sel[batch_long].nonzero(as_tuple=True)[0]
            remap = torch.full(
                (num_graphs,), -1, dtype=torch.long, device=positions.device
            )
            remap[gid] = torch.arange(len(graph_ids), device=positions.device)
            sub_batch = remap[batch_long[atom_idx]].to(torch.int32).contiguous()
            energy = _pme_per_atom(
                positions[atom_idx],
                charges[atom_idx],
                cell[gid],
                self.alpha,
                mesh,
                self.spline_order,
                sub_batch,
            )
            out = out.index_add(0, atom_idx, energy)
        return out

    def _add_slab_correction(
        self,
        energy: torch.Tensor,
        positions: torch.Tensor,
        charges: torch.Tensor,
        cell: torch.Tensor,
        pbc: torch.Tensor,
        batch_long: torch.Tensor,
        is_slab: torch.Tensor,
    ) -> torch.Tensor:
        """``energy`` plus the Yeh-Berkowitz term of the slab graphs (re-indexed graphs)."""
        charges = charges * is_slab[batch_long].to(charges.dtype)
        if self.method != "reference":
            batch_i32 = batch_long.to(torch.int32).contiguous()
            correction = _slab_per_atom(positions, charges, cell, pbc, batch_i32)
            return energy + correction.to(energy.dtype)
        for g in is_slab.nonzero(as_tuple=True)[0].tolist():
            idx = (batch_long == g).nonzero(as_tuple=True)[0]
            open_axis = int((~pbc[g]).to(torch.long).argmax())
            energy = energy.index_add(
                0,
                idx,
                slab_correction_per_atom(
                    positions[idx], charges[idx], cell[g], open_axis
                ),
            )
        return energy

    def _check_batch(
        self,
        positions: torch.Tensor,
        charges: torch.Tensor,
        cell: torch.Tensor | None,
        batch: torch.Tensor | None,
        pbc: torch.Tensor | None,
        graph_mask: torch.Tensor | None,
        num_graphs: int | None,
    ) -> tuple[Any, ...]:
        """Validate one forward's inputs and fill in their defaults.

        Returns ``(cell (B, 3, 3), batch (N,) int64, pbc (B, 3) bool,
        graph_mask (B,) bool or None, num_graphs, kinds)``, ``kinds`` from
        :func:`classify_pbc`; graphs this term cannot sum are refused.
        """
        if cell is None:
            raise ValueError(
                "The long-range term requires a cell, but cell is None. Ewald "
                "summation needs periodic boundary conditions; for graphs without a "
                "cell pass pbc=[False, False, False] and a dummy cell, and the "
                "isolated erf(alpha r)/r sum is used instead."
            )
        n_atoms = _check_atoms(positions, charges)
        cell = cell.reshape(-1, 3, 3)
        if num_graphs is None:
            num_graphs = cell.shape[0]
        if cell.shape[0] != num_graphs:
            raise ValueError(f"cell has {cell.shape[0]} graphs, expected {num_graphs}")
        device = positions.device
        if batch is None:
            if num_graphs != 1:
                raise ValueError("batch is required when there is more than one graph")
            batch = torch.zeros(n_atoms, dtype=torch.long, device=device)
        if batch.shape != (n_atoms,):
            raise ValueError(f"batch must have shape (N,), got {tuple(batch.shape)}")
        batch = batch.to(torch.long)
        if n_atoms > 1 and bool((batch[1:] < batch[:-1]).any()):
            raise ValueError(
                "atoms must be grouped by graph (batch nondecreasing); a shuffled "
                "batch index is silently wrong for the explicit Ewald sum."
            )
        if pbc is None:
            pbc = torch.ones((num_graphs, 3), dtype=torch.bool, device=device)
        pbc = pbc.to(device=device, dtype=torch.bool)
        if pbc.shape != (num_graphs, 3):
            raise ValueError(
                f"pbc must have shape ({num_graphs}, 3), got {tuple(pbc.shape)}"
            )
        if self.pbc is not None:
            expected = torch.tensor(self.pbc, dtype=torch.bool, device=device)
            if not bool((pbc == expected).all()):
                raise ValueError(
                    f"this term was configured for pbc={list(self.pbc)} but a graph has "
                    f"different periodicity: {pbc.tolist()}"
                )
        if graph_mask is not None:
            graph_mask = graph_mask.to(device=device, dtype=torch.bool)
            if graph_mask.shape != (num_graphs,):
                raise ValueError(f"graph_mask must have shape ({num_graphs},)")

        kinds = classify_pbc(pbc)
        if bool(kinds["wire"].any()):
            raise NotImplementedError(
                "1D-periodic (wire) graphs are not supported: "
                f"pbc={pbc[kinds['wire']].tolist()}"
            )
        if bool(kinds["slab"].any()) and not self.slab_correction:
            raise ValueError(
                "a graph has exactly one non-periodic axis but slab_correction is off. "
                "Running a plain 3D sum on a slab leaves each image interacting through "
                "the vacuum; set slab_correction: true (and slab_open_axis_length)."
            )
        if bool(kinds["isolated"].any()) and self.isolated != "erf":
            raise ValueError(
                "a graph has no periodic axis and isolated='refuse'; set isolated: erf "
                "to use the direct erf(alpha r)/r sum for such graphs."
            )
        return cell, batch, pbc, graph_mask, num_graphs, kinds

    def _periodic_and_slab(
        self,
        positions: torch.Tensor,
        charges: torch.Tensor,
        cell: torch.Tensor,
        batch: torch.Tensor,
        pbc: torch.Tensor,
        graph_mask: torch.Tensor | None,
        sel_graphs: torch.Tensor,
        slab: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The graphs ``sel_graphs`` (periodic, or slabs: ``slab``), gathered and
        re-indexed into one kernel call.

        Returns their atoms' indices and their per-atom energies, e^2/A.
        Disabled graphs get zero charges and an identity cell.
        """
        g = self._gather_periodic(
            positions, charges, None, cell, batch, pbc, graph_mask, sel_graphs, slab
        )
        e_p = self._periodic_energy(
            g["positions"], g["charges"], g["cell"], g["batch"], g["num_graphs"]
        )
        if bool(g["is_slab"].any()):
            e_p = self._add_slab_correction(
                e_p,
                g["positions"],
                g["charges"],
                g["cell"],
                g["pbc"],
                g["batch"],
                g["is_slab"],
            )
        return g["atom_idx"], e_p

    def _gather_periodic(
        self,
        positions: torch.Tensor,
        charges: torch.Tensor,
        dipoles: torch.Tensor | None,
        cell: torch.Tensor,
        batch: torch.Tensor,
        pbc: torch.Tensor,
        graph_mask: torch.Tensor | None,
        sel_graphs: torch.Tensor,
        slab: torch.Tensor,
        quadrupoles: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """The graphs ``sel_graphs``, re-indexed, with disabled graphs zeroed
        (charges, dipoles, quadrupoles) and given an identity cell, and slabs
        unwrapped."""
        device = positions.device
        num_graphs = sel_graphs.shape[0]
        gid = sel_graphs.nonzero(as_tuple=True)[0]
        atom_idx = sel_graphs[batch].nonzero(as_tuple=True)[0]
        remap = torch.full((num_graphs,), -1, dtype=torch.long, device=device)
        remap[gid] = torch.arange(gid.numel(), device=device)
        batch_p = remap[batch[atom_idx]]
        pos_p = positions[atom_idx]
        q_p = charges[atom_idx]
        cell_p = cell[gid]
        pbc_p = pbc[gid]
        enabled_all = (
            torch.ones(num_graphs, dtype=torch.bool, device=device)
            if graph_mask is None
            else graph_mask
        )
        enabled = enabled_all[gid]
        is_slab = slab[gid]
        u_p = None if dipoles is None else dipoles[atom_idx]
        quad_p = None if quadrupoles is None else quadrupoles[atom_idx]
        if not bool(enabled.all()):
            q_p = q_p * enabled[batch_p].to(q_p.dtype)
            if u_p is not None:
                u_p = u_p * enabled[batch_p].to(u_p.dtype)[:, None]
            if quad_p is not None:
                quad_p = quad_p * enabled[batch_p].to(quad_p.dtype)[:, None, None]
            eye = torch.eye(3, dtype=cell_p.dtype, device=device).expand_as(cell_p)
            cell_p = torch.where(enabled[:, None, None], cell_p, eye)
        if bool(is_slab.any()):
            pos_p, cell_p = self._prepare_slabs(
                pos_p, cell_p, pbc_p, batch_p, is_slab, enabled
            )
        volume = torch.linalg.det(cell_p.detach()).abs()
        if bool((volume[enabled] <= 1e-12).any()):
            raise ValueError(
                "the long-range term requires a non-degenerate cell, but a periodic "
                "graph has zero volume. A collapsed or unset cell cannot define "
                "periodic images (nvalchemiops would return NaN silently)."
            )
        return {
            "atom_idx": atom_idx,
            "positions": pos_p,
            "charges": q_p,
            "dipoles": u_p,
            "quadrupoles": quad_p,
            "cell": cell_p,
            "pbc": pbc_p,
            "batch": batch_p,
            "is_slab": is_slab,
            "num_graphs": gid.numel(),
        }

    def _periodic_multipoles(self, g: dict[str, Any]) -> MultipoleTerms:
        """recip − self − background (+ the slab term) of charges, dipoles and
        quadrupoles, e^2/A, e/A, e/A^2 (and e/A^3), for the gathered graphs ``g``."""
        pos, q, u, cell = g["positions"], g["charges"], g["dipoles"], g["cell"]
        quad = g.get("quadrupoles")
        batch, num_graphs = g["batch"], g["num_graphs"]
        if self.method == "reference":
            terms = batched_multipole_reciprocal(
                pos,
                q,
                u,
                cell,
                batch,
                self.alpha,
                self.k_cutoff,
                num_graphs,
                quadrupoles=quad,
            )
        else:
            from mace_lr.lr.multipole_pme import multipole_pme

            meshes = [
                self.mesh_for_cell(
                    cell[k], multipoles=True, quadrupoles=quad is not None
                )
                for k in range(num_graphs)
            ]
            groups: dict[tuple[int, int, int], list[int]] = {}
            for k, mesh in enumerate(meshes):
                groups.setdefault(mesh, []).append(k)
            energy, potential = torch.zeros_like(q), torch.zeros_like(q)
            field = torch.zeros_like(pos)
            gradient = None if quad is None else torch.zeros_like(quad)
            for mesh, graph_ids in groups.items():
                gid = torch.tensor(graph_ids, dtype=torch.long, device=pos.device)
                sel = torch.zeros(num_graphs, dtype=torch.bool, device=pos.device)
                sel[gid] = True
                idx = sel[batch].nonzero(as_tuple=True)[0]
                remap = torch.full(
                    (num_graphs,), -1, dtype=torch.long, device=pos.device
                )
                remap[gid] = torch.arange(len(graph_ids), device=pos.device)
                part = multipole_pme(
                    pos[idx],
                    q[idx],
                    u[idx],
                    cell[gid],
                    remap[batch[idx]],
                    self.alpha,
                    mesh,
                    self.spline_order,
                    num_graphs=len(graph_ids),
                    quadrupoles=None if quad is None else quad[idx],
                )
                energy = energy.index_add(0, idx, part.energy.to(q.dtype))
                potential = potential.index_add(0, idx, part.potential.to(q.dtype))
                field = field.index_add(0, idx, part.field.to(pos.dtype))
                if gradient is not None:
                    gradient = gradient.index_add(
                        0, idx, part.field_gradient.to(quad.dtype)
                    )
            terms = MultipoleTerms(energy, potential, field, gradient)
        if bool(g["is_slab"].any()):
            energy, potential, field, gradient = terms
            for k in g["is_slab"].nonzero(as_tuple=True)[0].tolist():
                idx = (batch == k).nonzero(as_tuple=True)[0]
                open_axis = int((~g["pbc"][k]).to(torch.long).argmax())
                yb = multipole_slab_correction(
                    pos[idx],
                    q[idx],
                    u[idx],
                    cell[k],
                    open_axis,
                    quadrupoles=None if quad is None else quad[idx],
                )
                energy = energy.index_add(0, idx, yb.energy)
                potential = potential.index_add(0, idx, yb.potential)
                field = field.index_add(0, idx, yb.field)
                if gradient is not None:
                    gradient = gradient.index_add(0, idx, yb.field_gradient)
            terms = MultipoleTerms(energy, potential, field, gradient)
        return terms

    # ---------------------------------------------------------------- forward
    def forward(
        self,
        positions: torch.Tensor,
        charges: torch.Tensor,
        cell: torch.Tensor | None,
        batch: torch.Tensor | None = None,
        pbc: torch.Tensor | None = None,
        graph_mask: torch.Tensor | None = None,
        num_graphs: int | None = None,
    ) -> torch.Tensor:
        """Per-atom long-range electrostatic energy, eV, shape ``(N,)``.

        Parameters
        ----------
        positions
            ``(N, 3)`` A -- the tensor forces and virials are taken against
            (the strained ``data["positions"]`` inside MACE).
        charges
            ``(N,)`` e, already projected to each graph's total charge.
        cell
            ``(B, 3, 3)`` or MACE's ``(3B, 3)``, rows are lattice vectors; the
            strained cell when a virial is wanted. Required.
        batch
            ``(N,)`` int64 graph index per atom, nondecreasing (MACE's
            ``data["batch"]``). Defaults to a single graph.
        pbc
            ``(B, 3)`` bool per-graph periodicity (MACE's ``data["pbc"]``).
            Defaults to fully periodic.
        graph_mask
            Optional ``(B,)`` bool; ``False`` disables the term for a graph
            exactly (zero energy, zero gradients).
        num_graphs
            Number of graphs; defaults to ``cell.shape[0]``.
        """
        cell, batch, pbc, graph_mask, num_graphs, kinds = self._check_batch(
            positions, charges, cell, batch, pbc, graph_mask, num_graphs
        )
        out = torch.zeros(
            positions.shape[0], dtype=positions.dtype, device=positions.device
        )
        periodic = kinds["periodic"] | kinds["slab"]
        if bool(periodic.any()):
            atom_idx, energy = self._periodic_and_slab(
                positions,
                charges,
                cell,
                batch,
                pbc,
                graph_mask,
                periodic,
                kinds["slab"],
            )
            out = out.index_add(0, atom_idx, energy.to(out.dtype))
        if bool(kinds["isolated"].any()):
            atom_idx = kinds["isolated"][batch].nonzero(as_tuple=True)[0]
            energy = _isolated_sum(
                self,
                positions[atom_idx],
                charges[atom_idx],
                batch[atom_idx],
                graph_mask,
            )
            out = out.index_add(0, atom_idx, energy.to(out.dtype))
        return out * COULOMB_CONSTANT_EV_A

    def multipoles(
        self,
        positions: torch.Tensor,
        charges: torch.Tensor,
        dipoles: torch.Tensor | None,
        cell: torch.Tensor | None,
        batch: torch.Tensor | None = None,
        pbc: torch.Tensor | None = None,
        graph_mask: torch.Tensor | None = None,
        num_graphs: int | None = None,
        quadrupoles: torch.Tensor | None = None,
    ) -> MultipoleTerms:
        """The same sum for charges, point dipoles and point quadrupoles, with
        the potential, field and field gradient.

        Returns per-atom ``energy`` (eV), ``potential`` Φ_i = ∂E/∂q_i (V) and
        ``field`` E_i = −∂E/∂u_i (V/A), the fields of every periodic image and,
        for slabs, of the Yeh-Berkowitz term (docs/multipoles.md), and with
        quadrupoles the traceless ``field_gradient`` ∇E_i = −2 ∂E/∂Q_i (V/A²;
        None without them). Arguments as :meth:`forward`, plus ``dipoles``
        ``(N, 3)`` e·A (None: zero) and ``quadrupoles`` ``(N, 3, 3)`` e·A² (the
        paper's traceless second moment; None: none).
        """
        if self.method not in MULTIPOLE_METHODS:
            raise ValueError(
                f"dipoles and induced terms run on method {MULTIPOLE_METHODS}, not "
                f"{self.method!r} (docs/multipoles.md)"
            )
        cell, batch, pbc, graph_mask, num_graphs, kinds = self._check_batch(
            positions, charges, cell, batch, pbc, graph_mask, num_graphs
        )
        if dipoles is None:
            dipoles = torch.zeros_like(positions)
        if dipoles.shape != positions.shape:
            raise ValueError(
                f"dipoles must have shape (N, 3), got {tuple(dipoles.shape)}"
            )
        gradient = None
        if quadrupoles is not None:
            if quadrupoles.shape != (positions.shape[0], 3, 3):
                raise ValueError(
                    f"quadrupoles must have shape (N, 3, 3), got {tuple(quadrupoles.shape)}"
                )
            gradient = torch.zeros_like(quadrupoles)
        energy = torch.zeros_like(charges)
        potential = torch.zeros_like(charges)
        field = torch.zeros_like(positions)
        periodic = kinds["periodic"] | kinds["slab"]
        if bool(periodic.any()):
            g = self._gather_periodic(
                positions,
                charges,
                dipoles,
                cell,
                batch,
                pbc,
                graph_mask,
                periodic,
                kinds["slab"],
                quadrupoles=quadrupoles,
            )
            part = self._periodic_multipoles(g)
            energy = energy.index_add(0, g["atom_idx"], part.energy.to(energy.dtype))
            potential = potential.index_add(
                0, g["atom_idx"], part.potential.to(potential.dtype)
            )
            field = field.index_add(0, g["atom_idx"], part.field.to(field.dtype))
            if gradient is not None:
                gradient = gradient.index_add(
                    0, g["atom_idx"], part.field_gradient.to(gradient.dtype)
                )
        if bool(kinds["isolated"].any()):
            idx = kinds["isolated"][batch].nonzero(as_tuple=True)[0]
            part = _isolated_multipoles(
                self,
                positions[idx],
                charges[idx],
                dipoles[idx],
                batch[idx],
                graph_mask,
                quadrupoles=None if quadrupoles is None else quadrupoles[idx],
            )
            energy = energy.index_add(0, idx, part.energy.to(energy.dtype))
            potential = potential.index_add(0, idx, part.potential.to(potential.dtype))
            field = field.index_add(0, idx, part.field.to(field.dtype))
            if gradient is not None:
                gradient = gradient.index_add(
                    0, idx, part.field_gradient.to(gradient.dtype)
                )
        return _to_ev(MultipoleTerms(energy, potential, field, gradient))


class IsolatedLongRangeEnergy(torch.nn.Module):
    r"""The same long-range energy for systems with no cell (``method="isolated"``).

    Every graph is treated as isolated whatever its ``pbc`` or ``cell`` say
    (deepmd-lr parity; with per-graph dispatch you normally want
    :class:`LongRangeEnergy` with ``isolated="erf"`` instead). Ewald splits
    Coulomb at ``alpha`` into a screened part the network learns and a smooth
    part supplied here:

    .. math::
        \sum_{i<j} \frac{q_i q_j}{r_{ij}}
          = \sum_{i<j} \frac{q_i q_j \operatorname{erfc}(\alpha r_{ij})}{r_{ij}}
          + \sum_{i<j} \frac{q_i q_j \operatorname{erf}(\alpha r_{ij})}{r_{ij}}

    The second sum is what the periodic term evaluates in reciprocal space;
    without a cell it is summed directly and it is the *same quantity*: put a
    cluster in a cube of side L and ``recip - self - background`` converges
    onto it as 1/L^3. No self term (j != i), no background, no cutoff.
    """

    needs_cell = False
    METHOD = "isolated"

    def __init__(
        self,
        alpha: float = DEFAULT_ALPHA,
        method: str | None = None,
        mesh_spacing: float | None = None,
        mesh_dimensions=None,
        spline_order: int = DEFAULT_SPLINE_ORDER,
        k_cutoff: float | None = None,
        accuracy: float = DEFAULT_ACCURACY,
        slab_correction: bool = False,
        pbc=None,
        isolated: str = "erf",
        slab_open_axis_length: float | None = None,
        max_isolated_atoms: int = DEFAULT_MAX_ISOLATED_ATOMS,
        isolated_kernel: str = "auto",
        **kwargs: Any,
    ) -> None:
        super().__init__()
        del method
        # Periodic settings are accepted at their defaults (a normalised config
        # carries them) but a value somebody chose is refused: a setting that
        # looks applied but is not is the worst configuration bug.
        supplied = [
            name
            for name, value, unset in (
                ("mesh_spacing", mesh_spacing, None),
                ("mesh_dimensions", mesh_dimensions, None),
                ("spline_order", spline_order, DEFAULT_SPLINE_ORDER),
                ("k_cutoff", k_cutoff, None),
                ("accuracy", accuracy, DEFAULT_ACCURACY),
                ("slab_correction", slab_correction, False),
                ("pbc", pbc, None),
                ("slab_open_axis_length", slab_open_axis_length, None),
                ("mesh_follow_cell", kwargs.pop("mesh_follow_cell", False), False),
            )
            if _supplied(value, unset)
        ]
        if kwargs:
            supplied += sorted(kwargs)
        if supplied:
            raise ValueError(
                f"{sorted(supplied)} do not apply to method='isolated', which takes "
                "only `alpha` (and max_isolated_atoms, isolated_kernel). Meshes, "
                "k-vector cutoffs, `slab_correction` and `pbc` all describe a sum over "
                "periodic images; an isolated system has none, so these would be "
                "silently ignored."
            )
        if isolated != "erf":
            raise ValueError("method='isolated' implies isolated='erf'")
        if alpha is None or not (float(alpha) > 0.0):
            raise ValueError(f"alpha must be positive, got {alpha}")
        _check_isolated_kernel(max_isolated_atoms, isolated_kernel)
        self.alpha = float(alpha)
        self.method = self.METHOD
        self.max_isolated_atoms = int(max_isolated_atoms)
        self.isolated_kernel = str(isolated_kernel)

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Models saved before isolated_kernel existed: the dense kernel for
        # small graphs, as before, and the chunked one beyond the cap.
        state.setdefault("isolated_kernel", "auto")
        super().__setstate__(state)

    def extra_repr(self) -> str:
        return f"method='{self.METHOD}', alpha={self.alpha}"

    def serialize(self) -> dict[str, Any]:
        data = {"alpha": self.alpha, "method": self.METHOD}
        if self.max_isolated_atoms != DEFAULT_MAX_ISOLATED_ATOMS:
            data["max_isolated_atoms"] = self.max_isolated_atoms
        if self.isolated_kernel != "auto":
            data["isolated_kernel"] = self.isolated_kernel
        return data

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> IsolatedLongRangeEnergy:
        return cls(**data)

    def forward(
        self,
        positions: torch.Tensor,
        charges: torch.Tensor,
        cell: torch.Tensor | None = None,
        batch: torch.Tensor | None = None,
        pbc: torch.Tensor | None = None,
        graph_mask: torch.Tensor | None = None,
        num_graphs: int | None = None,
    ) -> torch.Tensor:
        """Per-atom energy, eV, ``(N,)``. ``cell`` and ``pbc`` are ignored."""
        del cell, pbc
        n_atoms = _check_atoms(positions, charges)
        if batch is None:
            batch = torch.zeros(n_atoms, dtype=torch.long, device=positions.device)
        batch = batch.to(torch.long)
        if graph_mask is not None:
            graph_mask = graph_mask.to(device=positions.device, dtype=torch.bool)
        energy = _isolated_sum(self, positions, charges, batch, graph_mask)
        return energy * COULOMB_CONSTANT_EV_A

    def multipoles(
        self,
        positions: torch.Tensor,
        charges: torch.Tensor,
        dipoles: torch.Tensor | None,
        cell: torch.Tensor | None = None,
        batch: torch.Tensor | None = None,
        pbc: torch.Tensor | None = None,
        graph_mask: torch.Tensor | None = None,
        num_graphs: int | None = None,
        quadrupoles: torch.Tensor | None = None,
    ) -> MultipoleTerms:
        """Charges, dipoles and quadrupoles: per-atom energy (eV), potential
        (V), field (V/A) and, with quadrupoles, field gradient (V/A²)."""
        del cell, pbc, num_graphs
        n_atoms = _check_atoms(positions, charges)
        if dipoles is None:
            dipoles = torch.zeros_like(positions)
        if batch is None:
            batch = torch.zeros(n_atoms, dtype=torch.long, device=positions.device)
        batch = batch.to(torch.long)
        if graph_mask is not None:
            graph_mask = graph_mask.to(device=positions.device, dtype=torch.bool)
        return _to_ev(
            _isolated_multipoles(
                self,
                positions,
                charges,
                dipoles,
                batch,
                graph_mask,
                quadrupoles=quadrupoles,
            )
        )


#: Either long-range term; same ``forward`` signature and ``(N,)`` eV result.
LongRangeTerm = LongRangeEnergy | IsolatedLongRangeEnergy

#: Every way of evaluating the long-range sum, by ``method``.
TERM_CLASSES: dict[str, type[torch.nn.Module]] = {
    "pme": LongRangeEnergy,
    "ewald": LongRangeEnergy,
    "reference": LongRangeEnergy,
    IsolatedLongRangeEnergy.METHOD: IsolatedLongRangeEnergy,
}


def build_long_range_energy(settings: dict[str, Any]) -> torch.nn.Module:
    """Construct the long-range term named by ``settings["method"]`` (default pme).

    The single place that maps a config or a checkpoint onto a term class, so
    the model and its deserializer cannot drift apart on which one to build.
    """
    method = settings.get("method", "pme")
    if method not in TERM_CLASSES:
        raise ValueError(f"method must be one of {tuple(TERM_CLASSES)}, got {method!r}")
    return TERM_CLASSES[method](**settings)
