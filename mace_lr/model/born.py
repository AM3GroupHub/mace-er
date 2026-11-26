"""Born effective charges of the batched model by explicit autograd, any depth.

The charge part comes in two forms, both local and translation invariant,
with ``d_ij = r_j - r_i`` (minimum image along periodic axes), ``q`` the
projected charges and ``q~`` the raw ones (before the total-charge
projection):

* ``"pair"``, form (B), deepmd-lr's definition and ``main``'s engine form
  (:func:`mace_lr.nvalchemi.born.edge_born_response`), the default:

  .. math::
      Z_{i,ab} = q_i \\delta_{ab} + \\tfrac12 \\sum_j d_{ij,a}
      \\left( \\frac{\\partial \\tilde q_i}{\\partial r_{j,b}}
           + \\frac{\\partial \\tilde q_j}{\\partial r_{i,b}} \\right).

  It obeys the acoustic sum rule exactly, but it is the derivative of the
  charges' moment only when the charge flow is made of antisymmetric pair
  transfers.
* ``"moment"``, form (A), the local ``∂P/∂r`` of ``P = Σ_j q_j r_j``
  (docs/multipoles.md), for tests and comparisons:

  .. math::
      Z_{i,ab} = q_i \\delta_{ab} + \\sum_j d_{ij,a}
      \\frac{\\partial \\tilde q_j}{\\partial r_{i,b}}.

  The exact derivative of ``Σ_j q_j r_j`` has one more term, the moment of
  the projection, which spreads the raw charge that a move of atom ``i``
  creates evenly over all ``N`` atoms: ``+ (r_i − r̄) ⊗ ∇_i Q̃``, with ``Q̃``
  the raw total charge and ``r̄`` the atoms' mean position. It is left out
  along every axis (the user's decision of 2026-11-16).
  Along a periodic axis it has no value of its own, as it depends on the
  image taken for every atom of the cell. Along an open axis it has one, but
  it grows with the system: in a water slab its normal row grows linearly
  with the thickness (hopper job 713771), so an atom's Born charge would
  depend on its distance from the slab's middle. Without it the form is
  local and smooth in time, and misses the acoustic sum rule by exactly the
  response of the raw total charge to a uniform strain ``ε``, ``Σ_i Z_i =
  Q I − (∂Q̃/∂ε)ᵀ``, in a cell, a slab and a molecule alike: an amount per
  atom that does not fall with the system's size (``Q̃`` grows with it), and
  that training on cells of one size does not constrain (PR #11). The rule
  is imposed afterwards, as a correction, by shifting the mean
  (``sum_rule``); the pair form obeys it as it is. Along an open axis the
  current ``Σ_i Z_i v_i`` is therefore not the time derivative of the
  model's ``polarization`` (``Σ_j q_j r_j`` there): the two differ by
  ``Σ_i (r_i − r̄) (∇_i Q̃ · v_i)`` and by the shift's current. Spectra are
  taken from the current.

**The default form is ``"pair"``** since 2026-11-24, in
:func:`born_charges_reference`, :func:`born_charges_multipole`'s ``Z_q`` and
the MD engine (``born_form``). The moment form misses the acoustic sum rule
before the shift, so it is kept for tests and comparisons. ``"moment"`` gives
the ``∂P/∂r`` numbers of 2026-11-11 to 2026-11-24 wherever it is passed.

Two ways to take the charges' Jacobian (``method``):

* ``"jacobian"``: autograd, one backward per atom: slow, independent of the
  engine's edge assembly, and valid for any depth as long as every pair
  interacts through one image, i.e. the receptive field ``receptive_hops *
  r_max`` (:func:`mace_lr.model.locality.receptive_hops`) is below half the
  shortest cell height (refused otherwise: use a supercell).
* ``"edges"``: for a receptive field of one ``r_max`` (one interaction layer),
  where an edge vector ``d_e = r_rcv − r_snd`` enters only the raw charge of
  its receiver. One backward of ``Σ q~`` through the explicit-edge forward
  (``forward_graph``) gives ``g_e = ∂q~_rcv/∂d_e``, and both forms are sums
  over each atom's edges, as the engine assembles them:
  ``Z_moment,i = q_i I − Σ_{snd=i} d_e ⊗ g_e`` and ``Z_pair,i = q_i I + ½
  Σ_{rcv=i} d_e ⊗ g_e − ½ Σ_{snd=i} d_e ⊗ g_e``. ``"auto"`` (the default of
  :func:`born_charges_multipole`) takes it whenever it applies.

A slab is first unwrapped along its normal, as the slab term unwraps it.

The graph is built on the GPU when the model is on one (``neighbor_list="auto"``,
:mod:`mace_lr.gpu_graph`), else by MACE's host path; ``"cpu"`` forces the latter.
The two agree to round-off.
"""

from __future__ import annotations

from operator import index
from typing import Any

import numpy as np
import torch

from mace_lr.io import data_loader
from mace_lr.lr.reference.ewald_torch import open_axis_normal
from mace_lr.model.locality import receptive_hops

__all__ = [
    "BORN_FORMS",
    "BORN_METHODS",
    "born_charges_multipole",
    "born_charges_reference",
    "phase_jacobian",
    "phase_scalars",
]

#: The forms of the charge part (module docstring).
BORN_FORMS = ("pair", "moment")

#: How the charges' Jacobian is taken (module docstring).
BORN_METHODS = ("auto", "edges", "jacobian")


def _uses_edges(model: Any, method: str) -> bool:
    """Whether ``method`` resolves to the edge assembly for ``model``."""
    if method not in BORN_METHODS:
        raise ValueError(f"method must be one of {BORN_METHODS}, got {method!r}")
    local = receptive_hops(model) == 1 and hasattr(model, "forward_graph")
    if method == "edges" and not local:
        raise ValueError(
            "the edge assembly needs a receptive field of one r_max (one "
            "interaction layer, or local blocks for layers 2+); use "
            "method='jacobian'"
        )
    return local and method != "jacobian"


def _minimum_image(delta: torch.Tensor, cell: torch.Tensor, pbc) -> torch.Tensor:
    """``delta`` ``(..., 3)`` folded to the nearest image along the periodic axes."""
    frac = delta @ torch.linalg.inv(cell)
    periodic = torch.tensor(list(pbc), device=delta.device)
    frac = torch.where(periodic, frac - torch.round(frac), frac)
    return frac @ cell


def _check_receptive_field(model: Any, cell: np.ndarray, pbc: tuple[bool, ...]) -> None:
    """Refuse a cell in which the receptive field reaches two images of a neighbour.

    The Born tensor's pair vectors are then ambiguous; a supercell resolves it.
    """
    r_max = float(model.r_max)
    hops = receptive_hops(model)
    reach = hops * r_max
    if not any(pbc):
        return
    volume = abs(np.linalg.det(cell))
    heights = [
        volume / np.linalg.norm(np.cross(cell[(k + 1) % 3], cell[(k + 2) % 3]))
        for k in range(3)
        if pbc[k]
    ]
    if 2.0 * reach >= min(heights):
        raise ValueError(
            f"the receptive field {reach:.2f} A ({hops} x r_max {r_max}) "
            "reaches more than one image of a neighbour in this "
            f"cell (shortest periodic height {min(heights):.2f} A): the Born "
            "tensor's pair vectors are then ambiguous. Use a supercell."
        )


def _slab_offset(
    model: Any, positions: torch.Tensor, cell: torch.Tensor, pbc: tuple[bool, ...]
) -> torch.Tensor | None:
    """Constant shifts ``(N, 3)`` that make a slab contiguous along its normal, as
    the slab term does (:meth:`~mace_lr.lr.term.LongRangeEnergy.unwrap_slabs`);
    None for anything but a slab."""
    if sum(pbc) != 2:
        return None
    pos = positions.detach()
    unwrapped, _ = model.long_range_energy.unwrap_slabs(
        pos,
        cell[None],
        torch.tensor([pbc], device=pos.device),
        torch.zeros(pos.shape[0], dtype=torch.long, device=pos.device),
    )
    return unwrapped - pos


def _open_part(
    spread: torch.Tensor, cell: torch.Tensor, pbc: tuple[bool, ...]
) -> torch.Tensor:
    """``spread`` ``(m, 3)`` restricted to the open axes: all of it without a
    periodic axis, its component along the normal for a slab, zero in bulk."""
    if not any(pbc):
        return spread
    if sum(pbc) == 2:
        normal = open_axis_normal(cell, pbc.index(False))
        return (spread @ normal)[:, None] * normal
    return torch.zeros_like(spread)


def _model_data(
    model: Any,
    atoms: Any,
    head: str | None,
    total_charge_key: str,
    neighbor_list: str,
) -> dict[str, torch.Tensor]:
    """``atoms`` as one MACE batch dict on the model's device, in its dtype."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    loader = data_loader(
        model,
        [atoms],
        head=head,
        total_charge_key=total_charge_key,
        batch_size=1,
        device=device,
        neighbor_list=neighbor_list,
    )
    batch = next(iter(loader)).to(device)
    return {
        k: v.to(dtype) if torch.is_tensor(v) and v.is_floating_point() else v
        for k, v in batch.to_dict().items()
    }


def _charge_born(
    model: Any,
    atoms: Any,
    *,
    forms: tuple[str, ...],
    head: str | None,
    total_charge_key: str,
    n_atoms: int | None,
    rows_per_backward: int,
    neighbor_list: str = "auto",
    data: dict[str, torch.Tensor] | None = None,
    method: str = "jacobian",
) -> dict[str, np.ndarray]:
    """The charge part of the Born tensor in each of ``forms`` (:data:`BORN_FORMS`),
    from one pass over the Jacobian of the raw charges, taken by ``method``
    (:data:`BORN_METHODS`). ``data`` is ``atoms``'s batch (:func:`_model_data`)
    when the caller has built it already."""
    if not hasattr(model, "charge_readouts"):
        raise ValueError("Born charges need a MACELR (a model with a charge head)")
    unknown = [f for f in forms if f not in BORN_FORMS]
    if unknown:
        raise ValueError(f"form must be one of {BORN_FORMS}, got {unknown[0]!r}")
    if "moment" in forms and getattr(model, "effective_charge_filter", None):
        raise ValueError(
            "the moment form differentiates the projected charges, and a charge "
            "filter makes them nonlinear in the raw ones; turn it off with "
            "set_charge_filter(False)"
        )
    n = len(atoms)
    m = n if n_atoms is None else index(n_atoms)
    rows = index(rows_per_backward)
    if not 1 <= m <= n:
        raise ValueError(f"n_atoms must be between 1 and {n}, got {m}")
    if rows < 1:
        raise ValueError("rows_per_backward must be positive")
    device = next(model.parameters()).device
    pbc = tuple(bool(p) for p in atoms.pbc)
    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    _check_receptive_field(model, cell, pbc)
    if data is None:
        data = _model_data(model, atoms, head, total_charge_key, neighbor_list)
    dtype = next(model.parameters()).dtype
    cell_t = torch.as_tensor(cell, dtype=dtype, device=device)
    if _uses_edges(model, method):
        return _charge_born_edges(model, data, forms, m)

    def evaluate(rows: int) -> dict[str, np.ndarray]:
        positions = data["positions"].detach().clone().requires_grad_(True)
        out = model(
            {**data, "positions": positions}, training=False, compute_force=False
        )
        raw = out["charges_raw"]
        pos = positions.detach()
        offset = _slab_offset(model, pos, cell_t, pbc)
        if offset is not None:
            pos = pos + offset
        delta = pos[None, :, :] - pos[:m, None, :]  # delta[i, j] = r_j - r_i
        if any(pbc):
            delta = _minimum_image(delta, cell_t, pbc)
        eye = out["charges"][:m, None, None].detach() * torch.eye(
            3, dtype=dtype, device=device
        )
        born = {form: eye.clone() for form in forms}
        if not raw.requires_grad:
            return {form: z.cpu().numpy() for form, z in born.items()}
        # Contract each Jacobian block immediately: keep neither the full
        # Jacobian nor an N x N identity, even when only m atoms are requested.
        for start in range(0, n, rows):
            stop = min(start + rows, n)
            last = stop == n
            if rows == 1:
                (g,) = torch.autograd.grad(
                    raw[start], positions, retain_graph=not last, allow_unused=True
                )
                if g is not None:
                    g = g[None]
            else:
                cotangent = raw.new_zeros((stop - start, n))
                cotangent[
                    torch.arange(stop - start, device=device),
                    torch.arange(start, stop, device=device),
                ] = 1
                (g,) = torch.autograd.grad(
                    raw,
                    positions,
                    grad_outputs=cotangent,
                    retain_graph=not last,
                    is_grads_batched=True,
                    allow_unused=True,
                )
            if g is None:
                continue
            # J[j, i, b] = d raw_j / d r_{i,b}: Σ_j d_ij ⊗ ∂q~_j/∂r_i
            flow = torch.einsum("ija,jib->iab", delta[:, start:stop], g[:, :m])
            if "moment" in born:
                born["moment"] += flow
            if "pair" in born:
                born["pair"] += 0.5 * flow
                if start < m:
                    end = min(stop, m)
                    born["pair"][start:end] += 0.5 * torch.einsum(
                        "ija,ijb->iab", delta[start:end], g[: end - start]
                    )
        return {form: z.cpu().numpy() for form, z in born.items()}

    try:
        return evaluate(rows)
    except RuntimeError as exc:
        if rows == 1 or not any(
            message in str(exc).lower()
            for message in (
                "vmap",
                "batching",
                "doesn't have storage",
                "is_grads_batched",
                "out of memory",
            )
        ):
            raise
    return evaluate(1)


def _charge_born_edges(
    model: Any,
    data: dict[str, torch.Tensor],
    forms: tuple[str, ...],
    m: int,
) -> dict[str, np.ndarray]:
    """:func:`_charge_born` for a receptive field of one ``r_max``: one backward
    of the raw charges through the explicit-edge forward (module docstring)."""
    charges = model(data, training=False, compute_force=False)["charges"].detach()
    pos = data["positions"].detach()
    edge_index = data["edge_index"]
    snd, rcv = edge_index[0], edge_index[1]
    vec = (pos[rcv] - pos[snd] + data["shifts"]).detach().requires_grad_(True)
    head = data["head"][0] if "head" in data else 0
    raw = model.forward_graph(data["node_attrs"], edge_index, vec, head=head)[
        "charges_raw"
    ]
    eye = charges[:, None, None] * torch.eye(3, dtype=pos.dtype, device=pos.device)
    born = {form: eye.clone() for form in forms}
    g = None
    if raw.requires_grad:
        (g,) = torch.autograd.grad(raw.sum(), vec, allow_unused=True)
    if g is not None:
        vec = vec.detach()
        outer = vec[:, :, None] * g[:, None, :]  # d_e ⊗ ∂q~_rcv/∂d_e
        if "moment" in born:
            born["moment"].index_add_(0, snd, -outer)
        if "pair" in born:
            born["pair"].index_add_(0, rcv, 0.5 * outer)
            born["pair"].index_add_(0, snd, -0.5 * outer)
    return {form: z[:m].cpu().numpy() for form, z in born.items()}


def _sum_rule(z: np.ndarray, total: float | np.ndarray = 0.0) -> np.ndarray:
    """``z`` with its mean shifted so that ``Σ_i Z_i = total`` (the acoustic sum rule).

    ``total`` is a ``(3, 3)`` matrix, or a number for that number times the
    identity.
    """
    target = total * np.eye(3) if np.ndim(total) == 0 else np.asarray(total)
    return z - (z.sum(0) - target) / len(z)


def born_charges_reference(
    model: Any,
    atoms: Any,
    *,
    head: str | None = None,
    total_charge_key: str = "total_charge",
    n_atoms: int | None = None,
    rows_per_backward: int = 64,
    form: str = "pair",
    neighbor_list: str = "auto",
    method: str = "jacobian",
    sum_rule: bool = True,
) -> np.ndarray:
    """``(N, 3, 3)`` Born tensors (``eps_inf = 1``, the model's own sign).

    ``form`` is ``"pair"`` (form (B), qNEP's Eq. 28; the default since
    2026-11-24, as the MD engine's and ``born_charges_multipole``'s ``Z_q``)
    or ``"moment"`` (form (A), the local ``∂P/∂r``; the default from
    2026-11-12 to 2026-11-24; module docstring). ``n_atoms`` restricts the result to the
    first atoms (a supercell built with ``atoms.repeat`` lists the original
    cell first, so a model whose receptive field exceeds half the cell is
    evaluated on a supercell and read off its first image).
    ``rows_per_backward`` Jacobian rows are taken in one batched backward
    (``is_grads_batched``); 1 falls back to a loop. A batched backward holds
    ``rows`` copies of the graph's gradients at once: on a large cell
    (thousands of atoms) lower ``rows_per_backward`` or use 1, or the
    backward can exhaust the GPU's memory. A batched backward that fails (no
    batching rule, or out of memory) is retried one row at a time.
    ``neighbor_list`` says where the graph is built (module docstring).
    ``method`` (:data:`BORN_METHODS`) is ``"jacobian"`` by default, so that
    this stays a check independent of the engine's edge assembly.
    ``sum_rule`` (default) shifts the mean so that ``Σ_i Z_i = Σ_i q_i I``, as
    :func:`born_charges_multipole` does: a correction for the moment form in
    a cell, a slab and a molecule alike (module docstring), round-off for the
    pair form. With ``n_atoms`` the shift is taken over those atoms,
    which is the whole cell's shift when they are one image of a supercell
    built with ``atoms.repeat``. ``False`` returns the raw tensors.
    """
    data = _model_data(model, atoms, head, total_charge_key, neighbor_list)
    born = _charge_born(
        model,
        atoms,
        forms=(form,),
        head=head,
        total_charge_key=total_charge_key,
        n_atoms=n_atoms,
        rows_per_backward=rows_per_backward,
        data=data,
        method=method,
    )[form]
    if not sum_rule:
        return born
    charges = model(data, training=False, compute_force=False)["charges"]
    return _sum_rule(born, float(charges[: len(born)].detach().sum()))


def _phase_polarization_jacobian(
    charges: torch.Tensor,
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: tuple[bool, ...],
    offset: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""``(N, 3, 3)``: ``Z_{i,ab} = ∂P_a/∂r_{i,b}`` of ``P`` defined per lattice axis.

    Along a periodic axis ``k`` the polarization is the Berry phase at the
    smallest reciprocal vector, ``P̃_k = Σ_j q_j e^{2πi s_{j,k}} / (2πi)``
    (``s`` fractional), and its derivative is taken against the phase of atom
    ``i`` (LES ``bec.py``, the paper's Eq. 28); along an open axis it is the
    plain moment ``Σ_j q_j s_{j,k}``. Both are mapped back to Cartesian
    components with ``cellᵀ``. For position-independent charges either gives
    ``q_i δ_ab``. ``offset`` (constant, ``(N, 3)``) is added to the positions
    first: the unwrapping of a slab (:func:`_slab_offset`).
    """
    grads = []
    for re, im, theta in phase_scalars(charges, positions, cell, pbc, offset):
        (g_re,) = torch.autograd.grad(re, positions, retain_graph=True)
        g_im = None
        if im is not None:
            (g_im,) = torch.autograd.grad(im, positions, retain_graph=True)
        grads.append((g_re, g_im, theta))
    return phase_jacobian(grads, cell)


def phase_scalars(
    charges: torch.Tensor,
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: tuple[bool, ...],
    offset: torch.Tensor | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]]:
    """The scalars whose position gradients make :func:`_phase_polarization_jacobian`,
    one triple per lattice axis: ``(Σ q cos θ, Σ q sin θ, θ)`` along a periodic
    axis (``θ = 2π s``, detached), ``(Σ q s, None, None)`` along an open one.
    The MD engine takes their gradients through its partitions instead."""
    inv = torch.linalg.inv(cell)
    frac = (positions if offset is None else positions + offset) @ inv
    out = []
    for k in range(3):
        if pbc[k]:
            theta = 2.0 * torch.pi * frac[:, k]
            out.append(
                (
                    (charges * torch.cos(theta)).sum(),
                    (charges * torch.sin(theta)).sum(),
                    theta.detach(),
                )
            )
        else:
            out.append(((charges * frac[:, k]).sum(), None, None))
    return out


def phase_jacobian(grads: list, cell: torch.Tensor) -> torch.Tensor:
    """``(N, 3, 3)`` from the gradients ``(g_re, g_im, θ)`` (or ``(g, None, None)``
    along an open axis) of :func:`phase_scalars`' triples, in their order."""
    g0 = grads[0][0]
    jac = torch.zeros(g0.shape[0], 3, 3, dtype=g0.dtype, device=g0.device)
    for k, (g_re, g_im, theta) in enumerate(grads):
        if theta is not None:
            # P̃ = (Re + i Im) / (2πi); dephase by e^{-iθ_i}, keep the real part
            th = theta[:, None]
            jac[:, k] = (g_im * torch.cos(th) - g_re * torch.sin(th)) / (2.0 * torch.pi)
        else:
            jac[:, k] = g_re
    return torch.einsum("kc,ikb->icb", cell, jac)


def born_charges_multipole(
    model: Any,
    atoms: Any,
    *,
    head: str | None = None,
    total_charge_key: str = "total_charge",
    rows_per_backward: int = 64,
    neighbor_list: str = "auto",
    method: str = "auto",
    sum_rule: bool = True,
    form: str = "pair",
) -> dict[str, np.ndarray]:
    r"""Born tensors ``(N, 3, 3)`` of a model with dipoles or induced terms (docs/multipoles.md).

    * ``Z_q`` -- the latent charges in ``form`` (:data:`BORN_FORMS`): the pair
      form (B) by default since 2026-11-24, or ``"moment"``, the local
      ``∂P/∂r`` (form (A)), which leaves the projection's moment out along
      every axis (module docstring);
    * ``Z_q_pair`` and ``Z_q_moment`` -- the same charges in each form, both
      always reported, raw (without the sum-rule shift);
    * ``Z_dq`` -- the induced charges, which depend on every atom through Φ:
      the Berry-phase form at the smallest reciprocal vector per periodic axis
      (Eq. 28), the direct moment along open axes, so the exact
      ``∂(Σ_j Δq_j r_j)/∂r_i`` for a molecule;
    * ``Z_u`` -- ``∂ Σ_j (u_j + Δu_j)_a / ∂ r_{i,b}``, exact under periodic
      boundaries (three backward passes);
    * ``Z`` -- ``Z_q + Z_dq + Z_u``; ``Z_les`` -- LES's own form for comparison
      with the paper: the Berry phase of ``q + Δq`` (mean removed) plus ``Z_u``.

    ``form="moment"`` gives the ``Z_q`` and ``Z`` this function returned
    before 2026-11-24.

    Raw latent quantities (``eps_inf = 1``): physical Born charges are
    ``√ε_e Z`` (:func:`mace_lr.lr.induced.dielectric_scaling`). A slab is
    unwrapped along its normal first, as the slab term unwraps it.
    ``neighbor_list`` says where the graph is built (module docstring); it is
    built once for every part. ``method`` (:data:`BORN_METHODS`) takes the
    charge part from one backward over the edges when the receptive field is
    one ``r_max`` (``"auto"``), else from the per-atom Jacobian.

    ``sum_rule`` (default) imposes the acoustic sum rule on ``Z_q``, ``Z_dq``
    and ``Z_u`` by shifting each one's mean: ``Σ_i Z_q,i = Q I`` with ``Q``
    the total charge, ``Σ_i Z_u,i = 0``, and ``Σ_i Z_dq,i = (Σ_j Δq_j) O``
    with ``O`` the projector on the open directions (the identity for a
    molecule, ``n̂ n̂ᵀ`` for a slab, zero in bulk). An induced charge that is
    constrained to be neutral has ``Σ Δq = 0``; Cheng's unconstrained form
    (``induced_charge.neutral: false``) does not, and along an open direction
    the moment ``Σ Δq_j r_j`` then moves with the atoms. The moment form
    leaves out the projection's moment along every axis, which breaks the
    rule by 0.0007–0.0064 e per atom in bulk water, an amount per atom that
    does not fall with the system's size (module docstring). ``Z_dq`` and
    ``Z_u`` keep their exact non-local derivatives: the atom-wise ``Δq``
    depends on every atom through Φ along every axis, and its ``Z_dq`` grows
    with a slab or cluster as the projection's moment would. The pair form
    obeys the rule exactly as it is, so its shift is round-off; ``Z_les`` is
    left as LES computes it.
    """
    if form not in BORN_FORMS:
        raise ValueError(f"form must be one of {BORN_FORMS}, got {form!r}")
    if getattr(getattr(model, "lr_settings", None), "multipoles", False) is False:
        raise ValueError(
            "born_charges_multipole needs a model with dipoles or induced terms"
        )
    data = _model_data(model, atoms, head, total_charge_key, neighbor_list)
    charge = _charge_born(
        model,
        atoms,
        forms=("moment", "pair"),
        head=head,
        total_charge_key=total_charge_key,
        n_atoms=None,
        rows_per_backward=rows_per_backward,
        data=data,
        method=method,
    )
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    pbc = tuple(bool(p) for p in atoms.pbc)
    positions = data["positions"].detach().clone().requires_grad_(True)
    out = model({**data, "positions": positions}, training=False, compute_force=False)
    cell = (
        torch.as_tensor(np.asarray(atoms.cell.array), dtype=dtype, device=device)
        if any(pbc)
        else torch.eye(3, dtype=dtype, device=device)
    )
    offset = _slab_offset(model, positions, cell, pbc)
    n = positions.shape[0]
    zeros = torch.zeros(n, 3, 3, dtype=dtype, device=device)

    dq = out.get("induced_charges")
    z_dq = zeros
    if dq is not None and dq.requires_grad:
        z_dq = _phase_polarization_jacobian(dq, positions, cell, pbc, offset)

    moment = None
    for key in ("dipoles", "induced_dipoles"):
        if out.get(key) is not None:
            moment = out[key].sum(0) if moment is None else moment + out[key].sum(0)
    z_u = zeros
    if moment is not None and moment.requires_grad:
        rows = [
            torch.autograd.grad(
                moment[a], positions, retain_graph=True, allow_unused=True
            )[0]
            for a in range(3)
        ]
        z_u = torch.stack([zeros[:, 0] if g is None else g for g in rows], dim=1)

    total_q = out["charges"] + (dq if dq is not None else 0.0)
    total_q = total_q - total_q.mean()
    z_les = _phase_polarization_jacobian(total_q, positions, cell, pbc, offset) + z_u
    as_np = lambda t: t.detach().cpu().numpy()  # noqa: E731
    z_q, z_dq, z_u = charge[form], as_np(z_dq), as_np(z_u)
    if sum_rule:
        open_directions = as_np(
            _open_part(torch.eye(3, dtype=dtype, device=device), cell, pbc)
        )
        induced = 0.0 if dq is None else float(dq.detach().sum())
        z_q = _sum_rule(z_q, float(out["charges"].detach().sum()))
        z_dq = _sum_rule(z_dq, induced * open_directions)
        z_u = _sum_rule(z_u)
    return {
        "Z_q": z_q,
        "Z_q_pair": charge["pair"],
        "Z_q_moment": charge["moment"],
        "Z_dq": z_dq,
        "Z_u": z_u,
        "Z": z_q + z_dq + z_u,
        "Z_les": as_np(z_les),
    }
