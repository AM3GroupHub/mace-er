r"""Charge, dipole and quadrupole PME with the potential, field and field
gradient at the atoms, in e^2/A.

The mesh pipeline of nvalchemiops 0.5.0's ``multipole_pme_reciprocal_space``
(spread → ``rfftn`` → convolve → ``irfftn`` → spread-transpose gather), with
two changes:

* **Φ and E are returned**, not only the energy. The gather
  ``(g_q, g_d) = Sᵀφ`` is the derivative of ``E = Σ_i (q_i g_q,i + d_i·g_d,i)``
  up to a factor two (``E`` is quadratic and the convolution symmetric), so
  ``Φ_i = 2 g_q,i`` and ``E_i = −2 Mᵀ g_d,i`` with ``d_i = M u_i``,
  ``M = inv(cell)ᵀ``. Every op on that path has a registered first and second
  derivative, so the induced energies ``U(Φ, E)`` get forces from the first
  and the force loss from the second: one order below taking Φ by autograd
  of the PME energy, which would need a third derivative nvalchemiops does
  not have.
* **Our own ``k²``.** The library builds ``k = 2π inv(cell)ᵀ m``, which is
  ``2π inv(cell) m`` only when ``inv(cell)`` is symmetric; triclinic cells
  get a wrong mesh (−6.7e-3 eV in the Appendix A cell). :func:`pme_k_squared`
  is plain torch, differentiable in the cell.

**Quadrupoles** run the same ops at multipole order
l = 2. The spread adds ``½ Q:∇∇B`` per stencil point
(``pme_multipole_kernels.py:4072-4232``), the paper's ``−½ k·Q·k`` in
``S(k)``, so the paper's traceless ``Q`` goes in unchanged (``Q_f = M Q Mᵀ``
in ``fractionalize``). The gather's third array ``g_Q`` (with the spread's
½) gives ``∂E/∂Q = 2 Mᵀ g_Q M`` and the field gradient
``∇E_i = −4 Mᵀ g_Q,i M``. The self term ``(2α⁵/(5√π)) ‖Q‖²`` is subtracted
here; a traceless ``Q`` adds nothing to the background. Without quadrupoles
the calls are exactly the l = 1 ones.

The cell enters through ``multipole_pme_fractionalize`` (fractional positions
and dipoles, identity cell in the spread), the route the library itself takes
for the stress, plus ``k²`` and the volume in the convolution. Whether that
gives a correct stress of the induced energies is what
``scripts/dipole_pme_check.py`` measures.

**Compile time.** nvalchemiops generates one CUDA module per spline order,
multipole order and dtype, with the order³ stencil fully unrolled. Its older
per-order modules switch off Warp's adjoint code generation (their backward
passes are separate analytic kernels; "skipping it cuts ~70% of generated
code"), but the unified ``*_order{p}_l{l}_*`` modules this route launches do
not, although nothing differentiates them with a Warp tape either. On an H200
at order 6, l = 1, float64, NVRTC took 5 min for the forward spread (7.5 MB of
CUDA) and had not finished the backward one (9.3 MB) after 19 min.
:func:`trim_per_order_modules` switches the adjoints off for those modules at
import; the kernels compute the same thing, under a different cache key.

The self and background terms are subtracted here in torch, in the same
closed forms as :mod:`mace_lr.lr.reference.multipole_torch`, so the result is
in e^2/A (k_e = 1) like every other kernel of :mod:`mace_lr.lr.term`. This
module calls ops that are internal to nvalchemiops 0.5.0
(``torch.ops.nvalchemiops.*`` and the moduli helper); mace-lr pins that
release.
"""

from __future__ import annotations

import math

import torch

from mace_lr.lr.reference.multipole_torch import (
    MultipoleTerms,
    quadrupole_self_coefficient,
    traceless,
)
from mace_lr.lr.term import MIN_QUADRUPOLE_SPLINE_ORDER

try:
    from nvalchemiops.torch.interactions.electrostatics.pme_multipole import (
        _compute_bspline_moduli,
        multipole_pme_convolve,
    )

    HAVE_MULTIPOLE_PME = True
except ImportError:  # pragma: no cover - exercised only in a bare environment
    HAVE_MULTIPOLE_PME = False

__all__ = ["multipole_pme", "pme_k_squared", "trim_per_order_modules"]

#: Prefix of nvalchemiops' generated per-order multipole PME modules.
PER_ORDER_PREFIX = "nvalchemiops.interactions.electrostatics.pme_multipole_per_order."


def trim_per_order_modules() -> list[str]:
    """Switch Warp's adjoint code generation off for the per-order multipole
    modules that leave it on (module docstring). Returns their names."""
    if not HAVE_MULTIPOLE_PME:  # pragma: no cover
        return []
    import warp._src.context as warp_context

    trimmed = []
    for name, module in warp_context.user_modules.items():
        if name.startswith(PER_ORDER_PREFIX) and module.options.get(
            "enable_backward", True
        ):
            module.options["enable_backward"] = False
            trimmed.append(name)
    return trimmed


trim_per_order_modules()

_SQRT_PI = math.sqrt(math.pi)


def pme_k_squared(cell: torch.Tensor, mesh: tuple[int, int, int]) -> torch.Tensor:
    """``|k|²`` on the rfft grid, ``(B, nx, ny, nz//2 + 1)``, for cells ``(B, 3, 3)``.

    ``k = Σ_a m_a b_a`` with ``b_a`` the rows of ``2π inv(cell)ᵀ`` (rows of
    ``cell`` are lattice vectors) and ``m`` the FFT Miller indices.
    """
    nx, ny, nz = mesh
    dtype, device = cell.dtype, cell.device
    mx = torch.fft.fftfreq(nx, d=1.0 / nx, dtype=dtype, device=device)
    my = torch.fft.fftfreq(ny, d=1.0 / ny, dtype=dtype, device=device)
    mz = torch.fft.rfftfreq(nz, d=1.0 / nz, dtype=dtype, device=device)
    miller = torch.stack(torch.meshgrid(mx, my, mz, indexing="ij"), dim=-1)
    reciprocal = 2.0 * math.pi * torch.linalg.inv(cell).transpose(-1, -2)  # (B, 3, 3)
    k = torch.einsum("xyza,bac->bxyzc", miller, reciprocal)
    return (k * k).sum(-1).contiguous()


def multipole_pme(
    positions: torch.Tensor,
    charges: torch.Tensor,
    dipoles: torch.Tensor,
    cell: torch.Tensor,
    batch_idx: torch.Tensor,
    alpha: float,
    mesh: tuple[int, int, int],
    spline_order: int,
    num_graphs: int | None = None,
    background: bool = True,
    quadrupoles: torch.Tensor | None = None,
) -> MultipoleTerms:
    r"""``recip - self - background`` of charges, dipoles and quadrupoles by PME,
    with Φ, E and (with quadrupoles) ∇E.

    Parameters
    ----------
    positions, charges, dipoles
        ``(N, 3)`` A, ``(N,)`` e, ``(N, 3)`` e·A (Cartesian).
    quadrupoles
        ``(N, 3, 3)`` e·A², the paper's traceless second moment (projected
        onto its symmetric traceless part here), or None. With None the
        mesh runs at multipole order l = 1 exactly as before quadrupoles
        existed; with a tensor at l = 2, which needs ``spline_order >= 5``.
    cell
        ``(B, 3, 3)``, rows are lattice vectors; one mesh for all graphs.
    batch_idx
        ``(N,)`` int32 graph index, nondecreasing.

    Returns
    -------
    :class:`MultipoleTerms` in e^2/A, e/A, e/A^2 and e/A^3: the same
    quantities as
    :func:`~mace_lr.lr.reference.multipole_torch.multipole_reciprocal`, up to
    the mesh error.
    """
    if not HAVE_MULTIPOLE_PME:  # pragma: no cover
        raise ImportError("multipole PME needs nvalchemi-toolkit-ops >= 0.5.0, < 0.6")
    cell = cell.reshape(-1, 3, 3)
    num_graphs = cell.shape[0] if num_graphs is None else num_graphs
    nx, ny, nz = mesh
    dtype, device = positions.dtype, positions.device
    batch_idx = batch_idx.to(torch.int32).contiguous()
    batch_long = batch_idx.to(torch.long)

    cell_inv_t = torch.linalg.inv(cell).transpose(-1, -2).contiguous()  # M
    if quadrupoles is None:
        lmax = 1
        quad_in = torch.zeros((positions.shape[0], 3, 3), dtype=dtype, device=device)
    else:
        if spline_order < MIN_QUADRUPOLE_SPLINE_ORDER:
            raise ValueError(
                f"quadrupoles need spline_order >= {MIN_QUADRUPOLE_SPLINE_ORDER} "
                f"(their forces use the third B-spline derivative), got {spline_order}"
            )
        lmax = 2
        quadrupoles = traceless(quadrupoles)
        quad_in = quadrupoles.contiguous()
    p_frac, d_frac, q_frac = torch.ops.nvalchemiops.multipole_pme_fractionalize(
        positions.contiguous(),
        cell_inv_t,
        dipoles.contiguous(),
        quad_in,
        batch_idx,
    )
    identity = (
        torch.eye(3, dtype=dtype, device=device)
        .unsqueeze(0)
        .expand(num_graphs, 3, 3)
        .contiguous()
    )
    rho = torch.ops.nvalchemiops.multipole_pme_spread_unified_batch(
        p_frac,
        charges.contiguous(),
        d_frac,
        q_frac,
        batch_idx,
        identity,
        nx,
        ny,
        nz,
        spline_order,
        lmax,
    )
    rho_k = torch.fft.rfftn(rho, dim=(1, 2, 3), norm="backward").contiguous()
    volume = torch.linalg.det(cell).abs()
    moduli = _compute_bspline_moduli(mesh, spline_order, dtype, device)
    convolved = multipole_pme_convolve(
        rho_k,
        pme_k_squared(cell, mesh),
        *moduli,
        torch.full_like(volume, alpha),
        torch.zeros_like(volume),  # sigma = 0: point multipoles
        volume,
    )
    phi_grid = torch.fft.irfftn(
        convolved, s=(nx, ny, nz), dim=(1, 2, 3), norm="forward"
    ).to(dtype)
    g_q, g_d, g_quad = torch.ops.nvalchemiops.multipole_pme_gather_via_spread_t_batch(
        phi_grid, p_frac, batch_idx, identity, nx, ny, nz, spline_order, lmax
    )
    potential = 2.0 * g_q
    field = -2.0 * torch.einsum("nab,na->nb", cell_inv_t[batch_long], g_d)

    potential = potential - (2.0 * alpha / _SQRT_PI) * charges
    field = field + (4.0 * alpha**3 / (3.0 * _SQRT_PI)) * dipoles
    if background:
        total = torch.zeros(num_graphs, dtype=dtype, device=device).index_add(
            0, batch_long, charges
        )
        potential = potential - math.pi * (total / (alpha**2 * volume))[batch_long]
    energy = 0.5 * (charges * potential - (dipoles * field).sum(-1))
    if quadrupoles is None:
        return MultipoleTerms(energy, potential, field)
    # dE/dQ_f = 2 g_Q (g_Q carries the spread's 1/2), Q_f = M Q M^T, and
    # grad E = -2 dE/dQ = -4 M^T g_Q M; then the self term, as in the torch sum
    m_atom = cell_inv_t[batch_long]
    gradient = -4.0 * torch.einsum("nac,nab,nbd->ncd", m_atom, g_quad, m_atom)
    gradient = (
        traceless(gradient) + (4.0 * quadrupole_self_coefficient(alpha)) * quadrupoles
    )
    energy = energy - 0.25 * (quadrupoles * gradient).sum((-1, -2))
    return MultipoleTerms(energy, potential, field, gradient)
