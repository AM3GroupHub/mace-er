"""mace-er: long-range electrostatics for MACE via nvalchemiops PME.

A plugin for mace-torch, not a fork: a per-atom latent-charge head on the
MACE backbone plus a reciprocal-space Ewald term (``recip - self - background``,
PME for training, explicit Ewald as the oracle) evaluated by
NVIDIA's ``nvalchemiops``. Conventions follow deepmd-lr; see
docs/conventions.md.

Import order matters: ``import mace`` must be the first statement of this
package. ``mace/__init__.py`` sets ``TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1``,
which e3nn 0.4.4 needs under torch >= 2.6: ``e3nn/o3/_wigner.py`` runs
``torch.load("constants.pt")`` at import without ``weights_only=False``, so
``from e3nn import o3`` (and therefore every MACE module) fails when the
variable is not set first. A bare ``import e3nn`` happens to work; the o3
subpackage is what needs mace to have been imported (verified 2026-09-18).
"""

# isort: off
import mace  # noqa: F401  -- must stay first, see the module docstring

# isort: on
import importlib.metadata as _metadata
import os as _os
import warnings as _warnings

__version__ = "0.0.1"

#: MACE releases whose internals this package was written and tested against.
#: mace_er/register.py patches functions by name and relies on line-verified
#: behaviour (docs/upstream.md), so other releases are refused by default.
SUPPORTED_MACE_VERSIONS = ("0.3.15",)

#: nvalchemi-toolkit-ops releases this package is written against, as
#: pyproject.toml pins them: 0.5 brings the L-BFGS and coupled cell kernels
#: and the row-convention ``stress_to_cell_force`` the engine relies on.
MIN_NVALCHEMIOPS = (0, 5, 0)
#: First release that is no longer accepted (exclusive).
MAX_NVALCHEMIOPS = (0, 6, 0)


def _vtuple(version: str) -> tuple[int, ...]:
    """'0.4.1' -> (0, 4, 1); tolerant of local suffixes such as '+cu130'."""
    core = version.split("+")[0]
    parts = []
    for piece in core.split(".")[:3]:
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def check_environment() -> None:
    """Refuse to import against a MACE or nvalchemiops this package was not written for.

    Set ``MACE_ER_ALLOW_VERSION=1`` to downgrade the error to a warning (for
    experiments against a newer MACE; nothing is guaranteed to work then).
    """
    problems = []
    if mace.__version__ not in SUPPORTED_MACE_VERSIONS:
        problems.append(
            f"mace-torch {mace.__version__} is installed; mace-er supports "
            f"{', '.join(SUPPORTED_MACE_VERSIONS)}"
        )
    try:
        nv_version = _metadata.version("nvalchemi-toolkit-ops")
    except _metadata.PackageNotFoundError:
        problems.append("nvalchemi-toolkit-ops is not installed")
    else:
        if not MIN_NVALCHEMIOPS <= _vtuple(nv_version) < MAX_NVALCHEMIOPS:
            problems.append(
                f"nvalchemi-toolkit-ops {nv_version} is installed; mace-er needs "
                f">= {'.'.join(map(str, MIN_NVALCHEMIOPS))}, "
                f"< {'.'.join(map(str, MAX_NVALCHEMIOPS[:2]))}"
            )
    if not problems:
        return
    message = "mace-er environment check failed:\n  - " + "\n  - ".join(problems)
    if _os.environ.get("MACE_ER_ALLOW_VERSION") == "1":
        _warnings.warn(message, stacklevel=2)
    else:
        raise ImportError(message + "\n(set MACE_ER_ALLOW_VERSION=1 to proceed anyway)")


check_environment()

# Import-time registration: a pickled MACEER .model unpickled inside a bare
# MACECalculator, or rebuilt by extract_model / remove_pt_head, needs the
# patched extract_config_mace_model already in place. MACE_ER_NO_PATCH=1 skips
# it (for inspecting the stock behaviour).
if _os.environ.get("MACE_ER_NO_PATCH") != "1":
    from .register import install_core as _install_core

    _install_core()
