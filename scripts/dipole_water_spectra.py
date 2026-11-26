#!/usr/bin/env python
"""IR and reduced Raman spectra from ``dipole_water_md.py`` output, as Cheng's notebooks compute them.

::

    python -u scripts/dipole_water_spectra.py md300 --output md300/spectra.npz --plot md300/spectra.png

* **IR** (``water_IR.ipynb``): the power spectrum of the current
  ``J = √ε_e (J_q + dP_u/dt)``, averaged over x, y, z; no quantum correction.
  ``ir`` takes the charge part in the pair form (B), the form simulations use
  (``current_form`` "pair"; the user's choice of 2026-11-26), from the
  recorded ``J_q_pair``. ``ir_moment`` is the spectrum with the ``∂P/∂r``
  (moment) form (A), recorded as ``J_q``, for comparison. Runs made before
  both were recorded hold the pair form in ``J_q``: their spectrum is stored
  as ``ir`` alone. From 2026-11-12 to 2026-11-26 ``ir`` was the moment form
  and ``ir_pair`` the pair form.
  ASE's Nosé-Hoover integrator reports ``v = (r(t+Δt) − r(t−Δt))/(2Δt)``,
  which ``J_q`` and ``J_q_pair`` use, so ``dP_u/dt`` is the same central difference: both
  parts are the current of those velocities, as in Cheng's ``Σ Z*·v``. (On a
  test run it agreed with ``Σ Z_u v`` to 2e-3; a five-point stencil, closer
  to the exact derivative, disagrees by up to 5e-3, the velocities' own
  ``(ωΔt)²/6``.)
* **Raman** (``Raman-sim.ipynb``): from the frame's ``α = ε_e k_e Σ α_i`` (Å³),
  the isotropic spectrum of ``tr α/3`` and the anisotropic one, the sum over
  the nine components of ``β = α − (tr α/3) I``, each times ``ω²``.

Each is Cheng's ``fftcrosscorr`` (half-overlapping windows of ``dlen``
frames, odd), smoothed with his normalised Gaussian kernel (``window``,
``sigma`` in frequency bins) and normalised to unit area over the first
``length`` bins. ``ε_e = ε∞/(1 + χ)`` per frame (``extract.py``). With
``current_check.npz`` present it also reports how the central difference of
``P_u`` and ``J_q + Σ Z_u v`` compare with the exact currents.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import convolve
from scipy.signal.windows import gaussian

KE = 14.399645351950541  # eV Å / e^2
C_CM_PER_S = 2.99792458e10


def load(md: Path) -> dict[str, np.ndarray]:
    chunks = sorted(md.glob("prod_*.npz"))
    if not chunks:
        raise SystemExit(f"no prod_*.npz in {md}")
    data = {}
    for key in np.load(chunks[0]).files:
        data[key] = np.concatenate([np.load(c)[key] for c in chunks])
    frames = data["frame"]
    if not np.array_equal(frames, np.arange(frames[0], frames[0] + len(frames))):
        raise SystemExit("the production frames are not contiguous")
    return data


def power_spectrum(
    signal: np.ndarray, dt: float, dlen: int
) -> tuple[np.ndarray, np.ndarray]:
    """``(ω in cm⁻¹, ⟨|FFT|²⟩ dt/dlen)`` over half-overlapping windows (Cheng's ``fftcrosscorr``)."""
    if dlen % 2 == 0:
        dlen -= 1
    windows = len(signal) // dlen
    if windows < 1:
        raise SystemExit(f"{len(signal)} frames are fewer than one window of {dlen}")
    starts = [i * dlen for i in range(windows)]
    starts += [i * dlen + dlen // 2 for i in range(windows - 1)]
    power = np.zeros(dlen)
    for s in starts:
        a = np.fft.fft(signal[s : s + dlen])
        power += (np.conjugate(a) * a).real / dlen * dt
    power /= len(starts)
    # rad/fs, as in the notebooks: dlen - 1 where the FFT's step has dlen, so
    # every frequency reads 1/dlen too high (0.17 cm^-1 at 3,400 cm^-1)
    omega0 = 2.0 * np.pi / (dlen - 1) / dt
    omega = np.arange(dlen) * omega0
    omega[dlen // 2 + 1 :] = -np.arange(dlen // 2, 0, -1) * omega0
    return omega * 1e15 / C_CM_PER_S / (2.0 * np.pi), power


def smooth(signal: np.ndarray, window: int, sigma: float) -> np.ndarray:
    kernel = gaussian(window, std=sigma)
    return convolve(signal, kernel / kernel.sum(), mode="same")


def normalise(omega: np.ndarray, intensity: np.ndarray) -> np.ndarray:
    return intensity / np.trapezoid(intensity, omega)


def derivative(x: np.ndarray, dt: float) -> np.ndarray:
    """``dx/dt`` at frames 1 .. n-2 by central differences."""
    return (x[2:] - x[:-2]) / (2.0 * dt)


def spectra(data, dt, eps_inf, dlen, window, sigma, ir_length, raman_length) -> dict:
    eps_e = eps_inf / (1.0 + data["chi"])
    j_u = derivative(data["P_u"], dt)
    # past dlen // 2 the FFT bins are negative frequencies
    nyquist = (dlen - 1 if dlen % 2 == 0 else dlen) // 2 + 1
    ir_length, raman_length = min(ir_length, nyquist), min(raman_length, nyquist)

    def ir_of(j_q):
        current = np.sqrt(eps_e[1:-1])[:, None] * (j_q[1:-1] + j_u)
        ir = 0.0
        for a in range(3):
            omega, p = power_spectrum(current[:, a], dt, dlen)
            ir = ir + p / 3.0
        return omega, normalise(
            omega[:ir_length], smooth(ir, window, sigma)[:ir_length]
        )

    both = "J_q_pair" in data  # else J_q holds the pair form (older runs)
    omega_ir, ir = ir_of(data["J_q_pair"] if both else data["J_q"])
    alpha = (eps_e * KE)[:, None] * data["alpha_sum"]  # Å^3, (frames, 9)
    iso = alpha[:, [0, 4, 8]].mean(1)
    beta = alpha.copy()
    beta[:, [0, 4, 8]] -= iso[:, None]
    omega_r, p_iso = power_spectrum(iso - iso.mean(), dt, dlen)
    p_aniso = sum(power_spectrum(b - b.mean(), dt, dlen)[1] for b in beta.T)
    out = {
        "omega_ir": omega_ir[:ir_length],
        "ir": ir,
        "omega_raman": omega_r[:raman_length],
        "current_form": np.array("pair"),
    }
    if both:
        out["ir_moment"] = ir_of(data["J_q"])[1]
    for name, p in (("raman_iso", p_iso), ("raman_aniso", p_aniso)):
        s = smooth(omega_r**2 * p, window, sigma)[:raman_length]
        out[name] = normalise(out["omega_raman"], s)
    out["eps_e_mean"] = np.array(eps_e.mean())
    out["frames"] = np.array(len(data["frame"]))
    return out


def check_currents(md: Path, data, dt) -> None:
    path = md / "current_check.npz"
    if not path.exists():
        return
    check = np.load(path)
    index = {f: k for k, f in enumerate(data["frame"])}
    for k, f in enumerate(check["frame"]):
        exact_total = check["J_exact"][k]
        total = check["J_q"][k] + check["J_u_exact"][k]
        line = (
            f"frame {f}: |J_q + Σ Z_u v - Σ Z v| / |Σ Z v| = "
            f"{np.abs(total - exact_total).max() / np.abs(exact_total).max():.2e}"
        )
        i = index.get(f)
        if i is not None and 0 < i < len(data["frame"]) - 1:
            fd = derivative(data["P_u"][i - 1 : i + 2], dt)[0]
            exact = check["J_u_exact"][k]
            line += (
                f"; central difference of P_u against Σ Z_u v: "
                f"{np.abs(fd - exact).max() / np.abs(exact).max():.2e}"
            )
        print(line)


def plot(result: dict, path: str, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    form = str(result["current_form"])
    axes[0].plot(
        result["omega_ir"], result["ir"], color="#1f77b4", label=f"{form} form"
    )
    if "ir_moment" in result:
        axes[0].plot(
            result["omega_ir"],
            result["ir_moment"],
            color="#999999",
            ls="--",
            label="moment form",
        )
    axes[0].legend(frameon=False)
    axes[0].set(
        xlim=(0, 4500),
        xlabel="ω (cm$^{-1}$)",
        ylabel="IR, unit area",
        title="IR: power spectrum of $\\sqrt{\\varepsilon_e}\\,\\Sigma Z v$",
    )
    for key, label, color in (
        ("raman_iso", "isotropic", "#1f77b4"),
        ("raman_aniso", "anisotropic", "#ff7f0e"),
    ):
        axes[1].plot(result["omega_raman"], result[key], label=label, color=color)
    axes[1].set(
        xlim=(0, 4500),
        xlabel="ω (cm$^{-1}$)",
        ylabel="reduced Raman, unit area",
        title="Raman: $\\omega^2$ times the power of α",
    )
    axes[1].legend(frameon=False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("md", help="dipole_water_md.py output folder")
    parser.add_argument("--output", required=True, help=".npz with the spectra")
    parser.add_argument("--plot")
    parser.add_argument("--eps-inf", type=float, default=1.78)
    parser.add_argument("--dlen", type=int, default=5000)
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--sigma", type=float, default=1.5)
    parser.add_argument("--ir-length", type=int, default=400)
    parser.add_argument("--raman-length", type=int, default=600)
    args = parser.parse_args()
    md = Path(args.md)
    settings = json.loads((md / "settings.json").read_text())
    dt = float(settings["dt"])
    data = load(md)
    check_currents(md, data, dt)
    result = spectra(
        data,
        dt,
        args.eps_inf,
        args.dlen,
        args.window,
        args.sigma,
        args.ir_length,
        args.raman_length,
    )
    np.savez(args.output, **result)
    print(
        f"{int(result['frames'])} frames, mean ε_e {float(result['eps_e_mean']):.4f}; "
        f"wrote {args.output}"
    )
    if args.plot:
        plot(result, args.plot, f"{md.name}: {int(result['frames'])} frames of {dt} fs")
        print(f"wrote {args.plot}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
