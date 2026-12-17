"""Closed-form electromagnetics: the ground truth StoneLab's EM backends are validated against.

Same standard as `stonelab.reference`: these are exact solutions of Maxwell's equations, not
another run of a discretization.

- Rectangular cavity (PEC walls, homogeneous fill): every TE_mnp / TM_mnp mode's frequency,
  Q and field (Pozar, *Microwave Engineering*, 4th ed., Sec. 6.3).
- Cylindrical cavity (PEC, homogeneous fill): TE_nmp / TM_nmp frequencies (Pozar Sec. 6.4);
  Bessel zeros come from scipy.

Loss: a frequency-independent loss tangent turns each lossless mode omega_0 into the exact
complex omega = omega_0 / sqrt(1 - j tan(delta)) (k^2 = omega^2 mu eps' (1 - j tan(delta))),
Q = Re(omega) / (2 Im(omega)) -- ~1/tan(delta) for small loss. What Palace's LossTan models.
A conductivity sigma gives eps'' = sigma / omega, which makes the dispersion relation
quadratic in omega; `cavity_q` solves it exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .problem import C0, Material, SampleGrid

Family = Literal["TE", "TM"]


@dataclass(frozen=True)
class CavityMode:
    family: Family
    indices: tuple[int, int, int]
    frequency: float  # Hz, real part (lossless frequency when q is inf)
    q: float


def complex_frequency(f0: float, material: Material) -> complex:
    """The exact complex frequency (Hz, e^{j omega t} convention: Im > 0 decays) of a mode whose
    lossless frequency is `f0`, in a cavity filled with `material`."""
    w0 = 2 * math.pi * f0
    if material.loss_tangent and material.conductivity:
        raise ValueError("closed form covers a loss tangent or a conductivity, not both")
    if material.loss_tangent:
        w = w0 / np.sqrt(1 - 1j * material.loss_tangent)
    elif material.conductivity:
        # omega^2 - j omega (sigma/eps) - omega_0^2 = 0, eps = eps0 eps_r: the decaying root
        g = material.conductivity / (8.8541878188e-12 * material.permittivity)
        w = (1j * g + np.sqrt(4 * w0**2 - g**2 + 0j)) / 2
    else:
        w = complex(w0)
    return complex(w) / (2 * math.pi)


def cavity_q(f0: float, material: Material) -> float:
    f = complex_frequency(f0, material)
    return math.inf if f.imag == 0 else f.real / (2 * abs(f.imag))


def _speed(material: Material) -> float:
    return C0 / math.sqrt(material.permittivity * material.permeability)


def rectangular_cavity_modes(size: tuple[float, float, float], material: Material, f_max: float) -> list[CavityMode]:
    """Every mode of a PEC box `size` = (a, b, d) along (x, y, z) below `f_max` (Hz), sorted.

    TE_mnp: m, n >= 0 not both 0, p >= 1. TM_mnp: m, n >= 1, p >= 0. TE and TM with the same
    indices (all >= 1) are degenerate; both are listed."""
    a, b, d = size
    v = _speed(material)
    limit = 2 * f_max / v
    modes: list[CavityMode] = []
    for m in range(int(limit * a) + 1):
        for n in range(int(limit * b) + 1):
            for p in range(int(limit * d) + 1):
                f0 = 0.5 * v * math.sqrt((m / a) ** 2 + (n / b) ** 2 + (p / d) ** 2)
                if f0 == 0 or f0 > f_max:
                    continue
                for family in ("TE", "TM"):
                    if family == "TE" and not ((m or n) and p >= 1):
                        continue
                    if family == "TM" and not (m >= 1 and n >= 1):
                        continue
                    f = complex_frequency(f0, material)
                    modes.append(CavityMode(family, (m, n, p), f.real, cavity_q(f0, material)))  # type: ignore[arg-type]
    return sorted(modes, key=lambda mode: (mode.frequency, mode.family, mode.indices))


def rectangular_cavity_field(
    mode: CavityMode,
    lo: tuple[float, float, float],
    size: tuple[float, float, float],
    grid: SampleGrid,
) -> np.ndarray:
    """The mode's E field (peak phasor, arbitrary scale: max |E| ~ 1) on `grid`, `(3, nz, ny, nx)`
    in `(z, y, x)` component order. The box spans `lo` .. `lo + size`."""
    (a, b, d), (m, n, p) = size, mode.indices
    X, Y, Z = grid.mesh()
    kx, ky, kz = m * math.pi / a, n * math.pi / b, p * math.pi / d
    x, y, z = X - lo[0], Y - lo[1], Z - lo[2]
    cx, sx = np.cos(kx * x), np.sin(kx * x)
    cy, sy = np.cos(ky * y), np.sin(ky * y)
    cz, sz = np.cos(kz * z), np.sin(kz * z)
    kc2 = kx**2 + ky**2
    if mode.family == "TE":
        ex = (ky / math.sqrt(kc2)) * cx * sy * sz
        ey = -(kx / math.sqrt(kc2)) * sx * cy * sz
        ez = np.zeros_like(X)
    else:
        ex = -(kz * kx / kc2) * cx * sy * sz
        ey = -(kz * ky / kc2) * sx * cy * sz
        ez = sx * sy * cz
    return np.stack([ez, ey, ex]).astype(np.complex128)


def rectangular_mode_energy_integral(mode: CavityMode, size: tuple[float, float, float]) -> float:
    """Exact integral of |E|^2 over the box for `rectangular_cavity_field`'s scaling (m^3 (V/m)^2):
    what a sampled field's quadrature should converge to."""
    (a, b, d), (m, n, p) = size, mode.indices
    V = a * b * d
    kx, ky, kz = m * math.pi / a, n * math.pi / b, p * math.pi / d
    kc2 = kx**2 + ky**2

    def avg(k: int, trig: str) -> float:
        # mean of sin^2 or cos^2 over a whole number of half periods
        if k == 0:
            return 0.0 if trig == "sin" else 1.0
        return 0.5

    if mode.family == "TE":
        return V * ((ky**2 / kc2) * avg(m, "cos") * avg(n, "sin") * avg(p, "sin")
                    + (kx**2 / kc2) * avg(m, "sin") * avg(n, "cos") * avg(p, "sin"))
    return V * ((kz * kx / kc2) ** 2 * avg(m, "cos") * avg(n, "sin") * avg(p, "sin")
                + (kz * ky / kc2) ** 2 * avg(m, "sin") * avg(n, "cos") * avg(p, "sin")
                + avg(m, "sin") * avg(n, "sin") * avg(p, "cos"))


def cylindrical_cavity_modes(radius: float, length: float, material: Material, f_max: float, max_order: int = 8) -> list[CavityMode]:
    """Modes of a PEC cylinder (radius, length along its axis) below `f_max`. `indices` are
    (n, m, p): azimuthal order n, radial root m, axial p. Requires scipy."""
    from scipy.special import jn_zeros, jnp_zeros

    v = _speed(material)
    modes: list[CavityMode] = []
    for n in range(max_order + 1):
        for family, zeros in (("TM", jn_zeros(n, max_order)), ("TE", jnp_zeros(n, max_order))):
            for m, x in enumerate(zeros, start=1):
                for p in range(0 if family == "TM" else 1, max_order + 1):
                    f0 = v / (2 * math.pi) * math.sqrt((x / radius) ** 2 + (p * math.pi / length) ** 2)
                    if f0 > f_max:
                        break
                    f = complex_frequency(f0, material)
                    modes.append(CavityMode(family, (n, m, p), f.real, cavity_q(f0, material)))  # type: ignore[arg-type]
    return sorted(modes, key=lambda mode: (mode.frequency, mode.family, mode.indices))
