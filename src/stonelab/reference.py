from __future__ import annotations

import numpy as np

from .heat import Boundary, Heat2DConfig, Heat3DConfig


def thermal_wave_penetration_depth(alpha: float, period: float) -> float:
    """Return the penetration depth (skin depth) of a periodic thermal wave.

    delta = sqrt(alpha * period / pi), equivalently sqrt(2*alpha/omega) with
    omega = 2*pi/period.
    """

    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if period <= 0:
        raise ValueError("period must be positive")
    return np.sqrt(alpha * period / np.pi)


def thermal_wave_analytical(
    depth: float | np.ndarray,
    time: float,
    *,
    ambient_temperature: float,
    amplitude: float,
    alpha: float,
    period: float,
) -> float | np.ndarray:
    """Exact solution for a periodic surface temperature into a semi-infinite solid.

    This is a genuine independent reference (a closed-form solution to the
    heat equation), not another run of this codebase's own numerical
    scheme -- unlike every other "reference" field elsewhere in this
    project, which only compares two implementations of the same
    discretization against each other.

    Boundary condition: T(0, t) = ambient + amplitude * cos(omega * t).
    Solution: T(x, t) = ambient + amplitude * exp(-x/delta) * cos(omega*t - x/delta),
    where delta is the penetration depth and omega = 2*pi/period.

    Exact only for a true semi-infinite solid with a temperature (not flux)
    boundary condition imposed at a mathematical point. A finite-difference
    simulation on a real grid -- a finite rod, a boundary condition pinned
    to a whole cell rather than an idealized point -- will match this in
    form (period, phase lag, decay envelope) with a small, bounded
    discretization offset, not to machine precision.
    """

    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if period <= 0:
        raise ValueError("period must be positive")

    delta = thermal_wave_penetration_depth(alpha, period)
    omega = 2 * np.pi / period
    depth_arr = np.asarray(depth, dtype=np.float64)
    return ambient_temperature + amplitude * np.exp(-depth_arr / delta) * np.cos(
        omega * time - depth_arr / delta
    )


def taylor_green_vortex(
    x: np.ndarray,
    y: np.ndarray,
    time: float,
    *,
    viscosity: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact decaying-vortex solution to the full (nonlinear) 2D incompressible
    Navier-Stokes equations, on the periodic domain [0, 2*pi) x [0, 2*pi).

    Like `thermal_wave_analytical`, this is a genuine independent reference,
    not another run of this codebase's own scheme -- it is a standard
    textbook benchmark (see e.g. any incompressible-CFD text's chapter on
    verification) precisely because it is one of the few flows for which
    the nonlinear advection term is known in closed form: it exactly
    balances the pressure gradient at every instant, so the vortex's shape
    never changes -- only its amplitude decays, purely from viscous
    diffusion, at rate exp(-2*viscosity*time). Any numerical solver that
    gets the advection term, the pressure projection, *and* the viscous
    term all correct should reproduce this decay to within its
    discretization error; getting any one of the three wrong breaks it.

        u(x, y, t) = -cos(x) * sin(y) * exp(-2*viscosity*t)
        v(x, y, t) =  sin(x) * cos(y) * exp(-2*viscosity*t)
        p(x, y, t) = -(1/4) * (cos(2x) + cos(2y)) * exp(-4*viscosity*t)

    Returns `(u, v, p)` -- velocity components along x and y, and pressure
    (density = 1) -- broadcast to the shape of `x`/`y`.
    """

    if viscosity < 0:
        raise ValueError("viscosity must be non-negative")

    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    decay = np.exp(-2 * viscosity * time)
    u = -np.cos(x_arr) * np.sin(y_arr) * decay
    v = np.sin(x_arr) * np.cos(y_arr) * decay
    pressure = -0.25 * (np.cos(2 * x_arr) + np.cos(2 * y_arr)) * decay**2
    return u, v, pressure


def fully_constrained_thermal_stress(
    *,
    young_modulus: float,
    poisson_ratio: float,
    thermal_expansion: float,
    delta_temperature: float,
) -> float:
    """Exact normal stress in an isotropic solid heated by `delta_temperature`
    with every point on its boundary held at zero displacement.

    A textbook thermoelasticity result, not a rerun of this codebase's own
    scheme: with the whole boundary clamped and a spatially *uniform*
    temperature change, the trivial field u=0 exactly satisfies both the
    boundary condition and the equilibrium equation (a uniform
    delta_temperature has zero gradient, so the thermal body-force term
    driving the Navier-Cauchy equation vanishes identically -- there is no
    force left to move the material). The stress is then whatever the
    thermal strain alone produces against zero elastic strain:

        sigma = -E * alpha * delta_T / (1 - 2*nu)

    equal (by symmetry) on all three normal components, with zero shear --
    the classic "fully constrained thermal stress" formula. See e.g. Boley
    & Weiner, *Theory of Thermal Stresses* (1960), or any thermoelasticity
    text's chapter on uniform temperature fields.
    """

    if young_modulus <= 0:
        raise ValueError("young_modulus must be positive")
    if not -1.0 < poisson_ratio < 0.5:
        raise ValueError("poisson_ratio must be in (-1, 0.5)")

    return -young_modulus * thermal_expansion * delta_temperature / (1 - 2 * poisson_ratio)


def heat2d_reference_step(temperature: np.ndarray, config: Heat2DConfig) -> np.ndarray:
    """Independent scalar-loop reference for validating optimized heat kernels."""

    u = np.asarray(temperature)
    if u.ndim != 2:
        raise ValueError("temperature must be a 2D array")
    if u.shape[0] < 3 or u.shape[1] < 3:
        raise ValueError("temperature must be at least 3x3")
    if not np.issubdtype(u.dtype, np.floating):
        raise TypeError("temperature must use a floating dtype")

    out = u.copy()
    rows, cols = u.shape
    for y in range(rows):
        for x in range(cols):
            if config.boundary == Boundary.FIXED and _is_edge(y, x, rows, cols):
                continue

            up = _sample(u, y - 1, x, config.boundary)
            down = _sample(u, y + 1, x, config.boundary)
            left = _sample(u, y, x - 1, config.boundary)
            right = _sample(u, y, x + 1, config.boundary)
            center = u[y, x]

            laplacian = (
                (down - 2 * center + up) / config.dy**2
                + (right - 2 * center + left) / config.dx**2
            )
            out[y, x] = center + config.alpha * config.dt * laplacian

    return out


def _sample(u: np.ndarray, y: int, x: int, boundary: Boundary) -> float:
    rows, cols = u.shape
    if boundary == Boundary.INSULATED:
        return float(u[min(max(y, 0), rows - 1), min(max(x, 0), cols - 1)])
    if boundary == Boundary.FIXED:
        if y < 0 or y >= rows or x < 0 or x >= cols:
            return 0.0
        return float(u[y, x])
    raise ValueError(f"unsupported boundary: {boundary}")


def _is_edge(y: int, x: int, rows: int, cols: int) -> bool:
    return y == 0 or x == 0 or y == rows - 1 or x == cols - 1


def heat3d_reference_step(
    temperature: np.ndarray,
    config: Heat3DConfig,
    *,
    alpha: np.ndarray | None = None,
    source: np.ndarray | None = None,
    fixed_mask: np.ndarray | None = None,
    fixed_temperature: np.ndarray | None = None,
) -> np.ndarray:
    """Independent scalar-loop reference for validating optimized 3D heat kernels."""

    u = np.asarray(temperature)
    if u.ndim != 3:
        raise ValueError("temperature must be a 3D array")
    if any(size < 3 for size in u.shape):
        raise ValueError("temperature dimensions must be at least 3 cells")
    if not np.issubdtype(u.dtype, np.floating):
        raise TypeError("temperature must use a floating dtype")

    alpha_field = _optional_field(alpha, u, "alpha")
    source_field = _optional_field(source, u, "source")
    mask = None if fixed_mask is None else np.asarray(fixed_mask, dtype=bool)
    pin_values = _optional_field(fixed_temperature, u, "fixed_temperature")
    if mask is not None and mask.shape != u.shape:
        raise ValueError("fixed_mask must match temperature shape")

    out = u.copy()
    depth, rows, cols = u.shape
    for z in range(depth):
        for y in range(rows):
            for x in range(cols):
                if config.boundary == Boundary.FIXED and _is_edge_3d(z, y, x, depth, rows, cols):
                    continue

                center = float(u[z, y, x])
                left = _sample_3d(u, z, y, x - 1, config.boundary)
                right = _sample_3d(u, z, y, x + 1, config.boundary)
                up = _sample_3d(u, z, y - 1, x, config.boundary)
                down = _sample_3d(u, z, y + 1, x, config.boundary)
                back = _sample_3d(u, z - 1, y, x, config.boundary)
                front = _sample_3d(u, z + 1, y, x, config.boundary)
                local_alpha = float(alpha_field[z, y, x]) if alpha_field is not None else config.alpha

                laplacian = (
                    (right - 2 * center + left) / config.dx**2
                    + (down - 2 * center + up) / config.dy**2
                    + (front - 2 * center + back) / config.dz**2
                )
                value = center + config.dt * local_alpha * laplacian
                if source_field is not None:
                    value += config.dt * float(source_field[z, y, x])
                out[z, y, x] = value

    if mask is not None:
        out[mask] = pin_values[mask] if pin_values is not None else u[mask]

    return out


def _sample_3d(u: np.ndarray, z: int, y: int, x: int, boundary: Boundary) -> float:
    depth, rows, cols = u.shape
    if boundary == Boundary.INSULATED:
        return float(
            u[
                min(max(z, 0), depth - 1),
                min(max(y, 0), rows - 1),
                min(max(x, 0), cols - 1),
            ]
        )
    if boundary == Boundary.FIXED:
        if z < 0 or z >= depth or y < 0 or y >= rows or x < 0 or x >= cols:
            return 0.0
        return float(u[z, y, x])
    raise ValueError(f"unsupported boundary: {boundary}")


def _is_edge_3d(z: int, y: int, x: int, depth: int, rows: int, cols: int) -> bool:
    return z == 0 or y == 0 or x == 0 or z == depth - 1 or y == rows - 1 or x == cols - 1


def _optional_field(field: np.ndarray | None, temperature: np.ndarray, name: str) -> np.ndarray | None:
    if field is None:
        return None
    out = np.asarray(field, dtype=temperature.dtype)
    if out.shape != temperature.shape:
        raise ValueError(f"{name} must match temperature shape")
    return out
