from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


STEFAN_BOLTZMANN = 5.670374419e-8


class Boundary(str, Enum):
    """Boundary behavior for the edge cells of a regular grid."""

    FIXED = "fixed"
    INSULATED = "insulated"


@dataclass(frozen=True)
class Heat3DBoundary:
    """Independent boundary modes for the six faces of a 3D domain."""

    x_min: Boundary = Boundary.INSULATED
    x_max: Boundary = Boundary.INSULATED
    y_min: Boundary = Boundary.INSULATED
    y_max: Boundary = Boundary.INSULATED
    z_min: Boundary = Boundary.INSULATED
    z_max: Boundary = Boundary.INSULATED
    fixed_temperature: float = 20.0


@dataclass(frozen=True)
class Heat2DConfig:
    """Configuration for explicit 2D heat diffusion.

    The solver advances:

        du/dt = alpha * (d2u/dx2 + d2u/dy2)

    using a forward Euler finite-difference stencil. For stability, choose
    dt <= 1 / (2 * alpha * (1 / dx**2 + 1 / dy**2)).
    """

    alpha: float
    dx: float
    dy: float
    dt: float
    boundary: Boundary = Boundary.INSULATED

    def __post_init__(self) -> None:
        if self.alpha <= 0:
            raise ValueError("alpha must be positive")
        if self.dx <= 0:
            raise ValueError("dx must be positive")
        if self.dy <= 0:
            raise ValueError("dy must be positive")
        if self.dt <= 0:
            raise ValueError("dt must be positive")

        limit = stable_dt(self.alpha, self.dx, self.dy)
        if self.dt > limit:
            raise ValueError(f"dt={self.dt} is unstable; use dt <= {limit}")


@dataclass(frozen=True)
class Heat3DConfig:
    """Configuration for explicit 3D heat diffusion.

    The solver advances a structured-grid volume with optional volumetric heat
    source terms and fixed-temperature cells:

        du/dt = alpha * (d2u/dx2 + d2u/dy2 + d2u/dz2) + source
    """

    alpha: float
    dx: float
    dy: float
    dz: float
    dt: float
    boundary: Boundary | Heat3DBoundary = Boundary.INSULATED

    def __post_init__(self) -> None:
        if self.alpha <= 0:
            raise ValueError("alpha must be positive")
        if self.dx <= 0:
            raise ValueError("dx must be positive")
        if self.dy <= 0:
            raise ValueError("dy must be positive")
        if self.dz <= 0:
            raise ValueError("dz must be positive")
        if self.dt <= 0:
            raise ValueError("dt must be positive")

        limit = stable_dt_3d(self.alpha, self.dx, self.dy, self.dz)
        if self.dt > limit:
            raise ValueError(f"dt={self.dt} is unstable; use dt <= {limit}")


def stable_dt(alpha: float, dx: float, dy: float, safety: float = 1.0) -> float:
    """Return the explicit Euler stability limit for 2D heat diffusion."""

    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if dx <= 0:
        raise ValueError("dx must be positive")
    if dy <= 0:
        raise ValueError("dy must be positive")
    if not 0 < safety <= 1:
        raise ValueError("safety must be in the range (0, 1]")

    return safety / (2 * alpha * (1 / dx**2 + 1 / dy**2))


def stable_dt_3d(
    alpha: float,
    dx: float,
    dy: float,
    dz: float,
    safety: float = 1.0,
) -> float:
    """Return the explicit Euler stability limit for 3D heat diffusion."""

    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if dx <= 0:
        raise ValueError("dx must be positive")
    if dy <= 0:
        raise ValueError("dy must be positive")
    if dz <= 0:
        raise ValueError("dz must be positive")
    if not 0 < safety <= 1:
        raise ValueError("safety must be in the range (0, 1]")

    return safety / (2 * alpha * (1 / dx**2 + 1 / dy**2 + 1 / dz**2))


def stable_dt_3d_field(
    dx: float,
    dy: float,
    dz: float,
    *,
    alpha: np.ndarray | float | None = None,
    conductivity: np.ndarray | None = None,
    volumetric_heat_capacity: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    safety: float = 1.0,
) -> float:
    """Return the explicit Euler stability limit for spatially varying diffusivity.

    A uniform ``alpha`` only bounds the timestep correctly when every cell
    diffuses at the same rate. Structured-grid scenarios built from several
    materials (for example a rotor hub, blades, and housing with different
    conductivity and heat capacity) can have a locally much faster effective
    diffusivity ``k / c`` than the domain-average value, which silently
    violates the explicit stability bound even though a uniform-alpha check
    would pass. This computes the bound from the worst-case cell instead.

    Provide either ``alpha`` (a scalar or a per-cell diffusivity field) or the
    ``conductivity`` / ``volumetric_heat_capacity`` pair used by the
    conservative transport path; the two are mutually exclusive. ``mask``
    restricts the maximum to a subset of cells (for example only the active
    voxels of a voxelized assembly), which avoids being limited by inert
    background cells that never actually participate in the solve.
    """

    if (conductivity is None) != (volumetric_heat_capacity is None):
        raise ValueError("conductivity and volumetric_heat_capacity must be provided together")
    if conductivity is not None:
        if alpha is not None:
            raise ValueError("provide either alpha or conductivity/volumetric_heat_capacity, not both")
        diffusivity = np.asarray(conductivity, dtype=np.float64) / np.asarray(
            volumetric_heat_capacity, dtype=np.float64
        )
    elif alpha is not None:
        diffusivity = np.asarray(alpha, dtype=np.float64)
    else:
        raise ValueError("either alpha or conductivity/volumetric_heat_capacity must be provided")

    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != diffusivity.shape:
            raise ValueError("mask must match the diffusivity field shape")
        if not np.any(mask):
            raise ValueError("mask selects no cells")
        diffusivity = diffusivity[mask]

    max_diffusivity = float(np.max(diffusivity))
    return stable_dt_3d(max_diffusivity, dx, dy, dz, safety=safety)


def stable_dt_3d_transport(
    alpha: float,
    dx: float,
    dy: float,
    dz: float,
    *,
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0),
    safety: float = 1.0,
) -> float:
    """Return an explicit diffusion plus upwind-advection timestep limit."""

    if len(velocity) != 3:
        raise ValueError("velocity must be (vz, vy, vx)")
    if not 0 < safety <= 1:
        raise ValueError("safety must be in the range (0, 1]")
    diffusion_rate = 2 * alpha * (1 / dx**2 + 1 / dy**2 + 1 / dz**2)
    advection_rate = abs(velocity[0]) / dz + abs(velocity[1]) / dy + abs(velocity[2]) / dx
    rate = diffusion_rate + advection_rate
    return safety / rate


class Heat2D:
    """Explicit finite-difference heat solver with a NumPy reference backend."""

    def __init__(self, config: Heat2DConfig):
        self.config = config

    def step(self, temperature: np.ndarray) -> np.ndarray:
        """Advance one time step and return a new temperature array."""

        u = np.asarray(temperature)
        if u.ndim != 2:
            raise ValueError("temperature must be a 2D array")
        if u.shape[0] < 3 or u.shape[1] < 3:
            raise ValueError("temperature must be at least 3x3")
        if not np.issubdtype(u.dtype, np.floating):
            raise TypeError("temperature must use a floating dtype")

        c = self.config
        padded = _pad_boundary(u, c.boundary)

        center = padded[1:-1, 1:-1]
        laplacian = (
            (padded[2:, 1:-1] - 2 * center + padded[:-2, 1:-1]) / c.dy**2
            + (padded[1:-1, 2:] - 2 * center + padded[1:-1, :-2]) / c.dx**2
        )

        out = center + c.alpha * c.dt * laplacian
        if c.boundary == Boundary.FIXED:
            out = out.copy()
            out[0, :] = u[0, :]
            out[-1, :] = u[-1, :]
            out[:, 0] = u[:, 0]
            out[:, -1] = u[:, -1]

        return out.astype(u.dtype, copy=False)

    def run(self, temperature: np.ndarray, steps: int) -> np.ndarray:
        """Advance several time steps."""

        if steps < 0:
            raise ValueError("steps must be non-negative")

        u = np.asarray(temperature)
        for _ in range(steps):
            u = self.step(u)
        return u


class Heat3D:
    """Explicit finite-difference heat solver for structured 3D volumes."""

    def __init__(self, config: Heat3DConfig):
        self.config = config

    def step(
        self,
        temperature: np.ndarray,
        *,
        alpha: np.ndarray | None = None,
        conductivity: np.ndarray | None = None,
        volumetric_heat_capacity: np.ndarray | None = None,
        source: np.ndarray | None = None,
        advection_velocity: tuple[float | np.ndarray, float | np.ndarray, float | np.ndarray] | None = None,
        fluid_mask: np.ndarray | None = None,
        inlet_temperature: float | None = None,
        interface_heat_transfer: float = 0.0,
        convection_coefficient: float = 0.0,
        ambient_temperature: float = 20.0,
        emissivity: float = 0.0,
        fixed_mask: np.ndarray | None = None,
        fixed_temperature: np.ndarray | None = None,
    ) -> np.ndarray:
        """Advance one time step and return a new temperature volume.

        Args:
            temperature: 3D temperature field arranged as ``(z, y, x)``.
            alpha: Optional per-cell diffusivity field matching ``temperature``.
            conductivity: Optional thermal conductivity field. When provided,
                transport uses conservative face fluxes.
            volumetric_heat_capacity: Optional volumetric heat capacity field
                matching ``temperature``. Required with ``conductivity``.
            source: Optional source term in temperature-units per second.
            convection_coefficient: Surface convection coefficient in W/m2/K.
            ambient_temperature: Ambient temperature in Celsius for surface loss.
            emissivity: Surface emissivity in the range [0, 1]. Radiation uses
                the Stefan-Boltzmann law and Celsius input is converted to Kelvin.
            fixed_mask: Optional boolean mask where temperatures are pinned.
            fixed_temperature: Optional values used where ``fixed_mask`` is true.
        """

        u = _validate_temperature(temperature, ndim=3)
        c = self.config
        effective_alpha = _coerce_optional_field(alpha, u, "alpha", positive=True)
        thermal_conductivity = _coerce_optional_field(
            conductivity, u, "conductivity", positive=True
        )
        heat_capacity = _coerce_optional_field(
            volumetric_heat_capacity, u, "volumetric_heat_capacity", positive=True
        )
        if (thermal_conductivity is None) != (heat_capacity is None):
            raise ValueError("conductivity and volumetric_heat_capacity must be provided together")
        _validate_surface_terms(convection_coefficient, emissivity)
        if interface_heat_transfer < 0:
            raise ValueError("interface_heat_transfer must be non-negative")
        heat_source = _coerce_optional_field(source, u, "source")
        pins = _coerce_optional_mask(fixed_mask, u)
        pin_values = _coerce_optional_field(fixed_temperature, u, "fixed_temperature")

        padded = _pad_boundary(u, c.boundary)
        center = padded[1:-1, 1:-1, 1:-1]
        if thermal_conductivity is None:
            laplacian = (
                (padded[1:-1, 1:-1, 2:] - 2 * center + padded[1:-1, 1:-1, :-2]) / c.dx**2
                + (padded[1:-1, 2:, 1:-1] - 2 * center + padded[1:-1, :-2, 1:-1]) / c.dy**2
                + (padded[2:, 1:-1, 1:-1] - 2 * center + padded[:-2, 1:-1, 1:-1]) / c.dz**2
            )
            alpha_field = effective_alpha if effective_alpha is not None else c.alpha
            out = center + c.dt * alpha_field * laplacian
        else:
            k = _pad_boundary(thermal_conductivity, c.boundary)
            capacity = heat_capacity
            k_center = k[1:-1, 1:-1, 1:-1]
            k_x_plus = _harmonic_mean(k_center, k[1:-1, 1:-1, 2:])
            k_x_minus = _harmonic_mean(k_center, k[1:-1, 1:-1, :-2])
            k_y_plus = _harmonic_mean(k_center, k[1:-1, 2:, 1:-1])
            k_y_minus = _harmonic_mean(k_center, k[1:-1, :-2, 1:-1])
            k_z_plus = _harmonic_mean(k_center, k[2:, 1:-1, 1:-1])
            k_z_minus = _harmonic_mean(k_center, k[:-2, 1:-1, 1:-1])
            divergence = (
                (k_x_plus * (padded[1:-1, 1:-1, 2:] - center)
                 - k_x_minus * (center - padded[1:-1, 1:-1, :-2])) / c.dx**2
                + (k_y_plus * (padded[1:-1, 2:, 1:-1] - center)
                   - k_y_minus * (center - padded[1:-1, :-2, 1:-1])) / c.dy**2
                + (k_z_plus * (padded[2:, 1:-1, 1:-1] - center)
                   - k_z_minus * (center - padded[:-2, 1:-1, 1:-1])) / c.dz**2
            )
            out = center + c.dt * divergence / capacity
        if heat_source is not None:
            out = out + c.dt * heat_source
        if advection_velocity is not None:
            if fluid_mask is None:
                raise ValueError("fluid_mask is required with advection_velocity")
            if len(advection_velocity) != 3:
                raise ValueError("advection_velocity must be (vz, vy, vx)")
            fluid = _coerce_optional_mask(fluid_mask, u)
            padded_fluid = _pad_boundary(fluid, c.boundary)
            vz, vy, vx = advection_velocity
            advection = np.zeros_like(u)

            def velocity_term(
                velocity: float | np.ndarray,
                positive_upstream: np.ndarray,
                negative_upstream: np.ndarray,
                positive_fluid: np.ndarray,
                negative_fluid: np.ndarray,
                spacing: float,
                inlet_slice: tuple[object, ...],
            ) -> np.ndarray:
                field = np.asarray(velocity) if np.ndim(velocity) else velocity
                if isinstance(field, np.ndarray):
                    if field.shape != u.shape:
                        raise ValueError("velocity fields must match temperature shape")
                    positive = field >= 0
                    upstream = np.where(positive, positive_upstream, negative_upstream)
                    upstream_fluid = np.where(positive, positive_fluid, negative_fluid)
                    upstream = np.where(upstream_fluid, upstream, center)
                    if inlet_temperature is not None:
                        inlet = np.zeros_like(positive)
                        inlet[inlet_slice] = positive[inlet_slice]
                        upstream = np.where(inlet, inlet_temperature, upstream)
                    # Scale by |v|, not the signed velocity. `upstream` already
                    # picks the correct neighbor for the flow direction (the
                    # backward difference (center - upstream) for v>0, the
                    # forward one for v<0), so the sign of the flux is fully
                    # determined by that choice. Multiplying by the signed
                    # `field` instead double-applies the direction: for v<0
                    # it silently turns the scheme into downwind
                    # differencing, which is unconditionally unstable rather
                    # than merely CFL-limited -- it doesn't blow up on step
                    # one, but it never converges either, however small dt
                    # gets, which is exactly the failure mode that surfaced
                    # once a genuinely bidirectional (circulating) velocity
                    # field was first exercised here.
                    return -np.abs(field) * (center - upstream) / spacing
                if field == 0:
                    return np.zeros_like(u)
                upstream = positive_upstream if field > 0 else negative_upstream
                upstream_fluid = positive_fluid if field > 0 else negative_fluid
                upstream = np.where(upstream_fluid, upstream, center)
                if field > 0 and inlet_temperature is not None:
                    upstream = upstream.copy()
                    upstream[inlet_slice] = inlet_temperature
                return -abs(field) * (center - upstream) / spacing

            advection += velocity_term(
                vz,
                padded[:-2, 1:-1, 1:-1], padded[2:, 1:-1, 1:-1],
                padded_fluid[:-2, 1:-1, 1:-1], padded_fluid[2:, 1:-1, 1:-1],
                c.dz, (0, slice(None), slice(None)),
            )
            advection += velocity_term(
                vy,
                padded[1:-1, :-2, 1:-1], padded[1:-1, 2:, 1:-1],
                padded_fluid[1:-1, :-2, 1:-1], padded_fluid[1:-1, 2:, 1:-1],
                c.dy, (slice(None), 0, slice(None)),
            )
            advection += velocity_term(
                vx,
                padded[1:-1, 1:-1, :-2], padded[1:-1, 1:-1, 2:],
                padded_fluid[1:-1, 1:-1, :-2], padded_fluid[1:-1, 1:-1, 2:],
                c.dx, (slice(None), slice(None), 0),
            )
            out = np.where(fluid, out + c.dt * advection, out)
        if interface_heat_transfer:
            if fluid_mask is None:
                raise ValueError("fluid_mask is required with interface_heat_transfer")
            fluid = _coerce_optional_mask(fluid_mask, u)
            solid = (~fluid) & (~pins if pins is not None else np.ones_like(fluid))
            capacity_field = heat_capacity if heat_capacity is not None else 1.0
            pairs = (
                ((slice(None, -1), slice(None), slice(None)), (slice(1, None), slice(None), slice(None))),
                ((slice(None), slice(None, -1), slice(None)), (slice(None), slice(1, None), slice(None))),
                ((slice(None), slice(None), slice(None, -1)), (slice(None), slice(None), slice(1, None))),
            )
            for left, right in pairs:
                interface = (fluid[left] & solid[right]) | (solid[left] & fluid[right])
                delta = np.where(interface, interface_heat_transfer * (u[right] - u[left]), 0.0)
                out[left] += c.dt * delta / capacity_field[left]
                out[right] -= c.dt * delta / capacity_field[right]
        if convection_coefficient or emissivity:
            out = out - c.dt * _surface_loss(
                u,
                convection_coefficient=convection_coefficient,
                ambient_temperature=ambient_temperature,
                emissivity=emissivity,
            ) / (heat_capacity if heat_capacity is not None else 1.0)

        out = _apply_boundary_faces(out, u, c.boundary)

        if pins is not None:
            out = out.copy()
            out[pins] = pin_values[pins] if pin_values is not None else u[pins]

        return out.astype(u.dtype, copy=False)

    def run(self, temperature: np.ndarray, steps: int, **kwargs: object) -> np.ndarray:
        """Advance several time steps."""

        if steps < 0:
            raise ValueError("steps must be non-negative")

        u = np.asarray(temperature)
        for _ in range(steps):
            u = self.step(u, **kwargs)
        return u

    def diagnostics(
        self,
        temperature: np.ndarray,
        *,
        conductivity: np.ndarray | None = None,
        volumetric_heat_capacity: np.ndarray | None = None,
        reference_temperature: float = 0.0,
    ) -> dict[str, object]:
        """Return scalar thermal diagnostics and fixed-face heat fluxes."""

        return heat3d_diagnostics(
            temperature,
            dx=self.config.dx,
            dy=self.config.dy,
            dz=self.config.dz,
            boundary=self.config.boundary,
            conductivity=conductivity,
            volumetric_heat_capacity=volumetric_heat_capacity,
            reference_temperature=reference_temperature,
        )


def heat3d_diagnostics(
    temperature: np.ndarray,
    *,
    dx: float,
    dy: float,
    dz: float,
    boundary: Boundary | Heat3DBoundary = Boundary.INSULATED,
    conductivity: np.ndarray | None = None,
    volumetric_heat_capacity: np.ndarray | None = None,
    reference_temperature: float = 0.0,
) -> dict[str, object]:
    """Compute capacity-weighted energy and conductive fixed-face fluxes."""

    u = _validate_temperature(temperature, ndim=3)
    capacity = (
        _coerce_optional_field(volumetric_heat_capacity, u, "volumetric_heat_capacity", positive=True)
        if volumetric_heat_capacity is not None else np.ones_like(u)
    )
    k = (
        _coerce_optional_field(conductivity, u, "conductivity", positive=True)
        if conductivity is not None else np.ones_like(u)
    )
    energy = float(np.sum(capacity * (u - reference_temperature)))
    fluxes = {"x_min": 0.0, "x_max": 0.0, "y_min": 0.0, "y_max": 0.0, "z_min": 0.0, "z_max": 0.0}
    if isinstance(boundary, Heat3DBoundary):
        if boundary.x_min == Boundary.FIXED:
            fluxes["x_min"] = float(np.sum(k[:, :, 0] * (u[:, :, 0] - boundary.fixed_temperature) / max(dx / 2, np.finfo(u.dtype).eps)))
        if boundary.x_max == Boundary.FIXED:
            fluxes["x_max"] = float(np.sum(k[:, :, -1] * (u[:, :, -1] - boundary.fixed_temperature) / max(dx / 2, np.finfo(u.dtype).eps)))
        if boundary.y_min == Boundary.FIXED:
            fluxes["y_min"] = float(np.sum(k[:, 0, :] * (u[:, 0, :] - boundary.fixed_temperature) / max(dy / 2, np.finfo(u.dtype).eps)))
        if boundary.y_max == Boundary.FIXED:
            fluxes["y_max"] = float(np.sum(k[:, -1, :] * (u[:, -1, :] - boundary.fixed_temperature) / max(dy / 2, np.finfo(u.dtype).eps)))
        if boundary.z_min == Boundary.FIXED:
            fluxes["z_min"] = float(np.sum(k[0, :, :] * (u[0, :, :] - boundary.fixed_temperature) / max(dz / 2, np.finfo(u.dtype).eps)))
        if boundary.z_max == Boundary.FIXED:
            fluxes["z_max"] = float(np.sum(k[-1, :, :] * (u[-1, :, :] - boundary.fixed_temperature) / max(dz / 2, np.finfo(u.dtype).eps)))
    return {
        "minTemperature": float(u.min()),
        "maxTemperature": float(u.max()),
        "meanTemperature": float(u.mean()),
        "thermalEnergy": energy,
        "boundaryHeatFlux": fluxes,
    }


def material_energy_diagnostics(
    temperature: np.ndarray,
    material: np.ndarray,
    *,
    volumetric_heat_capacity: np.ndarray | None = None,
    reference_temperature: float = 0.0,
    material_names: dict[int, str] | None = None,
) -> dict[str, dict[str, float]]:
    """Return per-material capacity-weighted energy and temperature extrema.

    This exists to make claims like "the blades heated up after the hub" or
    "the housing barely moved" checkable rather than assessed by eye from a
    volume render. ``material`` is a per-cell integer id (0 for inactive
    background cells, which are ignored); ``material_names`` optionally maps
    ids to human-readable keys in the result (unmapped ids fall back to
    ``"material_<id>"``).
    """

    u = _validate_temperature(temperature, ndim=3)
    material = np.asarray(material)
    if material.shape != u.shape:
        raise ValueError("material must match temperature shape")
    capacity = (
        _coerce_optional_field(volumetric_heat_capacity, u, "volumetric_heat_capacity", positive=True)
        if volumetric_heat_capacity is not None
        else np.ones_like(u)
    )
    names = material_names or {}

    result: dict[str, dict[str, float]] = {}
    for material_id in sorted(int(value) for value in np.unique(material) if value != 0):
        cells = material == material_id
        label = names.get(material_id, f"material_{material_id}")
        cell_temperature = u[cells]
        result[label] = {
            "materialId": material_id,
            "cellCount": int(cells.sum()),
            "minTemperature": float(cell_temperature.min()),
            "maxTemperature": float(cell_temperature.max()),
            "meanTemperature": float(cell_temperature.mean()),
            "thermalEnergy": float(np.sum(capacity[cells] * (cell_temperature - reference_temperature))),
        }
    return result


def _pad_boundary(u: np.ndarray, boundary: Boundary | Heat3DBoundary) -> np.ndarray:
    if boundary == Boundary.INSULATED:
        return np.pad(u, 1, mode="edge")
    if boundary == Boundary.FIXED:
        return np.pad(u, 1, mode="constant")
    if isinstance(boundary, Heat3DBoundary):
        padded = np.pad(u, 1, mode="edge")
        if boundary.x_min == Boundary.FIXED:
            padded[:, :, 0] = boundary.fixed_temperature
            padded[:, :, 1] = boundary.fixed_temperature
        if boundary.x_max == Boundary.FIXED:
            padded[:, :, -1] = boundary.fixed_temperature
            padded[:, :, -2] = boundary.fixed_temperature
        if boundary.y_min == Boundary.FIXED:
            padded[:, 0, :] = boundary.fixed_temperature
            padded[:, 1, :] = boundary.fixed_temperature
        if boundary.y_max == Boundary.FIXED:
            padded[:, -1, :] = boundary.fixed_temperature
            padded[:, -2, :] = boundary.fixed_temperature
        if boundary.z_min == Boundary.FIXED:
            padded[0, :, :] = boundary.fixed_temperature
            padded[1, :, :] = boundary.fixed_temperature
        if boundary.z_max == Boundary.FIXED:
            padded[-1, :, :] = boundary.fixed_temperature
            padded[-2, :, :] = boundary.fixed_temperature
        return padded
    raise ValueError(f"unsupported boundary: {boundary}")


def _apply_boundary_faces(
    out: np.ndarray, previous: np.ndarray, boundary: Boundary | Heat3DBoundary
) -> np.ndarray:
    if boundary == Boundary.FIXED:
        out = out.copy()
        out[0, :, :] = previous[0, :, :]
        out[-1, :, :] = previous[-1, :, :]
        out[:, 0, :] = previous[:, 0, :]
        out[:, -1, :] = previous[:, -1, :]
        out[:, :, 0] = previous[:, :, 0]
        out[:, :, -1] = previous[:, :, -1]
        return out
    if isinstance(boundary, Heat3DBoundary):
        out = out.copy()
        if boundary.x_min == Boundary.FIXED:
            out[:, :, 0] = boundary.fixed_temperature
        if boundary.x_max == Boundary.FIXED:
            out[:, :, -1] = boundary.fixed_temperature
        if boundary.y_min == Boundary.FIXED:
            out[:, 0, :] = boundary.fixed_temperature
        if boundary.y_max == Boundary.FIXED:
            out[:, -1, :] = boundary.fixed_temperature
        if boundary.z_min == Boundary.FIXED:
            out[0, :, :] = boundary.fixed_temperature
        if boundary.z_max == Boundary.FIXED:
            out[-1, :, :] = boundary.fixed_temperature
    return out


def _validate_temperature(temperature: np.ndarray, *, ndim: int) -> np.ndarray:
    u = np.asarray(temperature)
    if u.ndim != ndim:
        raise ValueError(f"temperature must be a {ndim}D array")
    if any(size < 3 for size in u.shape):
        raise ValueError("temperature dimensions must be at least 3 cells")
    if not np.issubdtype(u.dtype, np.floating):
        raise TypeError("temperature must use a floating dtype")
    return u


def _coerce_optional_field(
    field: np.ndarray | None,
    temperature: np.ndarray,
    name: str,
    *,
    positive: bool = False,
) -> np.ndarray | None:
    if field is None:
        return None

    out = np.asarray(field, dtype=temperature.dtype)
    if out.shape != temperature.shape:
        raise ValueError(f"{name} must match temperature shape")
    if positive and np.any(out <= 0):
        raise ValueError(f"{name} values must be positive")
    return out


def _coerce_optional_mask(mask: np.ndarray | None, temperature: np.ndarray) -> np.ndarray | None:
    if mask is None:
        return None

    out = np.asarray(mask, dtype=bool)
    if out.shape != temperature.shape:
        raise ValueError("fixed_mask must match temperature shape")
    return out


def _harmonic_mean(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return 2 * left * right / np.maximum(left + right, np.finfo(left.dtype).tiny)


def _validate_surface_terms(convection_coefficient: float, emissivity: float) -> None:
    if convection_coefficient < 0:
        raise ValueError("convection_coefficient must be non-negative")
    if not 0 <= emissivity <= 1:
        raise ValueError("emissivity must be in the range [0, 1]")


def _surface_loss(
    temperature: np.ndarray,
    *,
    convection_coefficient: float,
    ambient_temperature: float,
    emissivity: float,
) -> np.ndarray:
    loss = np.zeros_like(temperature)
    surface = np.zeros_like(temperature, dtype=bool)
    surface[0, :, :] = True
    surface[-1, :, :] = True
    surface[:, 0, :] = True
    surface[:, -1, :] = True
    surface[:, :, 0] = True
    surface[:, :, -1] = True
    delta = temperature - ambient_temperature
    loss[surface] = convection_coefficient * delta[surface]
    if emissivity:
        kelvin = temperature + 273.15
        ambient_kelvin = ambient_temperature + 273.15
        loss[surface] += emissivity * STEFAN_BOLTZMANN * (
            kelvin[surface] ** 4 - ambient_kelvin**4
        )
    return loss
