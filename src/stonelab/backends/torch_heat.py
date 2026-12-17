from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stonelab.heat import Boundary, Heat3DBoundary, Heat3DConfig

# Keyword arguments to `step()` that are always full per-cell fields matching
# the temperature shape. `run_tensor` pre-converts only these to device
# tensors once, before the step loop, as a performance optimization. Every
# other keyword (`advection_velocity`'s tuple of scalars-or-fields,
# `inlet_temperature`, `interface_heat_transfer`, `convection_coefficient`,
# `ambient_temperature`, `emissivity`) must reach `step()` unmodified: it
# already knows how to convert those itself, and forcing them through
# `_as_tensor` here corrupts non-array values (a 3-tuple of floats becomes one
# length-3 tensor, which then unpacks into scalar 0-d tensors that fail the
# per-cell shape checks in `step()`).
_FIELD_KWARGS = frozenset(
    {
        "alpha",
        "conductivity",
        "volumetric_heat_capacity",
        "source",
        "fixed_mask",
        "fixed_temperature",
        "fluid_mask",
    }
)


@dataclass(frozen=True)
class TorchHeat3D:
    """Torch backend for the 3D heat stencil.

    This runs on CUDA when ``device="cuda"`` and CUDA is available. It can also
    run on CPU, which is useful for validating backend behavior without a GPU.
    """

    config: Heat3DConfig
    device: str = "auto"

    def __post_init__(self) -> None:
        torch = _torch()
        selected = self.device
        if selected == "auto":
            selected = "cuda" if torch.cuda.is_available() else "cpu"
        object.__setattr__(self, "device", selected)

    def step(
        self,
        temperature: object,
        *,
        alpha: object | None = None,
        conductivity: object | None = None,
        volumetric_heat_capacity: object | None = None,
        source: object | None = None,
        advection_velocity: tuple[float | object, float | object, float | object] | None = None,
        fluid_mask: object | None = None,
        inlet_temperature: float | None = None,
        interface_heat_transfer: float = 0.0,
        convection_coefficient: float = 0.0,
        ambient_temperature: float = 20.0,
        emissivity: float = 0.0,
        fixed_mask: object | None = None,
        fixed_temperature: object | None = None,
    ) -> object:
        torch = _torch()
        functional = _torch_functional()
        u = _as_tensor(temperature, device=self.device)
        if u.ndim != 3:
            raise ValueError("temperature must be a 3D tensor")

        c = self.config
        mode = "replicate" if c.boundary != Boundary.FIXED else "constant"
        padded = functional.pad(u[None, None, ...], (1, 1, 1, 1, 1, 1), mode=mode).squeeze(0).squeeze(0)
        if isinstance(c.boundary, Heat3DBoundary):
            if c.boundary.x_min == Boundary.FIXED:
                padded[:, :, 0] = c.boundary.fixed_temperature
                padded[:, :, 1] = c.boundary.fixed_temperature
            if c.boundary.x_max == Boundary.FIXED:
                padded[:, :, -1] = c.boundary.fixed_temperature
                padded[:, :, -2] = c.boundary.fixed_temperature
            if c.boundary.y_min == Boundary.FIXED:
                padded[:, 0, :] = c.boundary.fixed_temperature
                padded[:, 1, :] = c.boundary.fixed_temperature
            if c.boundary.y_max == Boundary.FIXED:
                padded[:, -1, :] = c.boundary.fixed_temperature
                padded[:, -2, :] = c.boundary.fixed_temperature
            if c.boundary.z_min == Boundary.FIXED:
                padded[0, :, :] = c.boundary.fixed_temperature
                padded[1, :, :] = c.boundary.fixed_temperature
            if c.boundary.z_max == Boundary.FIXED:
                padded[-1, :, :] = c.boundary.fixed_temperature
                padded[-2, :, :] = c.boundary.fixed_temperature
        center = padded[1:-1, 1:-1, 1:-1]
        laplacian = (
            (padded[1:-1, 1:-1, 2:] - 2 * center + padded[1:-1, 1:-1, :-2]) / c.dx**2
            + (padded[1:-1, 2:, 1:-1] - 2 * center + padded[1:-1, :-2, 1:-1]) / c.dy**2
            + (padded[2:, 1:-1, 1:-1] - 2 * center + padded[:-2, 1:-1, 1:-1]) / c.dz**2
        )
        if (conductivity is None) != (volumetric_heat_capacity is None):
            raise ValueError("conductivity and volumetric_heat_capacity must be provided together")
        if convection_coefficient < 0:
            raise ValueError("convection_coefficient must be non-negative")
        if not 0 <= emissivity <= 1:
            raise ValueError("emissivity must be in the range [0, 1]")
        if interface_heat_transfer < 0:
            raise ValueError("interface_heat_transfer must be non-negative")
        if conductivity is None:
            alpha_field = _as_tensor(alpha, like=u, device=self.device) if alpha is not None else c.alpha
            out = center + c.dt * alpha_field * laplacian
        else:
            k = functional.pad(
                _as_tensor(conductivity, like=u, device=self.device)[None, None, ...],
                (1, 1, 1, 1, 1, 1), mode=mode,
            ).squeeze(0).squeeze(0)
            k_center = k[1:-1, 1:-1, 1:-1]
            harmonic = lambda left, right: 2 * left * right / torch.clamp(left + right, min=torch.finfo(u.dtype).tiny)
            divergence = (
                harmonic(k_center, k[1:-1, 1:-1, 2:]) * (padded[1:-1, 1:-1, 2:] - center)
                - harmonic(k_center, k[1:-1, 1:-1, :-2]) * (center - padded[1:-1, 1:-1, :-2])
            ) / c.dx**2
            divergence = divergence + (
                harmonic(k_center, k[1:-1, 2:, 1:-1]) * (padded[1:-1, 2:, 1:-1] - center)
                - harmonic(k_center, k[1:-1, :-2, 1:-1]) * (center - padded[1:-1, :-2, 1:-1])
            ) / c.dy**2
            divergence = divergence + (
                harmonic(k_center, k[2:, 1:-1, 1:-1]) * (padded[2:, 1:-1, 1:-1] - center)
                - harmonic(k_center, k[:-2, 1:-1, 1:-1]) * (center - padded[:-2, 1:-1, 1:-1])
            ) / c.dz**2
            capacity = _as_tensor(volumetric_heat_capacity, like=u, device=self.device)
            out = center + c.dt * divergence / capacity
        if source is not None:
            out = out + c.dt * _as_tensor(source, like=u, device=self.device)
        if advection_velocity is not None:
            if fluid_mask is None:
                raise ValueError("fluid_mask is required with advection_velocity")
            if len(advection_velocity) != 3:
                raise ValueError("advection_velocity must be (vz, vy, vx)")
            fluid = _as_tensor(fluid_mask, device=self.device).bool()
            padded_fluid = functional.pad(
                fluid[None, None, ...].to(dtype=u.dtype),
                (1, 1, 1, 1, 1, 1),
                mode="replicate",
            ).squeeze(0).squeeze(0).bool()
            vz, vy, vx = advection_velocity
            advection = torch.zeros_like(u)

            def velocity_term(velocity: object, positive_upstream: object, negative_upstream: object,
                              positive_fluid: object, negative_fluid: object, spacing: float,
                              inlet_index: tuple[object, ...]) -> object:
                field = (
                    velocity
                    if torch.is_tensor(velocity)
                    else _as_tensor(velocity, like=u, device=self.device)
                    if np.ndim(velocity)
                    else None
                )
                if field is not None:
                    field = field.to(device=self.device, dtype=u.dtype)
                    if field.shape != u.shape:
                        raise ValueError("velocity fields must match temperature shape")
                    positive = field >= 0
                    upstream = torch.where(positive, positive_upstream, negative_upstream)
                    upstream_fluid = torch.where(positive, positive_fluid, negative_fluid)
                    upstream = torch.where(upstream_fluid, upstream, center)
                    if inlet_temperature is not None:
                        inlet = torch.zeros_like(positive)
                        inlet[inlet_index] = positive[inlet_index]
                        upstream = torch.where(inlet, inlet_temperature, upstream)
                    # See the matching comment in heat.py's velocity_term:
                    # scale by |v|, not the signed velocity -- `upstream`
                    # already encodes the flow direction via which neighbor
                    # was selected, so using the signed field here silently
                    # downgrades the scheme to downwind (unconditionally
                    # unstable) differencing wherever the velocity is
                    # negative.
                    return -torch.abs(field) * (center - upstream) / spacing
                scalar = float(velocity)
                if scalar == 0:
                    return torch.zeros_like(u)
                upstream = positive_upstream if scalar > 0 else negative_upstream
                upstream_fluid = positive_fluid if scalar > 0 else negative_fluid
                upstream = torch.where(upstream_fluid, upstream, center)
                if scalar > 0 and inlet_temperature is not None:
                    upstream = upstream.clone()
                    upstream[inlet_index] = inlet_temperature
                return -abs(scalar) * (center - upstream) / spacing

            advection = advection + velocity_term(
                vz, padded[:-2, 1:-1, 1:-1], padded[2:, 1:-1, 1:-1],
                padded_fluid[:-2, 1:-1, 1:-1], padded_fluid[2:, 1:-1, 1:-1],
                c.dz, (0, slice(None), slice(None)),
            )
            advection = advection + velocity_term(
                vy, padded[1:-1, :-2, 1:-1], padded[1:-1, 2:, 1:-1],
                padded_fluid[1:-1, :-2, 1:-1], padded_fluid[1:-1, 2:, 1:-1],
                c.dy, (slice(None), 0, slice(None)),
            )
            advection = advection + velocity_term(
                vx, padded[1:-1, 1:-1, :-2], padded[1:-1, 1:-1, 2:],
                padded_fluid[1:-1, 1:-1, :-2], padded_fluid[1:-1, 1:-1, 2:],
                c.dx, (slice(None), slice(None), 0),
            )
            out = torch.where(fluid, out + c.dt * advection, out)
        if interface_heat_transfer:
            if fluid_mask is None:
                raise ValueError("fluid_mask is required with interface_heat_transfer")
            fixed = _as_tensor(fixed_mask, device=self.device).bool() if fixed_mask is not None else torch.zeros_like(fluid)
            solid = (~fluid) & ~fixed
            capacity_field = (
                _as_tensor(volumetric_heat_capacity, like=u, device=self.device)
                if volumetric_heat_capacity is not None else 1.0
            )
            pairs = (
                ((slice(None, -1), slice(None), slice(None)), (slice(1, None), slice(None), slice(None))),
                ((slice(None), slice(None, -1), slice(None)), (slice(None), slice(1, None), slice(None))),
                ((slice(None), slice(None), slice(None, -1)), (slice(None), slice(None), slice(1, None))),
            )
            for left, right in pairs:
                interface = (fluid[left] & solid[right]) | (solid[left] & fluid[right])
                delta = torch.where(interface, interface_heat_transfer * (u[right] - u[left]), torch.zeros_like(u[left]))
                out[left] = out[left] + c.dt * delta / capacity_field[left]
                out[right] = out[right] - c.dt * delta / capacity_field[right]
        if convection_coefficient or emissivity:
            surface = torch.zeros_like(u, dtype=torch.bool)
            surface[0, :, :] = True
            surface[-1, :, :] = True
            surface[:, 0, :] = True
            surface[:, -1, :] = True
            surface[:, :, 0] = True
            surface[:, :, -1] = True
            loss = convection_coefficient * (u - ambient_temperature)
            if emissivity:
                sigma = 5.670374419e-8
                loss = loss + emissivity * sigma * (
                    (u + 273.15) ** 4 - (ambient_temperature + 273.15) ** 4
                )
            capacity = (
                _as_tensor(volumetric_heat_capacity, like=u, device=self.device)
                if volumetric_heat_capacity is not None else 1.0
            )
            out = out - c.dt * torch.where(surface, loss / capacity, torch.zeros_like(out))

        if c.boundary == Boundary.FIXED:
            out = out.clone()
            out[0, :, :] = u[0, :, :]
            out[-1, :, :] = u[-1, :, :]
            out[:, 0, :] = u[:, 0, :]
            out[:, -1, :] = u[:, -1, :]
            out[:, :, 0] = u[:, :, 0]
            out[:, :, -1] = u[:, :, -1]
        elif isinstance(c.boundary, Heat3DBoundary):
            out = out.clone()
            if c.boundary.x_min == Boundary.FIXED:
                out[:, :, 0] = c.boundary.fixed_temperature
            if c.boundary.x_max == Boundary.FIXED:
                out[:, :, -1] = c.boundary.fixed_temperature
            if c.boundary.y_min == Boundary.FIXED:
                out[:, 0, :] = c.boundary.fixed_temperature
            if c.boundary.y_max == Boundary.FIXED:
                out[:, -1, :] = c.boundary.fixed_temperature
            if c.boundary.z_min == Boundary.FIXED:
                out[0, :, :] = c.boundary.fixed_temperature
            if c.boundary.z_max == Boundary.FIXED:
                out[-1, :, :] = c.boundary.fixed_temperature

        if fixed_mask is not None:
            mask = _as_tensor(fixed_mask, device=self.device).bool()
            pins = _as_tensor(fixed_temperature, like=u, device=self.device) if fixed_temperature is not None else u
            out = torch.where(mask, pins, out)

        return out

    def run_numpy(
        self,
        temperature: np.ndarray,
        steps: int,
        **kwargs: object,
    ) -> np.ndarray:
        u = self.run_tensor(temperature, steps=steps, **kwargs)
        return u.detach().cpu().numpy()

    def run_tensor(
        self,
        temperature: object,
        steps: int,
        **kwargs: object,
    ) -> object:
        if steps < 0:
            raise ValueError("steps must be non-negative")

        torch = _torch()
        u = _as_tensor(temperature, device=self.device)
        converted = {
            key: (_as_tensor(value, device=self.device) if key in _FIELD_KWARGS else value)
            if value is not None
            else None
            for key, value in kwargs.items()
        }
        for _ in range(steps):
            u = self.step(u, **converted)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        return u


def _torch() -> object:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Torch backend requires PyTorch to be installed") from exc
    return torch


def _torch_functional() -> object:
    try:
        import torch.nn.functional as functional
    except ImportError as exc:
        raise RuntimeError("Torch backend requires PyTorch to be installed") from exc
    return functional


def _as_tensor(value: object, *, device: str, like: object | None = None) -> object:
    torch = _torch()
    if value is None:
        raise ValueError("value cannot be None")
    if torch.is_tensor(value):
        return value.to(device=device)
    array = np.asarray(value)
    if array.dtype == np.bool_:
        return torch.as_tensor(array, dtype=torch.bool, device=device)
    dtype = like.dtype if like is not None else torch.float32
    return torch.as_tensor(array, dtype=dtype, device=device)
