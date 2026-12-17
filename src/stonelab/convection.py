"""Couples `flow.NavierStokes3D` to `heat.Heat3D`: buoyancy-driven convection.

Neither solver knows about the other. This module is the entire coupling:
each step, the velocity field is advanced using the *current* temperature
field for buoyancy, and the temperature field is then advanced using the
*new* velocity field for advection (a standard explicit operator-split
scheme -- Boussinesq buoyancy in, advected heat out).
"""

from __future__ import annotations

import numpy as np

from .flow import NavierStokes3D, VectorField
from .heat import Heat3D


def rayleigh_number(
    *,
    buoyancy_coefficient: float,
    delta_temperature: float,
    height: float,
    viscosity: float,
    diffusivity: float,
) -> float:
    """Ra = buoyancy_coefficient * delta_T * height^3 / (viscosity * diffusivity).

    `buoyancy_coefficient` here plays the role of `g * beta` (gravitational
    acceleration times thermal expansion coefficient) in the usual
    Boussinesq formula -- it is exactly the coefficient `flow.py`'s
    `NavierStokes3D.step(..., buoyancy_coefficient=...)` takes, since that
    is defined as the acceleration per unit temperature difference from
    ambient. Below the critical value (~1707.76 for two rigid, no-slip
    boundaries and an idealized infinite horizontal layer -- see Chandrasekhar,
    *Hydrodynamic and Hydromagnetic Stability*, 1961), a perturbation to the
    conductive equilibrium decays; above it, buoyancy overcomes viscous and
    thermal dissipation and the perturbation grows into real convection.
    """

    if viscosity <= 0 or diffusivity <= 0:
        raise ValueError("viscosity and diffusivity must be positive")
    if height <= 0:
        raise ValueError("height must be positive")
    return buoyancy_coefficient * delta_temperature * height**3 / (viscosity * diffusivity)


def convection_step(
    temperature: np.ndarray,
    velocity: VectorField,
    *,
    flow_solver: NavierStokes3D,
    heat_solver: Heat3D,
    conductivity: np.ndarray,
    heat_capacity: np.ndarray,
    fixed_mask: np.ndarray,
    fixed_temperature: np.ndarray,
    fluid_mask: np.ndarray,
    buoyancy_coefficient: float,
    solid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, VectorField, np.ndarray]:
    """Advance temperature and velocity by one coupled step.

    Returns `(temperature, velocity, pressure)`. `fluid_mask` is the same
    mask `Heat3D.step`'s `advection_velocity` path already requires --
    cells outside it are conduction-only, matching a solid (non-advecting)
    region. Buoyancy has no separate `ambient_temperature` input: see
    `NavierStokes3D.step`'s docstring for why it is defined relative to the
    horizontal mean at each height instead.
    """

    velocity, pressure = flow_solver.step(
        velocity,
        temperature=temperature,
        buoyancy_coefficient=buoyancy_coefficient,
        solid_mask=solid_mask,
    )
    temperature = heat_solver.step(
        temperature,
        conductivity=conductivity,
        volumetric_heat_capacity=heat_capacity,
        advection_velocity=velocity,
        fluid_mask=fluid_mask,
        fixed_mask=fixed_mask,
        fixed_temperature=fixed_temperature,
    )
    return temperature, velocity, pressure


def kinetic_energy(velocity: VectorField) -> float:
    """Sum of v^2 over the domain -- used to detect whether a perturbation
    to the conductive equilibrium is growing (convecting) or decaying
    (stable), the direct empirical signature of crossing the critical
    Rayleigh number."""

    return float(sum(np.sum(np.square(component)) for component in velocity))
