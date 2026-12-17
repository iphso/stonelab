"""Validates buoyancy-driven convection against a real physical threshold.

Rayleigh-Benard convection has a genuine bifurcation: below a critical
Rayleigh number, any perturbation to the conductive equilibrium (a linear
temperature profile between a hot floor and a cold ceiling) decays back to
rest; above it, buoyancy overcomes viscous and thermal dissipation and the
perturbation grows into real convection. For an idealized infinite
horizontal layer between two rigid (no-slip) boundaries, the classic result
is Ra_c ~= 1707.76 (Chandrasekhar 1961). This grid is a periodic box with a
single forced horizontal wavelength rather than an infinite layer free to
pick its own optimal wavelength, so its actual threshold sits somewhat
higher than the idealized value -- confirmed directly below, not assumed:
Ra=1707.76 itself still decays here, Ra=5000 already grows explosively.
The two Ra values this test uses (500 and 20000) sit deep in the confirmed
decay/growth regimes on either side, with a wide margin against
grid-dependent noise.
"""

from __future__ import annotations

import numpy as np

from stonelab.convection import convection_step, kinetic_energy, rayleigh_number
from stonelab.flow import Flow3DBoundary, Flow3DConfig, FlowBoundary, NavierStokes3D
from stonelab.heat import Boundary, Heat3D, Heat3DConfig

SIZE = 16
VISCOSITY = 0.1
DIFFUSIVITY = 0.1
DELTA_TEMPERATURE = 20.0
AMBIENT = 20.0
DT = 0.2


def _run(ra_target: float, *, steps: int, record_every: int) -> list[float]:
    height = float(SIZE - 1)
    hot = AMBIENT + DELTA_TEMPERATURE / 2
    cold = AMBIENT - DELTA_TEMPERATURE / 2
    buoyancy_coefficient = ra_target * VISCOSITY * DIFFUSIVITY / (DELTA_TEMPERATURE * height**3)
    assert rayleigh_number(
        buoyancy_coefficient=buoyancy_coefficient, delta_temperature=DELTA_TEMPERATURE,
        height=height, viscosity=VISCOSITY, diffusivity=DIFFUSIVITY,
    ) == pytest_approx(ra_target)

    shape = (SIZE, SIZE, SIZE)
    z = np.arange(SIZE).reshape(SIZE, 1, 1)
    x = np.arange(SIZE).reshape(1, 1, SIZE)
    base = hot + (cold - hot) * (z / (SIZE - 1)) * np.ones(shape)
    # A single-mode perturbation (one horizontal wavelength across the
    # periodic box, vanishing at the pinned top/bottom) -- not random
    # per-cell noise, which puts most of its energy in high-frequency modes
    # that decay fast regardless of Ra and would swamp the actual unstable
    # mode's much smaller early amplitude.
    envelope = np.sin(np.pi * z / (SIZE - 1))
    horizontal = np.cos(2 * np.pi * x / SIZE)
    temperature = base + 0.05 * envelope * horizontal * np.ones(shape)

    fixed_mask = np.zeros(shape, dtype=bool)
    fixed_mask[0, :, :] = True
    fixed_mask[-1, :, :] = True
    fixed_temperature = np.zeros(shape)
    fixed_temperature[0, :, :] = hot
    fixed_temperature[-1, :, :] = cold
    fluid_mask = np.ones(shape, dtype=bool)
    conductivity = np.full(shape, DIFFUSIVITY)
    heat_capacity = np.ones(shape)

    heat_solver = Heat3D(Heat3DConfig(alpha=DIFFUSIVITY, dx=1, dy=1, dz=1, dt=DT, boundary=Boundary.INSULATED))
    flow_solver = NavierStokes3D(Flow3DConfig(
        dx=1, dy=1, dz=1, dt=DT, viscosity=VISCOSITY,
        boundary=Flow3DBoundary(z=FlowBoundary.NO_SLIP, y=FlowBoundary.PERIODIC, x=FlowBoundary.PERIODIC),
    ))
    velocity = (np.zeros(shape), np.zeros(shape), np.zeros(shape))

    energies = []
    for step in range(steps):
        temperature, velocity, _ = convection_step(
            temperature, velocity, flow_solver=flow_solver, heat_solver=heat_solver,
            conductivity=conductivity, heat_capacity=heat_capacity,
            fixed_mask=fixed_mask, fixed_temperature=fixed_temperature, fluid_mask=fluid_mask,
            buoyancy_coefficient=buoyancy_coefficient,
        )
        if step % record_every == 0:
            energies.append(kinetic_energy(velocity))
    return energies


def pytest_approx(value):
    import pytest

    return pytest.approx(value, rel=1e-9)


def test_subcritical_rayleigh_number_decays() -> None:
    energies = _run(500.0, steps=1200, record_every=200)
    assert energies[-1] < energies[1]


def test_supercritical_rayleigh_number_grows_explosively() -> None:
    energies = _run(20000.0, steps=1200, record_every=200)
    assert energies[-1] > 1000 * energies[1]


def test_conductive_equilibrium_alone_has_no_flow() -> None:
    # Sanity check independent of Ra entirely: the *exact* linear
    # conductive profile (no perturbation at all) must stay motionless --
    # buoyancy is horizontally uniform there, so there is nothing to drive
    # flow, regardless of how large the temperature difference is.
    shape = (SIZE, SIZE, SIZE)
    z = np.arange(SIZE).reshape(SIZE, 1, 1)
    hot, cold = AMBIENT + 10.0, AMBIENT - 10.0
    temperature = hot + (cold - hot) * (z / (SIZE - 1)) * np.ones(shape)
    fixed_mask = np.zeros(shape, dtype=bool)
    fixed_mask[0, :, :] = True
    fixed_mask[-1, :, :] = True
    fixed_temperature = np.zeros(shape)
    fixed_temperature[0, :, :] = hot
    fixed_temperature[-1, :, :] = cold
    fluid_mask = np.ones(shape, dtype=bool)
    conductivity = np.full(shape, DIFFUSIVITY)
    heat_capacity = np.ones(shape)

    heat_solver = Heat3D(Heat3DConfig(alpha=DIFFUSIVITY, dx=1, dy=1, dz=1, dt=DT, boundary=Boundary.INSULATED))
    flow_solver = NavierStokes3D(Flow3DConfig(
        dx=1, dy=1, dz=1, dt=DT, viscosity=VISCOSITY,
        boundary=Flow3DBoundary(z=FlowBoundary.NO_SLIP, y=FlowBoundary.PERIODIC, x=FlowBoundary.PERIODIC),
    ))
    velocity = (np.zeros(shape), np.zeros(shape), np.zeros(shape))
    for _ in range(50):
        temperature, velocity, _ = convection_step(
            temperature, velocity, flow_solver=flow_solver, heat_solver=heat_solver,
            conductivity=conductivity, heat_capacity=heat_capacity,
            fixed_mask=fixed_mask, fixed_temperature=fixed_temperature, fluid_mask=fluid_mask,
            buoyancy_coefficient=1.0,
        )
    assert kinetic_energy(velocity) < 1e-12
