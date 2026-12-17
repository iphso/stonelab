"""Physics-level checks for the incompressible Navier-Stokes solver.

Mirrors the approach in tests/test_thermal_wave.py: validate against a
genuine closed-form solution (the Taylor-Green vortex) rather than only
checking internal self-consistency, then check the qualitative physical
signatures (divergence-free, no-slip walls, buoyancy direction) directly.
"""

from __future__ import annotations

import numpy as np
import pytest

from stonelab.flow import (
    Flow3DBoundary,
    Flow3DConfig,
    FlowBoundary,
    NavierStokes3D,
    max_abs_divergence,
    stable_dt_3d_flow,
)
from stonelab.reference import taylor_green_vortex


def _taylor_green_grid(n: int):
    # Periodic domain [0, 2*pi) x [0, 2*pi), cell-centered samples.
    coords = (np.arange(n) + 0.5) * (2 * np.pi / n)
    z, y, x = np.meshgrid(np.arange(4), coords, coords, indexing="ij")
    return z, y, x


def test_taylor_green_vortex_matches_analytical_decay() -> None:
    n = 32
    viscosity = 0.05
    dx = 2 * np.pi / n
    _, y, x = _taylor_green_grid(n)

    u0, v0, _ = taylor_green_vortex(x, y, 0.0, viscosity=viscosity)
    # 3D domain, but the exact solution has no z-dependence and vz=0 --
    # it stays exactly 2D-invariant for all time on a periodic grid, so a
    # thin periodic-in-z slab is a valid (and cheap) 3D test of the full
    # solver: advection, viscous diffusion, and pressure projection all
    # have to be right for this to hold.
    vz = np.zeros_like(u0)
    vy = v0
    vx = u0

    max_speed = float(np.max(np.abs(vx)))
    dt = stable_dt_3d_flow(dx, dx, 1.0, viscosity=viscosity, max_velocity=max_speed, safety=0.3)
    config = Flow3DConfig(
        dx=dx, dy=dx, dz=1.0, dt=dt, viscosity=viscosity,
        boundary=Flow3DBoundary(z=FlowBoundary.PERIODIC, y=FlowBoundary.PERIODIC, x=FlowBoundary.PERIODIC),
    )
    solver = NavierStokes3D(config)

    steps = int(1.0 / dt)
    t = 0.0
    for step in range(steps):
        (vz, vy, vx), _ = solver.step((vz, vy, vx))
        t = (step + 1) * dt

    u_exact, v_exact, _ = taylor_green_vortex(x, y, t, viscosity=viscosity)
    np.testing.assert_allclose(vx, u_exact, atol=0.03)
    np.testing.assert_allclose(vy, v_exact, atol=0.03)
    np.testing.assert_allclose(vz, 0.0, atol=1e-8)

    # The decay itself, checked directly against the closed form, not just
    # the full field shape: amplitude should have dropped by exp(-2*nu*t).
    expected_ratio = np.exp(-2 * viscosity * t)
    simulated_ratio = float(np.max(np.abs(vx))) / max_speed
    assert simulated_ratio == pytest.approx(expected_ratio, rel=0.05)


def test_projection_matches_predicted_checkerboard_residual() -> None:
    # This solver is collocated (velocity and pressure share cell centers),
    # not a staggered MAC grid -- see the long comment on
    # `_laplacian_pressure` in flow.py. That has a precise, derivable
    # consequence in Fourier space: the compact Laplacian used for the
    # pressure solve and the composed (central-diff gradient then
    # central-diff divergence) operator that projection actually needs to
    # invert differ by a factor of cos^2(k*h/2) at wavenumber k, so a
    # single-mode divergence field of magnitude D is only reduced to
    # `D * (1 - cos^2(k*h/2))` after projection, not to zero. Check the
    # solver actually hits that closed-form prediction, not just "smaller
    # than before" -- the same standard this project holds every other
    # scenario's dynamics to (see test_thermal_wave.py).
    n = 16
    h = 1.0
    k = 2 * np.pi / n  # one full cycle across the periodic domain
    config = Flow3DConfig(
        dx=h, dy=h, dz=h, dt=0.01, viscosity=0.1,
        boundary=Flow3DBoundary(
            z=FlowBoundary.PERIODIC, y=FlowBoundary.PERIODIC, x=FlowBoundary.PERIODIC
        ),
    )
    solver = NavierStokes3D(config)
    _, _, x = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
    vx = np.sin(k * x)
    vy = np.zeros_like(vx)
    vz = np.zeros_like(vx)

    before = max_abs_divergence(solver, (vz, vy, vx))
    (vz, vy, vx), pressure = solver.step((vz, vy, vx))
    after = max_abs_divergence(solver, (vz, vy, vx))

    predicted_ratio = 1 - np.cos(k * h / 2) ** 2
    assert after / before == pytest.approx(predicted_ratio, rel=0.05)
    assert after < 0.05 * before  # this mode is low-frequency: nearly all of it is removed


def test_no_slip_walls_stay_zero_velocity() -> None:
    n = 10
    shape = (n, n, n)
    config = Flow3DConfig(dx=1.0, dy=1.0, dz=1.0, dt=0.01, viscosity=0.1)  # all NO_SLIP
    solver = NavierStokes3D(config)
    rng = np.random.default_rng(1)
    velocity = tuple(rng.normal(scale=0.2, size=shape) for _ in range(3))

    for _ in range(20):
        velocity, _ = solver.step(velocity)

    for component in velocity:
        assert np.all(component[0, :, :] == 0.0)
        assert np.all(component[-1, :, :] == 0.0)
        assert np.all(component[:, 0, :] == 0.0)
        assert np.all(component[:, -1, :] == 0.0)
        assert np.all(component[:, :, 0] == 0.0)
        assert np.all(component[:, :, -1] == 0.0)


def test_buoyancy_accelerates_warm_fluid_upward() -> None:
    # A qualitative, sign-level sanity check (same spirit as the advection
    # sign-bug regression tests in test_heat3d.py): a warm blob in an
    # otherwise-ambient no-slip box should start moving in +z (up, matching
    # the WebGL viewer's grid-z-is-screen-up convention), not down or
    # nowhere.
    n = 16
    shape = (n, n, n)
    config = Flow3DConfig(dx=1.0, dy=1.0, dz=1.0, dt=0.02, viscosity=0.2)
    solver = NavierStokes3D(config)
    ambient = 20.0
    temperature = np.full(shape, ambient)
    cz, cy, cx = n // 2, n // 2, n // 2
    temperature[cz - 1 : cz + 1, cy - 1 : cy + 1, cx - 1 : cx + 1] = ambient + 50.0

    vz = np.zeros(shape)
    vy = np.zeros(shape)
    vx = np.zeros(shape)
    (vz, vy, vx), _ = solver.step(
        (vz, vy, vx),
        temperature=temperature,
        buoyancy_coefficient=0.05,
    )

    assert vz[cz, cy, cx] > 0.0
    assert abs(vy[cz, cy, cx]) < vz[cz, cy, cx]
    assert abs(vx[cz, cy, cx]) < vz[cz, cy, cx]
