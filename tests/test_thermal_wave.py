"""Physics-level checks for the periodic thermal-wave scenario.

Unlike every other scenario in this codebase, this one has an exact
closed-form solution (see `stonelab.reference.thermal_wave_analytical`), so
these tests validate against real ground truth instead of only checking
that the field looks plausible or that two implementations of the same
numerical scheme agree with each other.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from stonelab.heat import Boundary, Heat3D, Heat3DConfig, stable_dt_3d_field
from stonelab.reference import thermal_wave_analytical, thermal_wave_penetration_depth
from stonelab.scenarios import thermal_wave_assembly

ALPHA = 1.0
PERIOD = 104.0
AMPLITUDE = 15.0
AMBIENT = 20.0
# The solver requires strictly positive conductivity (no true zero/vacuum),
# so "insulated" outside the rod is approximated with a value low enough
# that the harmonic-mean face flux into it (see Heat3D.step) is negligible.
# This used to be 0.1 (matching the electronics scenario's "air"), which
# is NOT insulating at this rod's thickness -- see the comment in
# `stonelab.visualize.heat3d_volume._material_properties` for the measured
# amplitude shortfall that produced.
BACKGROUND_CONDUCTIVITY = 1e-4


def _thermal_wave_config(assembly) -> Heat3DConfig:
    conductivity = np.where(assembly.material == 1, ALPHA, BACKGROUND_CONDUCTIVITY)
    heat_capacity = np.ones_like(conductivity)
    dt = stable_dt_3d_field(
        1.0, 1.0, 1.0, conductivity=conductivity, volumetric_heat_capacity=heat_capacity,
        mask=assembly.active, safety=0.65,
    )
    return Heat3DConfig(alpha=ALPHA, dx=1.0, dy=1.0, dz=1.0, dt=dt, boundary=Boundary.INSULATED)


def _run_thermal_wave(*, size: int, cycles: float):
    assembly = thermal_wave_assembly(size, ambient_temperature=AMBIENT)
    conductivity = np.where(assembly.material == 1, ALPHA, BACKGROUND_CONDUCTIVITY)
    heat_capacity = np.ones_like(conductivity)
    config = _thermal_wave_config(assembly)
    solver = Heat3D(config)

    driven_face = assembly.cold_plate
    fixed_mask = assembly.fixed_mask
    base_fixed_temperature = assembly.fixed_temperature

    u = assembly.initial_temperature()
    steps = int(PERIOD / config.dt * cycles)
    t = 0.0
    for step in range(steps):
        t = step * config.dt
        ft = base_fixed_temperature.copy()
        ft[driven_face] = AMBIENT + AMPLITUDE * np.cos(2 * np.pi * t / PERIOD)
        u = solver.step(u, conductivity=conductivity, volumetric_heat_capacity=heat_capacity,
                         fixed_mask=fixed_mask, fixed_temperature=ft)
    # `t` is the time of the *last applied* boundary value (the driven face
    # in the returned `u` was just pinned using this `t`, not `steps*dt`).
    return u, assembly, config, t


def test_thermal_wave_penetration_depth_matches_formula() -> None:
    delta = thermal_wave_penetration_depth(ALPHA, PERIOD)
    assert delta == pytest.approx(np.sqrt(ALPHA * PERIOD / np.pi))
    assert delta > 0


def test_thermal_wave_matches_analytical_solution_within_discretization_error() -> None:
    # A finite-difference simulation with a boundary condition pinned to a
    # whole grid cell will not match the idealized point-boundary analytical
    # formula to machine precision -- but it must match the *shape* closely
    # (same decay envelope, same phase lag) with a small, bounded offset.
    size = 48
    u, assembly, config, t = _run_thermal_wave(size=size, cycles=3.0)

    center = round((size - 1) / 2)
    depths = np.arange(0, 20)
    simulated = np.array([u[z, center, center] for z in depths])
    analytical = thermal_wave_analytical(
        depths, t, ambient_temperature=AMBIENT, amplitude=AMPLITUDE, alpha=ALPHA, period=PERIOD
    )

    # The driven face itself is an exact Dirichlet pin, not an approximation.
    assert simulated[0] == pytest.approx(analytical[0], abs=1e-6)
    # Everywhere else: same shape, bounded discretization offset.
    np.testing.assert_allclose(simulated, analytical, atol=1.5)


def test_thermal_wave_decays_and_lags_with_depth() -> None:
    # The two qualitative signatures of a real thermal wave, checked
    # directly rather than only inferred from matching a formula: shallower
    # points swing through a wider range than deeper ones (decay), and a
    # peak arrives at a deeper point measurably later than at a shallower
    # one (phase lag) -- proof that something is actually propagating, not
    # just a spatially uniform oscillation.
    size = 48
    assembly = thermal_wave_assembly(size, ambient_temperature=AMBIENT)
    conductivity = np.where(assembly.material == 1, ALPHA, BACKGROUND_CONDUCTIVITY)
    heat_capacity = np.ones_like(conductivity)
    config = _thermal_wave_config(assembly)
    solver = Heat3D(config)
    driven_face = assembly.cold_plate
    fixed_mask = assembly.fixed_mask
    base_fixed_temperature = assembly.fixed_temperature
    center = round((size - 1) / 2)

    u = assembly.initial_temperature()
    steps = int(PERIOD / config.dt * 2.0)  # skip the first cycle's startup transient
    shallow_trace: list[float] = []
    deep_trace: list[float] = []
    for step in range(steps):
        t = step * config.dt
        ft = base_fixed_temperature.copy()
        ft[driven_face] = AMBIENT + AMPLITUDE * np.cos(2 * np.pi * t / PERIOD)
        u = solver.step(u, conductivity=conductivity, volumetric_heat_capacity=heat_capacity,
                         fixed_mask=fixed_mask, fixed_temperature=ft)
        shallow_trace.append(u[2, center, center])
        deep_trace.append(u[10, center, center])

    assert (max(shallow_trace) - min(shallow_trace)) > 2 * (max(deep_trace) - min(deep_trace))

    shallow_peak_step = int(np.argmax(shallow_trace))
    deep_peak_step = int(np.argmax(deep_trace[shallow_peak_step:])) + shallow_peak_step
    assert deep_peak_step > shallow_peak_step


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="PyTorch is not installed")
def test_thermal_wave_torch_backend_matches_numpy() -> None:
    from stonelab.backends.torch_heat import TorchHeat3D

    size = 32
    assembly = thermal_wave_assembly(size, ambient_temperature=AMBIENT)
    conductivity = np.where(assembly.material == 1, ALPHA, BACKGROUND_CONDUCTIVITY).astype(np.float32)
    heat_capacity = np.ones_like(conductivity)
    config = _thermal_wave_config(assembly)
    driven_face = assembly.cold_plate
    fixed_mask = assembly.fixed_mask
    base_fixed_temperature = assembly.fixed_temperature.astype(np.float32)

    u_numpy = assembly.initial_temperature(dtype=np.dtype(np.float32))
    u_torch = u_numpy.copy()
    numpy_solver = Heat3D(config)
    torch_solver = TorchHeat3D(config, device="cpu")

    steps = 60
    for step in range(steps):
        t = step * config.dt
        ft = base_fixed_temperature.copy()
        ft[driven_face] = np.float32(AMBIENT + AMPLITUDE * np.cos(2 * np.pi * t / PERIOD))
        kwargs = dict(conductivity=conductivity, volumetric_heat_capacity=heat_capacity,
                      fixed_mask=fixed_mask, fixed_temperature=ft)
        u_numpy = numpy_solver.step(u_numpy, **kwargs)
        u_torch = torch_solver.step(u_torch, **kwargs).detach().cpu().numpy()

    np.testing.assert_allclose(u_torch, u_numpy, rtol=2e-5, atol=2e-5)
