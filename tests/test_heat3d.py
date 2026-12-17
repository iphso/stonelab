import numpy as np
import pytest
import importlib.util

from stonelab import (
    Boundary,
    Heat3D,
    Heat3DBoundary,
    Heat3DConfig,
    heat3d_diagnostics,
    material_energy_diagnostics,
    stable_dt_3d,
    stable_dt_3d_field,
    stable_dt_3d_transport,
)
from stonelab.reference import heat3d_reference_step


def test_stable_dt_3d_for_cube_cells() -> None:
    assert stable_dt_3d(alpha=1.0, dx=1.0, dy=1.0, dz=1.0) == pytest.approx(1 / 6)


def test_stable_dt_3d_transport_includes_advection_rate() -> None:
    assert stable_dt_3d_transport(
        alpha=1.0, dx=1.0, dy=1.0, dz=1.0, velocity=(2.0, 0.0, 0.0)
    ) == pytest.approx(1 / 8)


def test_heat3d_rejects_unstable_time_step() -> None:
    with pytest.raises(ValueError, match="unstable"):
        Heat3DConfig(alpha=1.0, dx=1.0, dy=1.0, dz=1.0, dt=0.168)


def test_heat3d_insulated_boundary_conserves_total_heat_without_source() -> None:
    u = np.zeros((7, 7, 7), dtype=np.float64)
    u[3, 3, 3] = 100.0
    sim = Heat3D(Heat3DConfig(alpha=1.0, dx=1.0, dy=1.0, dz=1.0, dt=0.12))

    out = sim.run(u, steps=8)

    assert out.sum() == pytest.approx(u.sum())
    assert out[3, 3, 3] < u[3, 3, 3]
    assert out[3, 3, 2] > 0


def test_heat3d_matches_scalar_reference_with_material_source_and_pins() -> None:
    rng = np.random.default_rng(7)
    u = rng.normal(size=(5, 6, 7)).astype(np.float64)
    alpha = np.full_like(u, 0.6)
    alpha[:, :, 3:] = 0.25
    source = np.zeros_like(u)
    source[2, 2:4, 2:5] = 1.5
    fixed_mask = np.zeros_like(u, dtype=bool)
    fixed_mask[0, :, :] = True
    fixed_temperature = np.full_like(u, 12.0)
    config = Heat3DConfig(alpha=1.0, dx=1.1, dy=0.9, dz=1.2, dt=0.08)

    optimized = Heat3D(config).step(
        u,
        alpha=alpha,
        source=source,
        fixed_mask=fixed_mask,
        fixed_temperature=fixed_temperature,
    )
    reference = heat3d_reference_step(
        u,
        config,
        alpha=alpha,
        source=source,
        fixed_mask=fixed_mask,
        fixed_temperature=fixed_temperature,
    )

    np.testing.assert_allclose(optimized, reference, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(optimized[fixed_mask], 12.0)


def test_heat3d_fixed_boundary_keeps_domain_faces() -> None:
    u = np.zeros((5, 5, 5), dtype=np.float32)
    u[0, :, :] = 10
    u[-1, :, :] = 20
    u[:, 0, :] = 30
    u[:, -1, :] = 40
    u[:, :, 0] = 50
    u[:, :, -1] = 60
    config = Heat3DConfig(
        alpha=1.0,
        dx=1.0,
        dy=1.0,
        dz=1.0,
        dt=0.1,
        boundary=Boundary.FIXED,
    )

    out = Heat3D(config).step(u)

    np.testing.assert_allclose(out[0, :, :], u[0, :, :])
    np.testing.assert_allclose(out[-1, :, :], u[-1, :, :])
    np.testing.assert_allclose(out[:, 0, :], u[:, 0, :])
    np.testing.assert_allclose(out[:, -1, :], u[:, -1, :])
    np.testing.assert_allclose(out[:, :, 0], u[:, :, 0])
    np.testing.assert_allclose(out[:, :, -1], u[:, :, -1])


def test_heat3d_supports_independent_fixed_temperature_faces() -> None:
    u = np.zeros((5, 5, 5), dtype=np.float64)
    boundary = Heat3DBoundary(z_min=Boundary.FIXED, fixed_temperature=100.0)
    config = Heat3DConfig(alpha=1.0, dx=1.0, dy=1.0, dz=1.0, dt=0.05, boundary=boundary)

    out = Heat3D(config).step(u)

    assert np.all(out[0, :, :] == 100.0)
    assert out[1, 2, 2] > 0.0
    assert np.all(out[-1, :, :] == 0.0)


def test_heat3d_diagnostics_reports_energy_and_fixed_face_flux() -> None:
    u = np.full((4, 4, 4), 50.0, dtype=np.float64)
    boundary = Heat3DBoundary(z_min=Boundary.FIXED, fixed_temperature=20.0)
    diagnostics = heat3d_diagnostics(
        u,
        dx=1.0,
        dy=1.0,
        dz=1.0,
        boundary=boundary,
        conductivity=np.full_like(u, 2.0),
        volumetric_heat_capacity=np.full_like(u, 3.0),
        reference_temperature=20.0,
    )

    assert diagnostics["thermalEnergy"] == pytest.approx(30.0 * 3.0 * u.size)
    assert diagnostics["boundaryHeatFlux"]["z_min"] == pytest.approx(2.0 * 30.0 / 0.5 * 16.0)


def test_heat3d_advective_inlet_moves_heat_through_fluid() -> None:
    u = np.zeros((8, 5, 5), dtype=np.float64)
    fluid = np.ones_like(u, dtype=bool)
    config = Heat3DConfig(alpha=0.01, dx=1.0, dy=1.0, dz=1.0, dt=0.05)
    sim = Heat3D(config)

    out = sim.run(
        u,
        steps=3,
        advection_velocity=(1.0, 0.0, 0.0),
        fluid_mask=fluid,
        inlet_temperature=100.0,
    )

    assert out[0, 2, 2] > 0.0
    assert out[1, 2, 2] > 0.0
    assert out[1, 2, 2] < out[0, 2, 2]
    assert np.all(out >= 0.0)


def test_heat3d_negative_velocity_advects_toward_decreasing_index() -> None:
    # Regression test for a sign bug where the upwind advection flux was
    # scaled by the *signed* velocity instead of its magnitude -- the
    # correct neighbor was still selected as "upstream", but for negative
    # velocity the final term came out with the opposite sign, silently
    # turning the scheme into unconditionally-unstable downwind
    # differencing. Every advection scenario before this one used a
    # strictly non-negative velocity field, so `-v == -abs(v)` always held
    # and the bug was never exercised. (`inlet_temperature` only supports
    # inflow at the low-index face for positive velocity, so this checks
    # direction via an initial hot region instead of an inlet.)
    u = np.full((8, 5, 5), 20.0, dtype=np.float64)
    u[5, 2, 2] = 100.0
    fluid = np.ones_like(u, dtype=bool)
    config = Heat3DConfig(alpha=0.01, dx=1.0, dy=1.0, dz=1.0, dt=0.05)
    sim = Heat3D(config)

    out = sim.run(u, steps=3, advection_velocity=(-1.0, 0.0, 0.0), fluid_mask=fluid)

    # Negative z-velocity carries heat toward decreasing index: the cell
    # behind the source (index 4) should warm noticeably more than the one
    # ahead (index 6) -- both see a little plain diffusion, but only index
    # 4 is also downstream of the advective flow.
    assert out[4, 2, 2] > 20.0
    assert out[4, 2, 2] > out[6, 2, 2]
    assert out.min() >= 20.0 - 1e-9
    assert out.max() <= 100.0 + 1e-9


def test_heat3d_rotational_advection_stays_bounded() -> None:
    # Regression test for the same downwind-differencing sign bug, this
    # time via a genuinely bidirectional velocity field (a rigid-body
    # rotation, where each Cartesian velocity component is negative over
    # half the domain). Before the fix this diverged to values around
    # 1e14 within 200 steps, from a completely stable-looking starting
    # configuration -- smaller steps or a lower rotation rate only delayed
    # the blow-up, since it was a correctness bug, not a CFL violation.
    # A correct upwind scheme obeys the maximum principle: with no source
    # term, no value should ever leave the range spanned by the initial
    # condition.
    size = 16
    z, y, x = np.indices((size, size, size))
    center = (size - 1) / 2
    omega = 0.15
    velocity_x = -omega * (y - center)
    velocity_y = omega * (x - center)
    velocity_z = np.zeros_like(velocity_x)
    fluid = np.ones((size, size, size), dtype=bool)

    alpha = 0.05
    config = Heat3DConfig(alpha=alpha, dx=1.0, dy=1.0, dz=1.0, dt=0.05)
    sim = Heat3D(config)

    u = np.full((size, size, size), 20.0)
    u[6:10, 4:8, 6:10] = 120.0

    out = sim.run(
        u,
        steps=400,
        alpha=np.full_like(u, alpha),
        advection_velocity=(velocity_z, velocity_y, velocity_x),
        fluid_mask=fluid,
    )

    assert out.min() >= 20.0 - 1e-6
    assert out.max() <= 120.0 + 1e-6


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="PyTorch is not installed")
def test_torch_negative_velocity_matches_numpy() -> None:
    from stonelab.backends.torch_heat import TorchHeat3D

    u = np.full((8, 5, 5), 20.0, dtype=np.float32)
    u[5, 2, 2] = 100.0
    fluid = np.ones_like(u, dtype=bool)
    config = Heat3DConfig(alpha=0.01, dx=1.0, dy=1.0, dz=1.0, dt=0.05)
    kwargs = {"advection_velocity": (-1.0, 0.0, 0.0), "fluid_mask": fluid}

    expected = Heat3D(config).run(u, steps=3, **kwargs)
    actual = TorchHeat3D(config, device="cpu").run_numpy(u, steps=3, **kwargs)

    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
    assert actual[4, 2, 2] > 20.0


def test_conductivity_capacity_transport_matches_uniform_diffusivity() -> None:
    rng = np.random.default_rng(19)
    u = rng.normal(size=(6, 7, 8)).astype(np.float64)
    config = Heat3DConfig(alpha=0.7, dx=1.1, dy=0.9, dz=1.2, dt=0.08)
    alpha = np.full_like(u, 0.7)
    conductivity = np.full_like(u, 2.1)
    capacity = np.full_like(u, 3.0)

    diffusivity = Heat3D(config).step(u, alpha=alpha)
    physical = Heat3D(config).step(
        u,
        conductivity=conductivity,
        volumetric_heat_capacity=capacity,
    )

    np.testing.assert_allclose(physical, diffusivity, rtol=1e-12, atol=1e-12)


def test_stable_dt_3d_field_is_governed_by_the_fastest_material() -> None:
    conductivity = np.array([[[1.0, 1.0], [1.0, 8.0]], [[1.0, 1.0], [1.0, 1.0]]])
    capacity = np.full_like(conductivity, 2.5)
    # Diffusivity is 1.0/2.5=0.4 everywhere except one cell at 8.0/2.5=3.2.
    # A uniform-alpha check using the mean or the common-case value would
    # pick a dt that is unstable for that one fast cell.
    limit = stable_dt_3d_field(1.0, 1.0, 1.0, conductivity=conductivity, volumetric_heat_capacity=capacity)

    assert limit == pytest.approx(stable_dt_3d(3.2, 1.0, 1.0, 1.0))


def test_stable_dt_3d_field_mask_excludes_inert_background_cells() -> None:
    conductivity = np.array([[[1.0, 1.0], [1.0, 8.0]], [[1.0, 1.0], [1.0, 1.0]]])
    capacity = np.full_like(conductivity, 2.5)
    mask = np.ones_like(conductivity, dtype=bool)
    mask[0, 1, 1] = False  # exclude the one fast cell

    limit = stable_dt_3d_field(
        1.0, 1.0, 1.0, conductivity=conductivity, volumetric_heat_capacity=capacity, mask=mask
    )

    assert limit == pytest.approx(stable_dt_3d(0.4, 1.0, 1.0, 1.0))


def test_stable_dt_3d_field_accepts_a_plain_alpha_field() -> None:
    alpha = np.full((3, 3, 3), 0.5)
    alpha[1, 1, 1] = 2.0

    limit = stable_dt_3d_field(1.0, 1.0, 1.0, alpha=alpha)

    assert limit == pytest.approx(stable_dt_3d(2.0, 1.0, 1.0, 1.0))


def test_stable_dt_3d_field_rejects_alpha_and_conductivity_together() -> None:
    field = np.ones((3, 3, 3))
    with pytest.raises(ValueError, match="not both"):
        stable_dt_3d_field(1.0, 1.0, 1.0, alpha=field, conductivity=field, volumetric_heat_capacity=field)


def test_stable_dt_3d_field_requires_conductivity_and_capacity_together() -> None:
    field = np.ones((3, 3, 3))
    with pytest.raises(ValueError, match="together"):
        stable_dt_3d_field(1.0, 1.0, 1.0, conductivity=field)


def test_material_energy_diagnostics_reports_per_material_breakdown() -> None:
    material = np.zeros((3, 3, 3), dtype=np.int8)
    material[0, 0, 0] = 1
    material[2, 2, 2] = 2
    # material id 0 marks inactive background cells and must be excluded.
    temperature = np.full((3, 3, 3), 20.0)
    temperature[0, 0, 0] = 40.0
    temperature[2, 2, 2] = 30.0
    capacity = np.full((3, 3, 3), 2.0)

    diagnostics = material_energy_diagnostics(
        temperature,
        material,
        volumetric_heat_capacity=capacity,
        reference_temperature=20.0,
        material_names={1: "hub", 2: "blades"},
    )

    assert set(diagnostics) == {"hub", "blades"}
    assert diagnostics["hub"]["cellCount"] == 1
    assert diagnostics["hub"]["maxTemperature"] == pytest.approx(40.0)
    assert diagnostics["hub"]["thermalEnergy"] == pytest.approx(2.0 * (40.0 - 20.0))
    assert diagnostics["blades"]["thermalEnergy"] == pytest.approx(2.0 * (30.0 - 20.0))


def test_material_energy_diagnostics_falls_back_to_generic_labels() -> None:
    material = np.zeros((3, 3, 3), dtype=np.int8)
    material[0, 0, 0] = 5
    temperature = np.full((3, 3, 3), 20.0)

    diagnostics = material_energy_diagnostics(temperature, material)

    assert "material_5" in diagnostics


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="PyTorch is not installed")
def test_torch_conservative_transport_matches_numpy() -> None:
    from stonelab.backends.torch_heat import TorchHeat3D

    rng = np.random.default_rng(23)
    u = rng.normal(size=(6, 7, 8)).astype(np.float32)
    conductivity = rng.uniform(0.2, 4.0, size=u.shape).astype(np.float32)
    capacity = rng.uniform(0.8, 3.0, size=u.shape).astype(np.float32)
    config = Heat3DConfig(alpha=1.0, dx=1.1, dy=0.9, dz=1.2, dt=0.05)

    expected = Heat3D(config).step(
        u,
        conductivity=conductivity,
        volumetric_heat_capacity=capacity,
    )
    actual = TorchHeat3D(config, device="cpu").run_numpy(
        u,
        steps=1,
        conductivity=conductivity,
        volumetric_heat_capacity=capacity,
    )

    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="PyTorch is not installed")
def test_torch_surface_heat_loss_matches_numpy() -> None:
    from stonelab.backends.torch_heat import TorchHeat3D

    u = np.full((7, 7, 7), 120.0, dtype=np.float32)
    conductivity = np.full_like(u, 2.0)
    capacity = np.full_like(u, 4.0)
    config = Heat3DConfig(alpha=1.0, dx=1.0, dy=1.0, dz=1.0, dt=0.01)
    kwargs = {
        "conductivity": conductivity,
        "volumetric_heat_capacity": capacity,
        "convection_coefficient": 3.0,
        "ambient_temperature": 20.0,
        "emissivity": 0.8,
    }

    expected = Heat3D(config).step(u, **kwargs)
    actual = TorchHeat3D(config, device="cpu").run_numpy(u, 1, **kwargs)

    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
    assert actual[0, 3, 3] < u[0, 3, 3]
    assert actual[3, 3, 3] == pytest.approx(u[3, 3, 3])


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="PyTorch is not installed")
def test_torch_advective_inlet_matches_numpy() -> None:
    from stonelab.backends.torch_heat import TorchHeat3D

    u = np.zeros((8, 5, 5), dtype=np.float32)
    fluid = np.ones_like(u, dtype=bool)
    config = Heat3DConfig(alpha=0.01, dx=1.0, dy=1.0, dz=1.0, dt=0.05)
    kwargs = {
        "advection_velocity": (1.0, 0.0, 0.0),
        "fluid_mask": fluid,
        "inlet_temperature": 100.0,
    }

    expected = Heat3D(config).run(u, steps=3, **kwargs)
    actual = TorchHeat3D(config, device="cpu").run_numpy(u, steps=3, **kwargs)

    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
