"""Validates the .heatpack export against the same ground truth
test_thermal_wave.py uses (thermal_wave_analytical), not just against the
exporter's own internal consistency -- the exported fields must actually
reproduce the real solver's trajectory when stepped, not merely look
shaped correctly."""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest

from stonelab.export_heatpack import (
    THERMAL_WAVE_ALPHA,
    THERMAL_WAVE_AMPLITUDE,
    THERMAL_WAVE_PERIOD,
    build_thermal_wave_heatpack,
    save_heatpack,
)
from stonelab.heat import Boundary, Heat3D, Heat3DConfig
from stonelab.reference import thermal_wave_analytical

AMBIENT = 20.0


def test_manifest_declares_every_field_with_matching_shape() -> None:
    package = build_thermal_wave_heatpack(size=16, ambient_temperature=AMBIENT)
    manifest = package["manifest"]
    fields = package["fields"]

    assert manifest["format"] == "stonelab-heatpack-v1"
    assert manifest["scenario"] == "thermal_wave"
    grid = manifest["grid"]
    shape = (grid["nz"], grid["ny"], grid["nx"])
    assert set(manifest["fields"]) == set(fields)
    for name, array in fields.items():
        assert array.shape == shape
        assert array.dtype == np.float32
        assert manifest["fields"][name]["shape"] == list(shape)

    # dt/penetrationDepth must be JSON-serializable plain floats, not numpy scalars.
    json.dumps(manifest)


def test_masks_are_disjoint_from_active_and_driven_is_a_subset_of_fixed() -> None:
    package = build_thermal_wave_heatpack(size=16, ambient_temperature=AMBIENT)
    fields = package["fields"]
    fixed = fields["fixedMask"] > 0.5
    driven = fields["drivenMask"] > 0.5
    active = fields["active"] > 0.5

    # Every driven cell must also be a fixed (pinned) cell.
    assert np.all(fixed[driven])
    # The driven face is a strict, non-empty subset of the active rod.
    assert np.any(driven)
    assert np.all(active[driven])
    # Every inactive (background) cell must be pinned.
    assert np.all(fixed[~active])


def test_save_heatpack_round_trips_through_the_zip(tmp_path) -> None:
    package = build_thermal_wave_heatpack(size=12, ambient_temperature=AMBIENT)
    out = save_heatpack(tmp_path / "thermal_wave.heatpack", package)

    with zipfile.ZipFile(out) as zf:
        manifest = json.loads(zf.read("manifest.json"))
        for name, array in package["fields"].items():
            raw = zf.read(f"{name}.f32.bin")
            restored = np.frombuffer(raw, dtype="<f4").reshape(array.shape)
            np.testing.assert_array_equal(restored, array)
    assert manifest == package["manifest"]


def test_exported_fields_reproduce_the_analytical_thermal_wave() -> None:
    """The real correctness check: step Heat3D using exactly the fields this
    exporter produces (not thermal_wave_assembly's own convenience
    properties) and confirm the result still matches the closed-form
    solution to the same tolerance test_thermal_wave.py already accepts."""

    size = 48
    package = build_thermal_wave_heatpack(size=size, ambient_temperature=AMBIENT)
    manifest = package["manifest"]
    fields = package["fields"]

    conductivity = fields["conductivity"].astype(np.float64)
    heat_capacity = fields["volumetricHeatCapacity"].astype(np.float64)
    fixed_mask = fields["fixedMask"] > 0.5
    driven_mask = fields["drivenMask"] > 0.5

    dt = manifest["dt"]
    config = Heat3DConfig(alpha=THERMAL_WAVE_ALPHA, dx=1.0, dy=1.0, dz=1.0, dt=dt, boundary=Boundary.INSULATED)
    solver = Heat3D(config)

    u = np.full((size, size, size), AMBIENT, dtype=np.float64)
    fixed_temperature = np.full((size, size, size), AMBIENT, dtype=np.float64)
    cycles = 3.0
    steps = int(THERMAL_WAVE_PERIOD / dt * cycles)
    t = 0.0
    for step in range(steps):
        t = step * dt
        step_fixed_temperature = fixed_temperature.copy()
        step_fixed_temperature[driven_mask] = AMBIENT + THERMAL_WAVE_AMPLITUDE * np.cos(2 * np.pi * t / THERMAL_WAVE_PERIOD)
        u = solver.step(
            u,
            conductivity=conductivity,
            volumetric_heat_capacity=heat_capacity,
            fixed_mask=fixed_mask,
            fixed_temperature=step_fixed_temperature,
        )

    center = round((size - 1) / 2)
    depths = np.arange(0, 20)
    simulated = np.array([u[z, center, center] for z in depths])
    analytical = thermal_wave_analytical(
        depths, t, ambient_temperature=AMBIENT, amplitude=THERMAL_WAVE_AMPLITUDE, alpha=THERMAL_WAVE_ALPHA, period=THERMAL_WAVE_PERIOD
    )

    assert simulated[0] == pytest.approx(analytical[0], abs=1e-6)
    np.testing.assert_allclose(simulated, analytical, atol=1.5)


def test_microwave_heatpack_steps_to_exactly_the_absorbed_power(tmp_path) -> None:
    """The EM-heated pack, stepped with the fields as exported (float32), stores
    absorbedPower * t -- the closed-form check the browser readout uses -- and round-trips
    through the zip with its `source` field."""
    from stonelab.export_heatpack import build_microwave_heating_heatpack

    package = build_microwave_heating_heatpack(size=10, power=5.0, ambient_temperature=AMBIENT)
    manifest, fields = package["manifest"], package["fields"]
    assert manifest["format"] == "stonelab-heatpack-v1"
    assert manifest["reference"]["kind"] == "absorbed_power"
    assert set(manifest["fields"]) == set(fields) and "source" in fields
    grid = manifest["grid"]
    assert fields["source"].shape == (grid["nz"], grid["ny"], grid["nx"])
    assert not fields["fixedMask"].any() and not fields["drivenMask"].any()
    # the EM materials behind the source, for the browser's live FDTD
    assert np.all(fields["permittivity"] == np.float32(2.1)) and np.all(fields["lossTangent"] == np.float32(1e-3))
    assert manifest["reference"]["frequency"] == pytest.approx(2.39951e9 / 2.1**0.5, rel=1e-5)
    json.dumps(manifest)

    k = fields["conductivity"].astype(np.float64)
    c = fields["volumetricHeatCapacity"].astype(np.float64)
    source = fields["source"].astype(np.float64)
    dt = manifest["dt"]
    sim = Heat3D(Heat3DConfig(alpha=float((k / c).max()), dx=grid["dx"], dy=grid["dy"], dz=grid["dz"], dt=dt,
                              boundary=Boundary.INSULATED))
    temperature = np.full(source.shape, AMBIENT)
    steps = 50
    for _ in range(steps):
        temperature = sim.step(temperature, conductivity=k, volumetric_heat_capacity=c, source=source)
    ref = manifest["reference"]
    heat = float(np.sum((temperature - AMBIENT) * c) * ref["cellVolume"])
    # exact for the exported (float32-rounded) source: its own total power, within float32 of 5 W
    exported_power = float(np.sum(source * c) * ref["cellVolume"])
    assert heat == pytest.approx(exported_power * steps * dt, rel=1e-9)
    assert exported_power == pytest.approx(ref["absorbedPower"], rel=1e-6)

    path = save_heatpack(tmp_path / "microwave.heatpack", package)
    with zipfile.ZipFile(path) as zf:
        stored = np.frombuffer(zf.read("source.f32.bin"), dtype="<f4").reshape(source.shape)
        assert json.loads(zf.read("manifest.json"))["scenario"] == "microwave_heating"
    assert np.array_equal(stored, fields["source"])


def test_a_solver_mode_in_a_partly_filled_cavity_heats_only_the_dielectric(tmp_path) -> None:
    """scenarios.field_heating with air around a lossy block (any solver's mode: here a synthetic
    field): the air is inactive, every watt lands in the block, a conductivity becomes a loss
    tangent at the mode frequency, and the pack conserves heat with the air pinned."""
    import math

    from stonelab.em import (
        EPS0,
        Box,
        Domain,
        Eigenmodes,
        Material,
        Mode,
        Problem,
        Resolution,
        SampledField,
        SampleGrid,
        Solid,
    )
    from stonelab.export_heatpack import build_microwave_heating_heatpack
    from stonelab.scenarios import THERMAL_PROPERTIES, field_heating

    box = Box((0, 0, 0), (0.02, 0.012, 0.016))
    sigma = 2 * math.pi * 3e9 * EPS0 * 9.8 * 2e-4
    alumina = Material("alumina", permittivity=9.8, conductivity=sigma)
    grid = SampleGrid.covering(box, (8, 6, 10))
    problem = Problem("block", Domain(box), Eigenmodes(1e9, 5e9, n_modes=1, sample=grid), Resolution(2e-3, 2e-3),
                      solids=(Solid(Box((0, 0, 0), (0.008, 0.006, 0.008)), alumina),))
    _, _, X = grid.mesh()
    e = np.zeros((3, *grid.shape), dtype=complex)
    e[1] = np.sin(np.pi * X / 0.02)
    mode = Mode(2e9, 3000.0, SampledField(grid, e))

    heating = field_heating(problem, mode, power=7.0)
    block = heating.active_mask
    assert block.sum() == 4 * 3 * 4  # the 8 x 6 x 8 mm block at 2 mm
    assert np.all(heating.source[~block] == 0)
    assert float(np.sum(heating.source * heating.volumetric_heat_capacity) * heating.cell_volume) == pytest.approx(7.0, rel=1e-12)
    assert np.all(heating.conductivity[block] == THERMAL_PROPERTIES["alumina"][0])
    assert heating.loss_tangent[block][0] == pytest.approx(2e-4 * 3e9 / 2e9, rel=1e-12)
    assert np.all(heating.loss_tangent[~block] == 0)

    package = build_microwave_heating_heatpack(heating=heating)
    f = package["fields"]
    assert np.array_equal(f["active"] > 0.5, block) and np.array_equal(f["fixedMask"] > 0.5, ~block)
    grid_m = package["manifest"]["grid"]
    k = f["conductivity"].astype(np.float64)
    c = f["volumetricHeatCapacity"].astype(np.float64)
    source = f["source"].astype(np.float64)
    dt = package["manifest"]["dt"]
    sim = Heat3D(Heat3DConfig(alpha=float((k / c)[block].max()), dx=grid_m["dx"], dy=grid_m["dy"], dz=grid_m["dz"], dt=dt, boundary=Boundary.INSULATED))
    temperature = np.full(source.shape, AMBIENT)
    for _ in range(40):
        temperature = sim.step(temperature, conductivity=k, volumetric_heat_capacity=c, source=source,
                               fixed_mask=~block, fixed_temperature=np.full(source.shape, AMBIENT))
    heat = float(np.sum((temperature - AMBIENT) * c) * package["manifest"]["reference"]["cellVolume"])
    assert heat == pytest.approx(float(np.sum(source * c)) * package["manifest"]["reference"]["cellVolume"] * 40 * dt, rel=1e-6)
