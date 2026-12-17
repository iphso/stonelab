import pytest

from stonelab import Heat3DConfig
from stonelab.visualize.heat3d_volume import (
    _resolve_scenario_config,
)
from stonelab.visualize.heat3d_volume import (
    build_demo_payload as build_volume_demo_payload,
)
from stonelab.visualize.heat3d_volume import (
    render_html as render_volume_html,
)


def test_heat3d_volume_payload_contains_voxel_geometry() -> None:
    payload = build_volume_demo_payload(
        size=16,
        steps=2,
        sample_every=1,
        config=Heat3DConfig(alpha=1.0, dx=1.0, dy=1.0, dz=1.0, dt=0.08),
    )
    frame = payload["frames"][-1]

    assert payload["features"]["actual3dWebgl"] is True
    assert payload["features"]["nontrivialGeometry"] is True
    assert payload["geometry"]["activeVoxels"] > 0
    assert payload["config"]["ambientTemperature"] == 22.0
    assert payload["frames"][0]["minTemperature"] == 22.0
    assert payload["frames"][0]["maxTemperature"] == 22.0
    assert payload["display"]["maxTemperature"] >= payload["display"]["minTemperature"]
    assert payload["display"]["maxAbsoluteError"] == 0.0
    assert len(payload["geometry"]["positions"]) == payload["geometry"]["activeVoxels"]
    assert len(frame["optimized"]) == payload["geometry"]["activeVoxels"]
    assert frame["maxAbsoluteError"] == 0.0


def test_heat3d_volume_html_embeds_webgl_controls() -> None:
    payload = build_volume_demo_payload(
        size=16,
        steps=1,
        sample_every=1,
        config=Heat3DConfig(alpha=1.0, dx=1.0, dy=1.0, dz=1.0, dt=0.08),
    )

    html = render_volume_html(payload)

    # The page title/heading must reflect the actual scenario, not a
    # generic placeholder shared by every generated file.
    assert "StoneLab 3D Electronics Cooling" in html
    assert html.count("<title>StoneLab 3D Electronics Cooling</title>") == 1
    assert "webgl2" in html
    assert "Opacity Floor" in html
    assert "Structure Opacity" in html
    assert "heated chip" in html


def test_thermal_wave_penetrates_and_decays_into_the_rod() -> None:
    # No advection, no volumetric source, no multi-arc geometry -- a single
    # oscillating boundary temperature and pure conduction. This has an
    # exact analytical solution (see tests/test_thermal_wave.py for the
    # quantitative comparison); this test covers the payload/HTML plumbing
    # specifically.
    config = _resolve_scenario_config(
        scenario="thermal_wave", size=32, alpha=1.0, dt=None,
        ambient_temperature=20.0, source_strength=0.0,
    )
    payload = build_volume_demo_payload(
        size=32,
        steps=600,  # long enough to cover more than half of a 104-time-unit period
        sample_every=60,
        scenario="thermal_wave",
        config=config,
        ambient_temperature=20.0,
        source_strength=0.0,
    )

    assert payload["config"]["scenario"] == "thermal_wave"
    assert payload["config"]["sourceSchedule"] == "oscillating boundary temperature"
    assert payload["config"]["transport"] == "none (pure conduction)"
    assert payload["features"]["scenarioDescription"].startswith("insulated rod")
    assert payload["features"]["advectiveFluidTransport"] is False
    assert payload["geometry"]["activeVoxels"] > 0
    # The rod is a single uniform material -- no multi-material story here.
    assert set(payload["geometry"]["materials"]) == {1}
    # The oscillating boundary must actually make the field swing both above
    # and below ambient across the recorded frames, not just rise.
    maxima = [frame["maxTemperature"] for frame in payload["frames"]]
    minima = [frame["minTemperature"] for frame in payload["frames"]]
    assert max(maxima) > payload["config"]["ambientTemperature"] + 5.0
    assert min(minima) < payload["config"]["ambientTemperature"] - 5.0


def test_convection_scenario_produces_valid_payload() -> None:
    # Real dynamics (the critical-Rayleigh-number bifurcation, sustained
    # growth into saturated convection) are validated quantitatively in
    # tests/test_convection.py against real physics; this just confirms
    # the payload/HTML plumbing wires the scenario up, the same scope
    # test_thermal_wave_penetrates_and_decays_into_the_rod has above.
    config = _resolve_scenario_config(
        scenario="convection", size=16, alpha=1.0, dt=None,
        ambient_temperature=20.0, source_strength=0.0,
    )
    payload = build_volume_demo_payload(
        size=16, steps=10, sample_every=5, scenario="convection",
        config=config, ambient_temperature=20.0, source_strength=0.0,
    )

    assert payload["config"]["scenario"] == "convection"
    assert payload["config"]["sourceSchedule"] == "fixed hot floor / cold ceiling"
    assert "buoyancy" in payload["config"]["transport"].lower()
    assert payload["features"]["scenarioDescription"].startswith("hot floor")
    # Fluid, hot plate, cold plate -- a real multi-material story again.
    assert set(payload["geometry"]["materials"]) == {1, 2, 3}
    assert payload["display"]["maxTemperature"] == 40.0
    assert payload["display"]["minTemperature"] == 0.0


def test_convection_rejects_torch_backend() -> None:
    # The coupled flow solver has no torch/GPU implementation yet.
    config = _resolve_scenario_config(
        scenario="convection", size=16, alpha=1.0, dt=None,
        ambient_temperature=20.0, source_strength=0.0,
    )
    with pytest.raises(ValueError, match="torch backend"):
        build_volume_demo_payload(
            size=16, steps=1, sample_every=1, scenario="convection",
            config=config, backend="torch",
        )


def test_thermal_stress_scenario_produces_valid_payload() -> None:
    # Real dynamics (matching the fully-constrained-stress exact formula,
    # the free-surface-boundary scope limitation) are validated in
    # tests/test_elastic.py; this covers the payload/HTML plumbing only.
    config = _resolve_scenario_config(
        scenario="thermal_stress", size=16, alpha=1.0, dt=None,
        ambient_temperature=20.0, source_strength=0.0,
    )
    payload = build_volume_demo_payload(
        size=16, steps=10, sample_every=5, scenario="thermal_stress",
        config=config, ambient_temperature=20.0,
    )

    assert payload["config"]["scenario"] == "thermal_stress"
    assert payload["config"]["ambientTemperature"] == 0.0  # rest value for von Mises stress, not the bar's thermal ambient
    assert "thermoelasticity" in payload["config"]["thermalModel"]
    assert payload["features"]["scenarioDescription"].startswith("bar clamped at its base")
    assert payload["geometry"]["activeVoxels"] > 0
    assert set(payload["geometry"]["materials"]) == {1}
    # Stress starts at zero (undeformed) and grows as the bar bends.
    assert payload["frames"][0]["maxTemperature"] == 0.0
    assert payload["frames"][-1]["maxTemperature"] > 0.0


def test_thermal_stress_rejects_torch_backend() -> None:
    # The elastic solver has no torch/GPU implementation yet.
    config = _resolve_scenario_config(
        scenario="thermal_stress", size=16, alpha=1.0, dt=None,
        ambient_temperature=20.0, source_strength=0.0,
    )
    with pytest.raises(ValueError, match="torch backend"):
        build_volume_demo_payload(
            size=16, steps=1, sample_every=1, scenario="thermal_stress",
            config=config, backend="torch",
        )


def test_thermal_wave_rejects_unknown_scenario() -> None:
    with pytest.raises(ValueError, match="scenario must be"):
        build_volume_demo_payload(
            size=16,
            steps=1,
            sample_every=1,
            scenario="not_a_real_scenario",
            config=Heat3DConfig(alpha=1.0, dx=1.0, dy=1.0, dz=1.0, dt=0.08),
        )
