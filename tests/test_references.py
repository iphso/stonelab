import importlib.util
import json

import numpy as np
import pytest

from stonelab.references import ReferenceCase, generate_reference_suite
from stonelab.replication import run_replication_suite


def test_generate_reference_suite_writes_manifest_and_artifacts(tmp_path) -> None:
    case = ReferenceCase(
        name="tiny_reference",
        size=16,
        steps=3,
        sample_every=1,
        ambient_temperature=22.0,
        source_strength=6.0,
        alpha_scale=1.0,
        tolerance_atol=1e-4,
        tolerance_rtol=1e-5,
    )

    manifest = generate_reference_suite(output_dir=tmp_path, cases=[case])

    artifact = tmp_path / "tiny_reference.npz"
    assert artifact.exists()
    assert (tmp_path / "manifest.json").exists()
    assert manifest["suite"] == "stonelab-thermal3d-reference-v1"
    assert manifest["openfoam"]["availableInThisEnvironment"] is False
    assert manifest["cases"][0]["name"] == "tiny_reference"
    assert manifest["cases"][0]["maxTemperature"] > case.ambient_temperature

    loaded_manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    data = np.load(tmp_path / loaded_manifest["cases"][0]["artifact"])
    assert data["temperature"].shape == (16, 16, 16)
    assert data["active"].sum() > 0


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="PyTorch is not installed")
def test_torch_replication_matches_generated_reference(tmp_path) -> None:
    case = ReferenceCase(
        name="tiny_reference",
        size=16,
        steps=4,
        sample_every=1,
        ambient_temperature=22.0,
        source_strength=6.0,
        alpha_scale=1.0,
        tolerance_atol=1e-4,
        tolerance_rtol=1e-5,
    )

    generate_reference_suite(output_dir=tmp_path, cases=[case])
    result = run_replication_suite(
        reference_dir=tmp_path,
        backend="torch",
        device="cpu",
        case_catalog=[case],
    )

    assert result["results"][0]["passed"] is True
    assert result["results"][0]["maxAbsoluteError"] < case.tolerance_atol


MICROWAVE = ReferenceCase(
    name="tiny_microwave",
    size=10,
    steps=6,
    sample_every=1,
    ambient_temperature=20.0,
    source_strength=5.0,
    alpha_scale=1.0,
    tolerance_atol=1e-4,
    tolerance_rtol=1e-5,
    scenario="microwave",
)


def test_microwave_reference_stores_exactly_the_absorbed_power() -> None:
    """The EM-heated case: insulated and conservative, so the heat stored after n steps is the
    absorbed power times n dt, wherever the TE101 loss pattern put it."""
    from stonelab.references import reference_inputs, run_reference_case

    result = run_reference_case(MICROWAVE, dtype=np.dtype(np.float64))
    inputs = reference_inputs(MICROWAVE, dtype=np.dtype(np.float64))
    c = inputs.config
    heat = np.sum((result["temperature"] - 20.0) * inputs.fields["volumetric_heat_capacity"]) * c.dx * c.dy * c.dz
    assert heat == pytest.approx(5.0 * MICROWAVE.steps * c.dt, rel=1e-9)
    # TE101: strongest at the x-z centre, nothing absorbed at the x walls
    assert result["source"][:, :, 0].max() < result["source"].max() / 10


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="PyTorch is not installed")
def test_torch_replicates_the_microwave_reference(tmp_path) -> None:
    generate_reference_suite(output_dir=tmp_path, cases=[MICROWAVE])
    result = run_replication_suite(reference_dir=tmp_path, backend="torch", device="cpu", case_catalog=[MICROWAVE])
    assert result["results"][0]["passed"]
