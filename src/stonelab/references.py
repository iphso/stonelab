from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from stonelab.heat import Boundary, Heat3D, Heat3DConfig, stable_dt_3d
from stonelab.scenarios import electronics_cooling_assembly, microwave_cavity_heating


@dataclass(frozen=True)
class ReferenceCase:
    name: str
    size: int
    steps: int
    sample_every: int
    ambient_temperature: float
    source_strength: float
    alpha_scale: float
    tolerance_atol: float
    tolerance_rtol: float
    #: "electronics" (abstract units, source_strength in K per time unit) or "microwave"
    #: (SI units: microwave_cavity_heating, source_strength the absorbed power in W)
    scenario: str = "electronics"


REFERENCE_CASES = [
    ReferenceCase(
        name="electronics_ambient_ramp_32",
        size=32,
        steps=96,
        sample_every=16,
        ambient_temperature=22.0,
        source_strength=10.0,
        alpha_scale=1.0,
        tolerance_atol=2e-4,
        tolerance_rtol=2e-5,
    ),
    ReferenceCase(
        name="electronics_hot_chip_48",
        size=48,
        steps=120,
        sample_every=20,
        ambient_temperature=25.0,
        source_strength=14.0,
        alpha_scale=0.85,
        tolerance_atol=3e-4,
        tolerance_rtol=3e-5,
    ),
    ReferenceCase(
        name="electronics_fast_fins_64",
        size=64,
        steps=140,
        sample_every=28,
        ambient_temperature=20.0,
        source_strength=12.0,
        alpha_scale=1.25,
        tolerance_atol=4e-4,
        tolerance_rtol=4e-5,
    ),
    ReferenceCase(
        name="microwave_ptfe_cavity_20",
        size=20,
        steps=120,
        sample_every=20,
        ambient_temperature=20.0,
        source_strength=5.0,
        alpha_scale=1.0,
        tolerance_atol=4e-4,
        tolerance_rtol=4e-5,
        scenario="microwave",
    ),
]


@dataclass(frozen=True)
class ReferenceInputs:
    """What a backend needs to reproduce a case: its config, start state and the keyword fields
    of `Heat3D.step` (shared by generation here and replication.py, so they cannot drift)."""

    config: Heat3DConfig
    initial: np.ndarray
    active: np.ndarray
    material: np.ndarray
    fields: dict[str, np.ndarray]


def reference_inputs(case: ReferenceCase, *, dtype: np.dtype) -> ReferenceInputs:
    if case.scenario == "electronics":
        config = Heat3DConfig(
            alpha=1.0,
            dx=1.0,
            dy=1.0,
            dz=1.0,
            dt=stable_dt_3d(1.0, 1.0, 1.0, 1.0, safety=0.65),
            boundary=Boundary.INSULATED,
        )
        assembly = electronics_cooling_assembly(
            case.size,
            ambient_temperature=case.ambient_temperature,
            source_strength=case.source_strength,
        )
        return ReferenceInputs(
            config=config,
            initial=assembly.initial_temperature(dtype=dtype),
            active=assembly.active,
            material=assembly.material,
            fields={
                "alpha": (assembly.alpha * case.alpha_scale).astype(dtype),
                "source": assembly.source.astype(dtype),
                "fixed_mask": assembly.fixed_mask,
                "fixed_temperature": assembly.fixed_temperature.astype(dtype),
            },
        )
    if case.scenario == "microwave":
        heating = microwave_cavity_heating(
            case.size,
            power=case.source_strength,
            ambient_temperature=case.ambient_temperature,
        )
        conductivity = heating.conductivity * case.alpha_scale
        alpha = float((conductivity / heating.volumetric_heat_capacity).max())
        config = Heat3DConfig(
            alpha=alpha,
            dx=heating.dx,
            dy=heating.dy,
            dz=heating.dz,
            dt=stable_dt_3d(alpha, heating.dx, heating.dy, heating.dz, safety=0.65),
            boundary=Boundary.INSULATED,
        )
        return ReferenceInputs(
            config=config,
            initial=heating.initial_temperature(dtype=dtype),
            active=np.ones(heating.shape, dtype=bool),
            material=np.zeros(heating.shape, dtype=np.int8),
            fields={
                "conductivity": conductivity.astype(dtype),
                "volumetric_heat_capacity": heating.volumetric_heat_capacity.astype(dtype),
                "source": heating.source.astype(dtype),
            },
        )
    raise ValueError(f"unknown reference scenario {case.scenario!r}")


def main() -> None:
    args = _parse_args()
    cases = _select_cases(args.case)
    manifest = generate_reference_suite(
        output_dir=Path(args.output_dir),
        cases=cases,
        dtype=np.dtype(args.dtype),
    )
    print(json.dumps(manifest, indent=2))


def generate_reference_suite(
    *,
    output_dir: Path,
    cases: list[ReferenceCase],
    dtype: np.dtype = np.dtype(np.float32),
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_cases = []
    for case in cases:
        result = run_reference_case(case, dtype=dtype)
        artifact = output_dir / f"{case.name}.npz"
        np.savez_compressed(
            artifact,
            temperature=result["temperature"],
            active=result["active"],
            material=result["material"],
            alpha=result["alpha"],
            source=result["source"],
            fixed_mask=result["fixed_mask"],
        )
        manifest_cases.append(
            {
                "name": case.name,
                "scenario": case.scenario,
                "artifact": artifact.name,
                "size": case.size,
                "steps": case.steps,
                "sampleEvery": case.sample_every,
                "dtype": str(dtype),
                "ambientTemperature": case.ambient_temperature,
                "sourceStrength": case.source_strength,
                "alphaScale": case.alpha_scale,
                "backend": "numpy",
                "elapsedSeconds": result["elapsed_seconds"],
                "msPerStep": result["elapsed_seconds"] * 1000 / case.steps,
                "minTemperature": result["min_temperature"],
                "maxTemperature": result["max_temperature"],
                "meanTemperature": result["mean_temperature"],
                "sumTemperature": result["sum_temperature"],
                "tolerance": {"atol": case.tolerance_atol, "rtol": case.tolerance_rtol},
            }
        )

    manifest = {
        "suite": "stonelab-thermal3d-reference-v1",
        "referenceBackend": "numpy",
        "purpose": "Replication targets for Torch, CUDA, JAX, WebGPU, and OpenFOAM-aligned backends.",
        "openfoam": {
            "availableInThisEnvironment": False,
            "referencePlane": "OpenFOAM laplacianFoam for solid thermal diffusion; chtMultiRegionFoam for later conjugate heat-transfer cases.",
        },
        "cases": manifest_cases,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def run_reference_case(case: ReferenceCase, *, dtype: np.dtype) -> dict[str, object]:
    inputs = reference_inputs(case, dtype=dtype)
    solver = Heat3D(inputs.config)
    temperature = inputs.initial

    start = perf_counter()
    for _ in range(case.steps):
        temperature = solver.step(temperature, **inputs.fields)
    elapsed = perf_counter() - start
    fields = inputs.fields
    alpha = fields["alpha"] if "alpha" in fields else (fields["conductivity"] / fields["volumetric_heat_capacity"])
    active_temperature = temperature[inputs.active]
    return {
        "temperature": temperature,
        "active": inputs.active,
        "material": inputs.material,
        "alpha": alpha,
        "source": fields["source"],
        "fixed_mask": fields.get("fixed_mask", np.zeros(inputs.active.shape, dtype=bool)),
        "elapsed_seconds": elapsed,
        "min_temperature": float(active_temperature.min()),
        "max_temperature": float(active_temperature.max()),
        "mean_temperature": float(active_temperature.mean()),
        "sum_temperature": float(active_temperature.sum()),
    }


def _select_cases(names: list[str]) -> list[ReferenceCase]:
    if not names:
        return REFERENCE_CASES
    by_name = {case.name: case for case in REFERENCE_CASES}
    missing = [name for name in names if name not in by_name]
    if missing:
        raise ValueError(f"unknown reference case(s): {', '.join(missing)}")
    return [by_name[name] for name in names]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate StoneLab thermal reference artifacts.")
    parser.add_argument("--output-dir", default="artifacts/reference_suite")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--case", action="append", default=[])
    return parser.parse_args()


if __name__ == "__main__":
    main()
