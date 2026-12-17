from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from stonelab.references import ReferenceCase, REFERENCE_CASES, reference_inputs


def main() -> None:
    args = _parse_args()
    results = run_replication_suite(
        reference_dir=Path(args.reference_dir),
        backend=args.backend,
        device=args.device,
    )
    print(json.dumps(results, indent=2))


def run_replication_suite(
    *,
    reference_dir: Path,
    backend: str = "torch",
    device: str = "auto",
    case_catalog: list[ReferenceCase] | None = None,
) -> dict[str, object]:
    manifest = json.loads((reference_dir / "manifest.json").read_text(encoding="utf-8"))
    case_by_name = {case.name: case for case in (case_catalog or REFERENCE_CASES)}
    results = []
    for entry in manifest["cases"]:
        case = case_by_name[entry["name"]]
        artifact = np.load(reference_dir / entry["artifact"])
        expected = artifact["temperature"]
        actual, elapsed, resolved_device = _run_backend(case, expected.dtype, backend=backend, device=device)
        diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
        active = artifact["active"]
        max_error = float(diff[active].max())
        mean_error = float(diff[active].mean())
        tolerance = entry["tolerance"]
        passed = bool(np.allclose(actual[active], expected[active], atol=tolerance["atol"], rtol=tolerance["rtol"]))
        results.append(
            {
                "name": case.name,
                "backend": backend,
                "device": resolved_device,
                "passed": passed,
                "elapsedSeconds": elapsed,
                "msPerStep": elapsed * 1000 / case.steps,
                "maxAbsoluteError": max_error,
                "meanAbsoluteError": mean_error,
                "tolerance": tolerance,
            }
        )
    return {"suite": manifest["suite"], "backend": backend, "results": results}


def _run_backend(
    case: ReferenceCase,
    dtype: np.dtype,
    *,
    backend: str,
    device: str,
) -> tuple[np.ndarray, float, str]:
    inputs = reference_inputs(case, dtype=dtype)

    if backend == "torch":
        from stonelab.backends.torch_heat import TorchHeat3D

        solver = TorchHeat3D(inputs.config, device=device)
        start = perf_counter()
        actual = solver.run_numpy(inputs.initial, steps=case.steps, **inputs.fields)
        elapsed = perf_counter() - start
        return actual, elapsed, solver.device

    raise ValueError("backend must be torch")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run backend replication checks against reference artifacts.")
    parser.add_argument("--reference-dir", default="artifacts/reference_suite")
    parser.add_argument("--backend", choices=["torch"], default="torch")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


if __name__ == "__main__":
    main()
