from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from stonelab.heat import Boundary, Heat3D, Heat3DConfig, stable_dt_3d
from stonelab.reference import heat3d_reference_step
from stonelab.scenarios import electronics_cooling_assembly


def main() -> None:
    args = _parse_args()
    result = run_benchmark(
        size=args.size,
        steps=args.steps,
        dtype=np.dtype(args.dtype),
        backend=args.backend,
        device=args.device,
        reference=args.reference,
        ambient_temperature=args.ambient_temperature,
        source_strength=args.source_strength,
    )
    text = json.dumps(result, indent=2)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)


def run_benchmark(
    *,
    size: int,
    steps: int,
    dtype: np.dtype = np.dtype(np.float32),
    backend: str = "numpy",
    device: str = "auto",
    reference: bool = False,
    ambient_temperature: float = 22.0,
    source_strength: float = 10.0,
) -> dict[str, object]:
    if size < 16:
        raise ValueError("size must be at least 16")
    if steps < 1:
        raise ValueError("steps must be positive")
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError("dtype must be float32 or float64")

    config = Heat3DConfig(
        alpha=1.0,
        dx=1.0,
        dy=1.0,
        dz=1.0,
        dt=stable_dt_3d(1.0, 1.0, 1.0, 1.0, safety=0.65),
        boundary=Boundary.INSULATED,
    )
    assembly = electronics_cooling_assembly(
        size,
        ambient_temperature=ambient_temperature,
        source_strength=source_strength,
    )
    initial_temperature = assembly.initial_temperature(dtype=dtype)
    alpha = assembly.alpha.astype(dtype)
    source = assembly.source.astype(dtype)
    fixed_temperature = assembly.fixed_temperature.astype(dtype)

    if backend == "numpy":
        solver = Heat3D(config)
        solver.step(
            initial_temperature,
            alpha=alpha,
            source=source,
            fixed_mask=assembly.fixed_mask,
            fixed_temperature=fixed_temperature,
        )
        temperature = initial_temperature
        start = perf_counter()
        for _ in range(steps):
            temperature = solver.step(
                temperature,
                alpha=alpha,
                source=source,
                fixed_mask=assembly.fixed_mask,
                fixed_temperature=fixed_temperature,
            )
        elapsed = perf_counter() - start
        resolved_device = "cpu"
    elif backend == "torch":
        from stonelab.backends.torch_heat import TorchHeat3D

        solver = TorchHeat3D(config, device=device)
        solver.run_tensor(
            initial_temperature,
            steps=1,
            alpha=alpha,
            source=source,
            fixed_mask=assembly.fixed_mask,
            fixed_temperature=fixed_temperature,
        )
        temperature_tensor = solver.run_tensor(initial_temperature, steps=0)
        start = perf_counter()
        temperature_tensor = solver.run_tensor(
            temperature_tensor,
            steps=steps,
            alpha=alpha,
            source=source,
            fixed_mask=assembly.fixed_mask,
            fixed_temperature=fixed_temperature,
        )
        elapsed = perf_counter() - start
        temperature = temperature_tensor.detach().cpu().numpy()
        resolved_device = solver.device
    else:
        raise ValueError("backend must be numpy or torch")

    cells = int(size**3)
    active_voxels = int(assembly.active.sum())
    ms_per_step = elapsed * 1000 / steps
    result: dict[str, object] = {
        "backend": backend,
        "device": resolved_device,
        "size": size,
        "cells": cells,
        "activeVoxels": active_voxels,
        "steps": steps,
        "dtype": str(dtype),
        "elapsedSeconds": elapsed,
        "msPerStep": ms_per_step,
        "stepsPerSecond": 1000 / ms_per_step if ms_per_step > 0 else 0.0,
        "cellUpdatesPerSecond": cells * steps / elapsed if elapsed > 0 else 0.0,
        "activeVoxelUpdatesPerSecond": active_voxels * steps / elapsed if elapsed > 0 else 0.0,
        "minTemperature": float(temperature[assembly.active].min()),
        "maxTemperature": float(temperature[assembly.active].max()),
        "meanTemperature": float(temperature[assembly.active].mean()),
    }

    if reference:
        reference_temperature = assembly.initial_temperature(dtype=np.dtype(np.float64))
        reference_alpha = assembly.alpha
        reference_source = assembly.source
        start = perf_counter()
        for _ in range(steps):
            reference_temperature = heat3d_reference_step(
                reference_temperature,
                config,
                alpha=reference_alpha,
                source=reference_source,
                fixed_mask=assembly.fixed_mask,
                fixed_temperature=assembly.fixed_temperature,
            )
        reference_elapsed = perf_counter() - start
        diff = np.abs(temperature.astype(np.float64) - reference_temperature)
        result["reference"] = {
            "backend": "scalar_cpu",
            "elapsedSeconds": reference_elapsed,
            "msPerStep": reference_elapsed * 1000 / steps,
            "maxAbsoluteError": float(diff[assembly.active].max()),
            "meanAbsoluteError": float(diff[assembly.active].mean()),
        }

    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark large 3D StoneLab thermal runs.")
    parser.add_argument("--size", type=int, default=96)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--backend", choices=["numpy", "torch"], default="numpy")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--ambient-temperature", type=float, default=22.0)
    parser.add_argument("--source-strength", type=float, default=10.0)
    parser.add_argument("--output", default="")
    return parser.parse_args()


if __name__ == "__main__":
    main()
