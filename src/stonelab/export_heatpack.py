"""Serializes a thermal_wave scenario into a `.heatpack`: a self-contained zip a
browser-side WebGPU solver (the `Ember` project) can load and step live, on the
GPU, in real time -- unlike this codebase's existing viewer, which only plays
back frames StoneLab already precomputed offline.

Mirrors the shape of kuma's `.iph` package (`kuma/package_iph.py`): a
manifest.json plus flat binary blobs, zipped together. Every field is stored
as float32 (including the two boolean masks, as 0.0/1.0) -- deliberately not
packed into u32 bitfields or split by dtype, so a first WebGPU compute shader
can bind every buffer the same way. A future pass can tighten this once
there's a second scenario's worth of real usage to generalize from.

Scenarios: thermal_wave, and microwave_heating -- which adds the optional
`source` field (Heat3D's source term, K/s; zero where a pack has none), here
an EM mode's absorbed power from stonelab.em.coupling. The exported
conductivity/volumetric_heat_capacity fields and fixed/driven masks are
exactly what `stonelab.heat.Heat3D.step`'s conservative-transport path reads;
a WebGPU port that reproduces that same per-cell update (see heat.py's
harmonic-mean face-flux stencil) against this data should match the numpy
solver to normal discretization error, not just "look similar."
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

from stonelab.heat import Boundary, Heat3DConfig, stable_dt_3d_field
from stonelab.reference import thermal_wave_penetration_depth
from stonelab.scenarios import (
    FieldHeating,
    ThermalAssembly,
    loaded_block_heating,
    microwave_cavity_heating,
    thermal_wave_assembly,
)

# Matches stonelab.visualize.heat3d_volume's THERMAL_WAVE_* constants and its
# `_material_properties` thermal_wave branch exactly -- kept as a separate,
# lightweight copy here (rather than importing heat3d_volume, which pulls in
# stonelab.flow/elastic/convection) so this exporter's own dependency surface
# stays small. If those constants change, update both -- see heat3d_volume.py's
# THERMAL_WAVE_* block and `_material_properties`'s "thermal_wave" branch for
# the values this must keep matching.
THERMAL_WAVE_ALPHA = 1.0
THERMAL_WAVE_PERIOD = 104.0
THERMAL_WAVE_AMPLITUDE = 15.0
THERMAL_WAVE_BACKGROUND_CONDUCTIVITY = 1e-4
THERMAL_WAVE_SAFETY = 0.65


def build_thermal_wave_heatpack(
    *,
    size: int = 16,
    ambient_temperature: float = 20.0,
    amplitude: float = THERMAL_WAVE_AMPLITUDE,
    period: float = THERMAL_WAVE_PERIOD,
) -> dict[str, object]:
    """Returns `{"manifest": ..., "fields": {name: np.ndarray[float32]}}` for the
    thermal_wave scenario -- the in-memory form `save_heatpack` writes to disk.
    Kept separate from `save_heatpack` so a test can inspect the arrays
    directly instead of round-tripping through a zip file."""

    assembly = thermal_wave_assembly(size, ambient_temperature=ambient_temperature)
    conductivity, heat_capacity = _thermal_wave_material_properties(assembly)
    dt = float(
        stable_dt_3d_field(
            1.0,
            1.0,
            1.0,
            conductivity=conductivity,
            volumetric_heat_capacity=heat_capacity,
            mask=assembly.active,
            safety=THERMAL_WAVE_SAFETY,
        )
    )
    # Sanity-check the config the real numpy solver would use with this same
    # dt/conductivity pair -- if this raises, the exported dt is unsafe and
    # the WebGPU port would inherit that instability silently.
    Heat3DConfig(alpha=THERMAL_WAVE_ALPHA, dx=1.0, dy=1.0, dz=1.0, dt=dt, boundary=Boundary.INSULATED)

    # `assembly.fixed_mask` covers both the driven face and every inactive
    # background cell (~active | cold_plate -- see ThermalAssembly.fixed_mask).
    # `driven_mask` is the strict subset that gets the *live* time-varying
    # value each step, not the static ambient fixed_temperature -- see
    # heat3d_volume.py's per-step `step_fixed_temperature[assembly.cold_plate]
    # = driven_value` override, which this format makes an explicit field
    # instead of a special-cased orchestration detail.
    fixed_mask = assembly.fixed_mask
    driven_mask = assembly.cold_plate

    # np.sqrt (inside thermal_wave_penetration_depth) returns a numpy float64
    # scalar, not JSON-serializable as-is -- cast explicitly.
    penetration_depth = float(thermal_wave_penetration_depth(THERMAL_WAVE_ALPHA, period))

    manifest = {
        "format": "stonelab-heatpack-v1",
        "scenario": "thermal_wave",
        "grid": {"nz": size, "ny": size, "nx": size, "dx": 1.0, "dy": 1.0, "dz": 1.0},
        "dt": dt,
        "ambientTemperature": ambient_temperature,
        "driving": {
            "amplitude": amplitude,
            "period": period,
            "note": (
                "Driven-face temperature each step: ambientTemperature + amplitude * "
                "cos(2*pi*t/period), t = stepIndex*dt. Live-adjustable in the browser "
                "without re-exporting -- amplitude/period only affect the drivenMask "
                "cells' pinned value, not the solver structure."
            ),
        },
        "fields": {
            name: {"path": f"{name}.f32.bin", "dtype": "float32", "shape": [size, size, size]}
            for name in ("conductivity", "volumetricHeatCapacity", "fixedMask", "drivenMask", "active", "material")
        },
        "reference": {
            "kind": "thermal_wave_analytical",
            "alpha": THERMAL_WAVE_ALPHA,
            "period": period,
            "amplitude": amplitude,
            "ambientTemperature": ambient_temperature,
            "penetrationDepth": penetration_depth,
            "axis": "z",
            "spacing": 1.0,
            "note": (
                "T(depth, t) = ambientTemperature + amplitude * exp(-depth/delta) * "
                "cos(2*pi*t/period - depth/delta), delta = sqrt(alpha*period/pi) "
                "(penetrationDepth above). depth = z * spacing, measured from the "
                "driven face at z=0. Exact for a semi-infinite solid with a point "
                "boundary condition; a real grid matches this in form with a small, "
                "bounded offset -- see stonelab.reference.thermal_wave_analytical's "
                "docstring. Implement this closed form directly in the browser "
                "(it's cheap) rather than expecting precomputed golden values here."
            ),
        },
    }

    fields = {
        "conductivity": conductivity.astype(np.float32),
        "volumetricHeatCapacity": heat_capacity.astype(np.float32),
        "fixedMask": fixed_mask.astype(np.float32),
        "drivenMask": driven_mask.astype(np.float32),
        "active": assembly.active.astype(np.float32),
        "material": assembly.material.astype(np.float32),
    }
    return {"manifest": manifest, "fields": fields}


def build_microwave_heating_heatpack(
    *,
    size: int = 20,
    power: float = 5.0,
    ambient_temperature: float = 20.0,
    heating: FieldHeating | None = None,
) -> dict[str, object]:
    """The `.heatpack` for an EM-heated volume: `heating` (default: the PTFE cavity's TE101 mode
    absorbing `power` W, scenarios.microwave_cavity_heating; scenarios.loaded_block_heating ships
    a Meep, openEMS or Palace result instead). SI units; insulated, inactive cells pinned at
    ambient, nothing driven, so the reference is energy: the heat stored equals absorbedPower * t."""

    if heating is None:
        heating = microwave_cavity_heating(size, power=power, ambient_temperature=ambient_temperature)
    dt = float(
        stable_dt_3d_field(
            heating.dx,
            heating.dy,
            heating.dz,
            conductivity=heating.conductivity,
            volumetric_heat_capacity=heating.volumetric_heat_capacity,
            mask=heating.active_mask,
            safety=THERMAL_WAVE_SAFETY,
        )
    )
    nz, ny, nx = heating.shape
    active = heating.active_mask
    zeros = np.zeros(heating.shape, dtype=np.float32)
    fields = {
        "conductivity": heating.conductivity.astype(np.float32),
        "volumetricHeatCapacity": heating.volumetric_heat_capacity.astype(np.float32),
        "fixedMask": (~active).astype(np.float32),
        "drivenMask": zeros,
        "active": active.astype(np.float32),
        "material": zeros if heating.material is None else heating.material.astype(np.float32),
        "source": heating.source.astype(np.float32),
    }
    # the EM side, for a browser solver that recomputes the field live
    if heating.permittivity is not None and heating.loss_tangent is not None:
        fields["permittivity"] = heating.permittivity.astype(np.float32)
        fields["lossTangent"] = heating.loss_tangent.astype(np.float32)
    manifest = {
        "format": "stonelab-heatpack-v1",
        "scenario": "microwave_heating",
        "grid": {"nz": nz, "ny": ny, "nx": nx, "dx": heating.dx, "dy": heating.dy, "dz": heating.dz},
        "dt": dt,
        "ambientTemperature": heating.ambient_temperature,
        "driving": {"amplitude": 0.0, "period": 1.0, "note": "No driven cells (drivenMask is all zero)."},
        "fields": {
            name: {"path": f"{name}.f32.bin", "dtype": "float32", "shape": [nz, ny, nx]} for name in fields
        },
        "reference": {
            "kind": "absorbed_power",
            "absorbedPower": heating.absorbed_power,
            "ambientTemperature": heating.ambient_temperature,
            "cellVolume": heating.cell_volume,
            **({"frequency": heating.frequency} if heating.frequency is not None else {}),
            **({"modes": [dict(m) for m in heating.modes]} if heating.modes else {}),
            **({"limits": [dict(m) for m in heating.limits]} if heating.limits else {}),
            "note": (
                "Insulated walls, conservative fluxes: sum over cells of (T - ambientTemperature) * "
                "volumetricHeatCapacity * cellVolume equals absorbedPower * t (J), t = stepIndex*dt, "
                "to float precision. `source` is the per-cell heating rate in K/s "
                "(loss density / volumetricHeatCapacity). `frequency` (Hz), with the optional "
                "`permittivity` and `lossTangent` fields, is the EM drive behind it: a conductivity "
                "is converted to a loss tangent at that frequency, so a live solver that sweeps "
                "the drive keeps the loss tangent (Palace's semantics), not the conductivity. "
                "`modes`: resonances solvers found for this geometry. Inactive cells "
                "(fixedMask) take no part in the heat flow."
            ),
        },
    }
    return {"manifest": manifest, "fields": fields}


def save_heatpack(out: str | Path, package: dict[str, object]) -> Path:
    """Writes `package` (as returned by `build_thermal_wave_heatpack`) to `out`
    as a `.heatpack` zip: manifest.json plus one `<field>.f32.bin` per field,
    each a flat little-endian float32 array in the manifest's declared shape's
    (z, y, x) row-major order."""

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = package["manifest"]
    fields: dict[str, np.ndarray] = package["fields"]  # type: ignore[assignment]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2, sort_keys=True))
        for name, array in fields.items():
            zf.writestr(f"{name}.f32.bin", np.ascontiguousarray(array, dtype="<f4").tobytes())
    return out


def _thermal_wave_material_properties(assembly: ThermalAssembly) -> tuple[np.ndarray, np.ndarray]:
    """Same conductivity/capacity resolution as
    `stonelab.visualize.heat3d_volume._material_properties`'s "thermal_wave"
    branch -- duplicated locally for the same dependency-surface reason as the
    THERMAL_WAVE_* constants above."""

    conductivity = np.where(assembly.material == 1, THERMAL_WAVE_ALPHA, THERMAL_WAVE_BACKGROUND_CONDUCTIVITY)
    heat_capacity = np.ones_like(conductivity)
    return conductivity, heat_capacity


def main() -> None:
    args = _parse_args()
    if args.scenario == "microwave_heating":
        package = build_microwave_heating_heatpack(
            size=args.size or 20, power=args.power, ambient_temperature=args.ambient_temperature
        )
    elif args.scenario == "loaded_block":
        if not args.result:
            raise SystemExit("--scenario loaded_block needs --result (a cluster run of cavity_loaded_block)")
        heating = loaded_block_heating(
            args.result, mode=args.mode, power=args.power, ambient_temperature=args.ambient_temperature, compare=args.compare
        )
        package = build_microwave_heating_heatpack(heating=heating)
    else:
        package = build_thermal_wave_heatpack(
            size=args.size or 16,
            ambient_temperature=args.ambient_temperature,
            amplitude=args.amplitude,
            period=args.period,
        )
    out = save_heatpack(Path(args.output or f"artifacts/{args.scenario}.heatpack"), package)
    print(json.dumps({"wrote": str(out), "manifest": package["manifest"]}, indent=2))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a scenario as a .heatpack for the WebGPU live heat solver.")
    parser.add_argument("--scenario", choices=["thermal_wave", "microwave_heating", "loaded_block"], default="thermal_wave")
    parser.add_argument("--output", default=None, help="default artifacts/<scenario>.heatpack")
    parser.add_argument("--size", type=int, default=None, help="default 16 (thermal_wave), 20 (microwave_heating)")
    parser.add_argument("--power", type=float, default=5.0, help="microwave_heating, loaded_block: absorbed power (W)")
    parser.add_argument("--result", help="loaded_block: the cluster run whose mode heats the block")
    parser.add_argument("--mode", type=int, default=0, help="loaded_block: which of its modes (0-based)")
    parser.add_argument("--compare", nargs="*", default=[], help="loaded_block: other runs whose resonances to list")
    parser.add_argument("--ambient-temperature", type=float, default=20.0)
    parser.add_argument("--amplitude", type=float, default=THERMAL_WAVE_AMPLITUDE)
    parser.add_argument("--period", type=float, default=THERMAL_WAVE_PERIOD)
    return parser.parse_args()


if __name__ == "__main__":
    main()
