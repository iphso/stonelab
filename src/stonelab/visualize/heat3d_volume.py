from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from stonelab.convection import convection_step
from stonelab.elastic import Elastic3DConfig, LinearThermoelastic3D, stable_dt_3d_elastic
from stonelab.flow import Flow3DBoundary, Flow3DConfig, FlowBoundary, NavierStokes3D, stable_dt_3d_flow
from stonelab.heat import (
    Boundary,
    Heat3D,
    Heat3DConfig,
    heat3d_diagnostics,
    stable_dt_3d_field,
    stable_dt_3d_transport,
)
from stonelab.scenarios import (
    electronics_cooling_assembly,
    rayleigh_benard_assembly,
    thermal_stress_bar_assembly,
    thermal_wave_assembly,
)

# The exchanger, thermal-shock, and coolant-loop scenarios that used to live
# here were removed: none of them read as demonstrating real, nontrivial
# heat transport (user feedback, verbatim: "total trash not worth
# preserving"). Their code is still in git history (see the commit removing
# them) if a future rebuild is ever wanted, but the geometry, per-scenario
# tuning constants (EXCHANGER_INTERFACE_HEAT_TRANSFER,
# COOLANT_INTERFACE_HEAT_TRANSFER, COOLANT_CIRCULATION_SPEED,
# COOLANT_LOAD_CYCLES), and their branches in every function below are gone,
# not just hidden. `electronics` was kept as-is; `thermal_wave` is the
# scenario built to replace the others.

_SOURCE_SCHEDULE = {
    "electronics": "constant",
    "thermal_wave": "oscillating boundary temperature",
    "convection": "fixed hot floor / cold ceiling",
    "thermal_stress": "fixed, prescribed (not evolved by heat diffusion)",
}
_TRANSPORT_DESCRIPTION = {
    "electronics": "volumetric chip heating",
    "thermal_wave": "none (pure conduction)",
    "convection": "buoyancy-driven convection (solved incompressible Navier-Stokes, not prescribed)",
    "thermal_stress": "none -- displacement relaxes via linear thermoelasticity (dynamic relaxation)",
}

# Thermal-stress bar parameters: a bar clamped at its base with one side
# of its cross-section fixed delta_temperature above the other, relaxing
# via LinearThermoelastic3D (see elastic.py). Calibrated directly (not
# just computed): at these values the bar settles into a clearly visible
# bend (top-of-bar sideways deflection ~1.05 length units against a
# 5-unit half-width) within ~1000 steps, then stays bounded and steady for
# thousands more -- this specific configuration (one face clamped, the
# rest nominally free) was confirmed not to hit the edge/corner
# instability documented in elastic.py's module docstring.
THERMAL_STRESS_YOUNG_MODULUS = 50.0
THERMAL_STRESS_POISSON_RATIO = 0.3
THERMAL_STRESS_THERMAL_EXPANSION = 0.003
THERMAL_STRESS_DENSITY = 1.0
THERMAL_STRESS_DAMPING = 0.5
THERMAL_STRESS_DELTA_TEMPERATURE = 90.0
# The real displacement (~1.05 length units against a 5-unit half-width,
# per the calibration above) is only ~0.09 in normalized [-1, 1] render
# coordinates -- a real but visually subtle bend. Amplified for display
# only; the stress values driving color are never touched by this.
THERMAL_STRESS_DISPLACEMENT_EXAGGERATION = 8.0

# Rayleigh-Benard convection parameters. Ra = buoyancy_coefficient * delta_T
# * height^3 / (viscosity * diffusivity) (see stonelab.convection
# .rayleigh_number). Empirically confirmed (not just computed) that this
# combination produces real, sustained convection: kinetic energy grows
# ~7 orders of magnitude from the seed perturbation before saturating into
# a statistically steady convective state with strong horizontal
# temperature structure (mid-height standard deviation ~9-10 degrees, out
# of a 40-degree floor-to-ceiling difference) -- not a static roll, and not
# a decayed-back-to-conduction dead end.
CONVECTION_VISCOSITY = 0.12
CONVECTION_DIFFUSIVITY = 0.12
CONVECTION_DELTA_TEMPERATURE = 40.0
CONVECTION_RAYLEIGH_NUMBER = 30000.0
CONVECTION_PERTURBATION_SEED = 0
CONVECTION_PERTURBATION_SCALE = 0.3

# The thermal-wave rod's diffusivity (see `_material_properties`: uniform
# conductivity 1.0 / capacity 1.0) and the driving period, chosen so the
# penetration depth (sqrt(alpha*period/pi)) is a moderate fraction of the
# rod's length -- deep enough that several wavelengths of decay are visible
# along the rod, shallow enough that the far (insulated) end stays close to
# ambient and never meaningfully reflects the wave back.
THERMAL_WAVE_ALPHA = 1.0
THERMAL_WAVE_PERIOD = 104.0
THERMAL_WAVE_AMPLITUDE = 15.0
# Number of full driving cycles to record.
THERMAL_WAVE_CYCLES = 3


def main() -> None:
    args = _parse_args()
    scenarios = (
        # thermal_wave, convection, and thermal_stress are deliberately
        # excluded from "all": thermal_wave's natural oscillation period
        # (104 time units) needs on the order of 2500-3000 steps to show
        # even one full cycle, convection needs a comparable step count
        # just to grow out of its seed perturbation into real, saturated
        # convection, and thermal_stress needs its own elastic-wave-CFL
        # timestep (much smaller than the others') and about 1000 steps to
        # relax into its bend -- all far more than the few hundred steps
        # "all"'s defaults are tuned for. Pass `--scenario thermal_wave` /
        # `convection` / `thermal_stress` explicitly to see any of them
        # properly -- bundling them in at a shared step count would show
        # nothing but an early, uneventful transient.
        ["electronics"]
        if args.scenario == "all"
        else [args.scenario]
    )
    payloads = {
        scenario: build_demo_payload(
            size=args.size,
            steps=args.steps,
            sample_every=args.sample_every,
            config=_resolve_scenario_config(
                scenario=scenario,
                size=args.size,
                alpha=args.alpha,
                dt=args.dt,
                ambient_temperature=args.ambient_temperature,
                source_strength=args.source_strength,
            ),
            ambient_temperature=args.ambient_temperature,
            source_strength=args.source_strength,
            backend=args.backend,
            device=args.device,
            render_stride=args.render_stride,
            scenario=scenario,
        )
        for scenario in scenarios
    }
    payload = payloads[scenarios[0]] if len(payloads) == 1 else {"cases": payloads}
    html = render_html(payload)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    print(output)


def _resolve_scenario_config(
    *,
    scenario: str,
    size: int,
    alpha: float,
    dt: float | None,
    ambient_temperature: float,
    source_strength: float,
) -> Heat3DConfig:
    """Pick a stable timestep from the scenario's actual resolved materials.

    A single shared ``alpha`` cannot pick a safe ``dt`` for a multi-material
    scenario. This builds the scenario's assembly and resolves its real
    conductivity/capacity fields first, then either validates a
    caller-supplied ``dt`` against that bound or picks a safe default with
    the same 0.65 safety margin the CLI has always used.
    """

    if scenario == "thermal_stress":
        # No heat diffusion at all here (temperature is fixed/prescribed,
        # not evolved by Heat3D -- see thermal_stress_bar_assembly's
        # docstring), so none of the material/conductivity machinery below
        # applies; the only stability bound that matters is the elastic
        # wave CFL.
        elastic_limit = stable_dt_3d_elastic(
            1.0, 1.0, 1.0, density=THERMAL_STRESS_DENSITY,
            young_modulus=THERMAL_STRESS_YOUNG_MODULUS, poisson_ratio=THERMAL_STRESS_POISSON_RATIO,
            safety=0.4,
        )
        resolved_dt = dt if dt is not None else elastic_limit
        if resolved_dt > elastic_limit:
            raise ValueError(
                f"--dt={resolved_dt:g} exceeds the explicit stability limit implied "
                f"by the thermal_stress scenario's elastic wave speed "
                f"(<= {elastic_limit:g}); pass a smaller --dt or omit it to use the "
                "computed safe value."
            )
        return Heat3DConfig(alpha=alpha, dx=1.0, dy=1.0, dz=1.0, dt=resolved_dt, boundary=Boundary.INSULATED)

    if scenario == "electronics":
        assembly = electronics_cooling_assembly(
            size, ambient_temperature=ambient_temperature, source_strength=source_strength
        )
    elif scenario == "thermal_wave":
        assembly = thermal_wave_assembly(size, ambient_temperature=ambient_temperature)
    elif scenario == "convection":
        assembly = rayleigh_benard_assembly(
            size, ambient_temperature=ambient_temperature, delta_temperature=CONVECTION_DELTA_TEMPERATURE
        )
    else:
        raise ValueError("scenario must be electronics, thermal_wave, convection, or thermal_stress")

    conductivity, heat_capacity, _ = _material_properties(assembly.material, scenario)
    if scenario == "convection":
        # This scenario also has to stay stable for the coupled flow
        # solver, not just heat's own diffusion -- viscous diffusion and
        # momentum advection both impose their own bound (see
        # `stable_dt_3d_flow`). `max_velocity` here is a deliberately
        # generous headroom estimate, not a measurement: the actual
        # emergent velocity depends on how vigorously convection develops,
        # which isn't known until the simulation is already running.
        # Calibrated directly against this scenario's actual parameters
        # (CONVECTION_* above): 6000 steps at dt=0.25 stayed finite and
        # reached a statistically steady convective state with peak
        # velocity ~0.5, comfortably under this bound.
        flow_limit = stable_dt_3d_flow(
            1.0, 1.0, 1.0, viscosity=CONVECTION_VISCOSITY, max_velocity=2.0, safety=0.5
        )
    else:
        flow_limit = np.inf
    limit = min(
        flow_limit,
        stable_dt_3d_field(
            1.0,
            1.0,
            1.0,
            conductivity=conductivity,
            volumetric_heat_capacity=heat_capacity,
            mask=assembly.active,
            safety=0.65,
        ),
    )
    resolved_dt = dt if dt is not None else limit
    if resolved_dt > limit:
        raise ValueError(
            f"--dt={resolved_dt:g} exceeds the explicit stability limit implied "
            f"by the {scenario} scenario's resolved material fields "
            f"(<= {limit:g}); pass a smaller --dt or omit it to use the computed "
            "safe value."
        )
    # `Heat3DConfig.__post_init__` independently validates dt against its own
    # `alpha` field (a single generic diffusivity, not the per-material
    # conductivity/capacity actually used for stepping). electronics and
    # thermal_wave never notice: their real conductivities are all >= the
    # CLI's generic --alpha default (1.0), so the per-material bound above
    # is already the tighter one. convection's real diffusivity (0.12) is
    # *lower*, so its (correctly larger) resolved dt would fail that
    # generic check for an unrelated reason -- pass the real diffusivity
    # through instead of the CLI's --alpha for this scenario specifically.
    config_alpha = CONVECTION_DIFFUSIVITY if scenario == "convection" else alpha
    return Heat3DConfig(alpha=config_alpha, dx=1.0, dy=1.0, dz=1.0, dt=resolved_dt, boundary=Boundary.INSULATED)


def _validate_material_stability(
    config: Heat3DConfig,
    conductivity: np.ndarray,
    heat_capacity: np.ndarray,
    active: np.ndarray,
    transport_kwargs: dict[str, object],
) -> None:
    """Fail loudly if ``config.dt`` is unstable for the resolved fields.

    This is the authoritative check: unlike `_resolve_scenario_config`, it
    runs after the scenario's advection velocity (if any) has been resolved,
    so it also catches a fluid transport rate, not just conduction. It runs
    regardless of how ``config`` was built, so a caller that constructs a
    `Heat3DConfig` directly (as the test suite does) gets the same
    protection as the CLI path.

    Neither current scenario (electronics, thermal_wave) uses advection, so
    the branch below is presently unexercised by this file -- it is kept
    because it is genuinely general infrastructure (also covered directly by
    `tests/test_heat3d.py`'s rotational-advection tests), not because
    anything here currently needs it. A previous version of this function
    also validated the fluid<->solid `interface_heat_transfer` term's own
    stability bound (a real, non-hypothetical need: an early version of a
    since-removed scenario passed this and the bounds below, then blew up to
    +-1e9 within 250 steps purely from that term) -- reintroduce that check
    if a future scenario uses `interface_heat_transfer` again; see git
    history for the exact factor-of-6 derivation.
    """

    max_diffusivity = float(np.max((conductivity / heat_capacity)[active]))
    velocity = transport_kwargs.get("advection_velocity")
    if velocity is None:
        limit = stable_dt_3d_field(
            config.dx,
            config.dy,
            config.dz,
            conductivity=conductivity,
            volumetric_heat_capacity=heat_capacity,
            mask=active,
        )
    else:
        limit = stable_dt_3d_transport(
            max_diffusivity,
            config.dx,
            config.dy,
            config.dz,
            velocity=tuple(float(np.max(np.abs(np.asarray(component)))) for component in velocity),
        )

    if config.dt > limit:
        raise ValueError(
            f"config.dt={config.dt:g} exceeds the explicit stability limit "
            f"implied by the resolved material fields (max diffusivity "
            f"{max_diffusivity:g}); use dt <= {limit:g}."
        )


def _build_thermal_stress_payload(
    *,
    size: int,
    steps: int,
    sample_every: int,
    config: Heat3DConfig,
    ambient_temperature: float,
    render_stride: int,
) -> dict[str, object]:
    """Payload for the thermal_stress scenario: displacement/stress from
    `elastic.LinearThermoelastic3D`, not a temperature field from
    `Heat3D`. Kept as a separate function rather than woven into
    `build_demo_payload`'s shared branches: `thermal_stress_bar_assembly`
    isn't a `ThermalAssembly` (see its docstring for why), and the color
    field here is von Mises stress, not temperature -- reusing the
    existing payload *schema* (so the unmodified viewer renders it) while
    computing genuinely different physics is clearer done directly than
    threaded through electronics/thermal_wave/convection's assumptions.
    """

    assembly = thermal_stress_bar_assembly(
        size, ambient_temperature=ambient_temperature, delta_temperature=THERMAL_STRESS_DELTA_TEMPERATURE
    )
    active = assembly.active
    material = assembly.material
    temperature = assembly.temperature
    # Inactive cells are pinned too, alongside the structural clamp: they
    # carry no real material, so this just keeps them harmlessly at rest.
    fixed_mask = ~active | assembly.structural_fixed_mask

    elastic_config = Elastic3DConfig(
        dx=config.dx, dy=config.dy, dz=config.dz, dt=config.dt,
        density=THERMAL_STRESS_DENSITY, young_modulus=THERMAL_STRESS_YOUNG_MODULUS,
        poisson_ratio=THERMAL_STRESS_POISSON_RATIO, thermal_expansion=THERMAL_STRESS_THERMAL_EXPANSION,
        damping=THERMAL_STRESS_DAMPING,
    )
    solver = LinearThermoelastic3D(elastic_config)

    all_coords = np.argwhere(active)
    coords = all_coords[::render_stride]

    def zero_vector() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (np.zeros_like(temperature), np.zeros_like(temperature), np.zeros_like(temperature))

    u_optimized, v_optimized = zero_vector(), zero_vector()
    u_reference, v_reference = zero_vector(), zero_vector()

    optimized_ns = reference_ns = 0
    peak_velocity = 0.0
    frames = []
    for step in range(steps + 1):
        if step % sample_every == 0 or step == steps:
            von_mises_optimized = solver.stress(
                u_optimized, temperature=temperature, reference_temperature=ambient_temperature
            )["vonMises"]
            von_mises_reference = solver.stress(
                u_reference, temperature=temperature, reference_temperature=ambient_temperature
            )["vonMises"]
            absolute_error = np.abs(von_mises_optimized - von_mises_reference)
            relative_error = _relative_error(absolute_error, von_mises_reference)
            frames.append(
                {
                    "step": step,
                    "optimized": _round_values(von_mises_optimized, coords),
                    "reference": _round_values(von_mises_reference, coords),
                    "absoluteError": _round_values(absolute_error, coords),
                    "relativeError": _round_values(relative_error, coords),
                    "maxAbsoluteError": float(absolute_error[active].max()),
                    "maxRelativeError": float(relative_error[active].max()),
                    "minTemperature": float(min(von_mises_optimized[active].min(), von_mises_reference[active].min())),
                    "maxTemperature": float(max(von_mises_optimized[active].max(), von_mises_reference[active].max())),
                    "totalHeatOptimized": float(von_mises_optimized[active].sum()),
                    "totalHeatReference": float(von_mises_reference[active].sum()),
                    "thermalEnergyOptimized": 0.0,
                    "thermalEnergyReference": 0.0,
                    "boundaryHeatFluxOptimized": 0.0,
                    "boundaryHeatFluxReference": 0.0,
                    # Lets the viewer actually show the bar bending, not
                    # just changing color: without this, `geometry
                    # .positions` never moves and the whole point of a
                    # thermal-*bending* demo is invisible. Confirmed
                    # directly (screenshot before adding this) that the
                    # color-only version rendered as a perfectly straight,
                    # static column.
                    "displacement": _round_displacement(u_optimized, coords, size),
                }
            )

        if step < steps:
            start = perf_counter_ns()
            u_optimized, v_optimized = solver.step(
                u_optimized, v_optimized, temperature=temperature,
                reference_temperature=ambient_temperature, fixed_mask=fixed_mask,
            )
            optimized_ns += perf_counter_ns() - start

            start = perf_counter_ns()
            u_reference, v_reference = solver.step(
                u_reference, v_reference, temperature=temperature,
                reference_temperature=ambient_temperature, fixed_mask=fixed_mask,
            )
            reference_ns += perf_counter_ns() - start
            peak_velocity = max(peak_velocity, max(float(np.max(np.abs(c))) for c in v_optimized))

    optimized_ms = _ns_per_step_to_ms(optimized_ns, steps)
    reference_ms = _ns_per_step_to_ms(reference_ns, steps)
    min_stress = min(frame["minTemperature"] for frame in frames)
    max_stress = max(frame["maxTemperature"] for frame in frames)
    max_absolute_error = max(frame["maxAbsoluteError"] for frame in frames)
    max_relative_error = max(frame["maxRelativeError"] for frame in frames)

    return {
        "title": "StoneLab 3D Thermal Stress",
        "grid": {"size": size},
        "display": {
            "minTemperature": min_stress,
            "maxTemperature": max_stress,
            "maxAbsoluteError": max_absolute_error,
            "maxRelativeError": max_relative_error,
        },
        "geometry": {
            "positions": _normalize_positions(coords, size),
            "materials": _materials(material, coords),
            "activeVoxels": int(coords.shape[0]),
            "simulationVoxels": int(all_coords.shape[0]),
            "renderStride": render_stride,
            "wireframeSegments": _wireframe_segments(active, material, size),
        },
        "config": {
            "alpha": 0.0,
            "dt": elastic_config.dt,
            "boundary": config.boundary.value,
            # The color field here is von Mises stress, which rests at 0
            # (not the assembly's actual thermal ambient) -- this is what
            # the shader's disturbance-from-ambient blend uses as its rest
            # value, and 0 is correct for a quantity that is a magnitude,
            # never negative, and genuinely zero at the undeformed start.
            "ambientTemperature": 0.0,
            "sourceStrength": 0.0,
            "sourceSchedule": _SOURCE_SCHEDULE["thermal_stress"],
            "transport": _TRANSPORT_DESCRIPTION["thermal_stress"],
            "thermalModel": "linear thermoelasticity, dynamic relaxation (stonelab.elastic)",
            "materialProperties": {
                "bar": {
                    "youngModulus": THERMAL_STRESS_YOUNG_MODULUS,
                    "poissonRatio": THERMAL_STRESS_POISSON_RATIO,
                    "thermalExpansion": THERMAL_STRESS_THERMAL_EXPANSION,
                    "deltaTemperature": THERMAL_STRESS_DELTA_TEMPERATURE,
                    "damping": THERMAL_STRESS_DAMPING,
                }
            },
            "inletTemperature": None,
            "interfaceHeatTransfer": 0.0,
            "backend": "numpy",
            "device": "cpu",
            "scenario": "thermal_stress",
            "maxVelocity": peak_velocity,
            "courantNumber": peak_velocity * elastic_config.dt / min(elastic_config.dx, elastic_config.dy, elastic_config.dz),
        },
        "features": {
            "actual3dWebgl": True,
            "nontrivialGeometry": True,
            "scenarioDescription": (
                "bar clamped at its base, one side of its cross-section held "
                f"{THERMAL_STRESS_DELTA_TEMPERATURE:g} degrees above the other, "
                "bends as it relaxes toward mechanical equilibrium -- color is "
                "von Mises stress, not temperature"
            ),
            "materialDiffusivity": False,
            "volumetricHeatSource": False,
            "advectiveFluidTransport": False,
            "sustainedCirculation": False,
            "fixedTemperatureColdPlate": False,
            # Visually amplifies the real (but small in normalized render
            # coordinates) displacement so the bend is actually visible --
            # standard practice in engineering deformation plots. Only the
            # rendered *position* is affected; the stress values driving
            # color are the true, unscaled physics.
            "displacementExaggeration": THERMAL_STRESS_DISPLACEMENT_EXAGGERATION,
        },
        "performance": {
            "optimizedMsPerStep": optimized_ms,
            "referenceMsPerStep": reference_ms,
            "optimizedStepsPerSecond": _steps_per_second(optimized_ms),
            "referenceStepsPerSecond": _steps_per_second(reference_ms),
            "speedup": reference_ms / optimized_ms if optimized_ms > 0 else None,
            "measuredSteps": steps,
        },
        "frames": frames,
    }


def build_demo_payload(
    *,
    size: int,
    steps: int,
    sample_every: int,
    config: Heat3DConfig,
    ambient_temperature: float = 22.0,
    source_strength: float = 10.0,
    backend: str = "numpy",
    device: str = "auto",
    render_stride: int = 1,
    scenario: str = "electronics",
) -> dict[str, object]:
    if size < 16:
        raise ValueError("size must be at least 16")
    if steps < 1:
        raise ValueError("steps must be positive")
    if sample_every < 1:
        raise ValueError("sample_every must be positive")
    if render_stride < 1:
        raise ValueError("render_stride must be positive")
    if backend not in {"numpy", "torch"}:
        raise ValueError("backend must be numpy or torch")
    if scenario == "thermal_stress":
        if backend == "torch":
            raise ValueError("the thermal_stress scenario does not support the torch backend yet")
        return _build_thermal_stress_payload(
            size=size, steps=steps, sample_every=sample_every, config=config,
            ambient_temperature=ambient_temperature, render_stride=render_stride,
        )

    if scenario == "electronics":
        assembly = electronics_cooling_assembly(
            size,
            ambient_temperature=ambient_temperature,
            source_strength=source_strength,
        )
        title = "StoneLab 3D Electronics Cooling"
        scenario_description = "ambient start, heated chip, base plate, cooling fins, cold mount"
    elif scenario == "thermal_wave":
        assembly = thermal_wave_assembly(size, ambient_temperature=ambient_temperature)
        title = "StoneLab 3D Thermal Wave"
        scenario_description = "insulated rod, oscillating boundary temperature, penetrating and decaying thermal wave"
    elif scenario == "convection":
        if backend == "torch":
            raise ValueError("the convection scenario does not support the torch backend yet")
        assembly = rayleigh_benard_assembly(
            size, ambient_temperature=ambient_temperature, delta_temperature=CONVECTION_DELTA_TEMPERATURE
        )
        title = "StoneLab 3D Convection"
        scenario_description = "hot floor, cold ceiling, real buoyancy-driven convection (solved, not prescribed)"
    else:
        raise ValueError("scenario must be electronics, thermal_wave, convection, or thermal_stress")
    active = assembly.active
    alpha = assembly.alpha
    conductivity, heat_capacity, material_properties = _material_properties(
        assembly.material, scenario
    )

    optimized = assembly.initial_temperature()
    fixed_mask = assembly.fixed_mask
    fixed_temperature = assembly.fixed_temperature

    if scenario == "convection":
        # Start from the exact conductive equilibrium (linear floor-to-
        # ceiling profile) plus a small broadband perturbation, rather than
        # a uniform ambient field: matches how this scenario's parameters
        # were actually calibrated (see the CONVECTION_* constants' and
        # `rayleigh_number`'s docstrings), and lets the box pick its own
        # preferred convection pattern from the seed instead of being told
        # one -- starting from uniform ambient would work too, but would
        # spend the first stretch of the run only on conduction reaching
        # this same profile before anything convective could begin.
        z_index = np.arange(size).reshape(size, 1, 1)
        hot = ambient_temperature + CONVECTION_DELTA_TEMPERATURE / 2
        cold = ambient_temperature - CONVECTION_DELTA_TEMPERATURE / 2
        linear_profile = hot + (cold - hot) * (z_index / (size - 1)) * np.ones_like(optimized)
        rng = np.random.default_rng(CONVECTION_PERTURBATION_SEED)
        perturbation = rng.normal(scale=CONVECTION_PERTURBATION_SCALE, size=optimized.shape)
        perturbation[fixed_mask] = 0.0
        optimized = linear_profile + perturbation
        optimized[fixed_mask] = fixed_temperature[fixed_mask]
    reference = optimized.copy()

    base_source = assembly.source
    # No scenario currently uses heat.py's own `advection_velocity` kwarg
    # (see the module docstring note on the removed exchanger/coolant_loop
    # scenarios): convection instead solves for velocity with
    # `NavierStokes3D` and feeds it to `Heat3D.step` explicitly inside the
    # per-step loop below, not through this dict. This stays empty, which
    # `_validate_material_stability` correctly treats as "conduction-only"
    # for its own (heat-side) stability bound.
    transport_kwargs: dict[str, object] = {}

    _validate_material_stability(config, conductivity, heat_capacity, active, transport_kwargs)

    all_coords = np.argwhere(active)
    coords = all_coords[::render_stride]
    solver = Heat3D(config)
    flow_solver = None
    velocity_optimized = velocity_reference = None
    if scenario == "convection":
        flow_solver = NavierStokes3D(Flow3DConfig(
            dx=config.dx, dy=config.dy, dz=config.dz, dt=config.dt,
            viscosity=CONVECTION_VISCOSITY,
            boundary=Flow3DBoundary(z=FlowBoundary.NO_SLIP, y=FlowBoundary.PERIODIC, x=FlowBoundary.PERIODIC),
        ))
        buoyancy_coefficient = CONVECTION_RAYLEIGH_NUMBER * CONVECTION_VISCOSITY * CONVECTION_DIFFUSIVITY / (
            CONVECTION_DELTA_TEMPERATURE * (size - 1) ** 3
        )
        zero_velocity = (np.zeros_like(optimized), np.zeros_like(optimized), np.zeros_like(optimized))
        velocity_optimized = zero_velocity
        velocity_reference = tuple(c.copy() for c in zero_velocity)
    gpu_solver = None
    optimized_tensor = None
    if backend == "torch":
        from stonelab.backends.torch_heat import TorchHeat3D

        gpu_solver = TorchHeat3D(config, device=device)
        optimized_tensor = gpu_solver.run_tensor(optimized, steps=0)
    optimized_ns = 0
    reference_ns = 0
    frames = []

    for step in range(steps + 1):
        if (
            gpu_solver is not None
            and optimized_tensor is not None
            and (step % sample_every == 0 or step == steps)
        ):
            optimized = optimized_tensor.detach().cpu().numpy()
        if step % sample_every == 0 or step == steps:
            absolute_error = np.abs(optimized - reference)
            relative_error = _relative_error(absolute_error, reference)
            optimized_diagnostics = heat3d_diagnostics(
                optimized,
                dx=config.dx,
                dy=config.dy,
                dz=config.dz,
                conductivity=conductivity,
                volumetric_heat_capacity=heat_capacity,
                reference_temperature=ambient_temperature,
            )
            reference_diagnostics = heat3d_diagnostics(
                reference,
                dx=config.dx,
                dy=config.dy,
                dz=config.dz,
                conductivity=conductivity,
                volumetric_heat_capacity=heat_capacity,
                reference_temperature=ambient_temperature,
            )
            frames.append(
                {
                    "step": step,
                    "optimized": _round_values(optimized, coords),
                    "reference": _round_values(reference, coords),
                    "absoluteError": _round_values(absolute_error, coords),
                    "relativeError": _round_values(relative_error, coords),
                    "maxAbsoluteError": float(absolute_error[active].max()),
                    "maxRelativeError": float(relative_error[active].max()),
                    "minTemperature": float(min(optimized[active].min(), reference[active].min())),
                    "maxTemperature": float(max(optimized[active].max(), reference[active].max())),
                    "totalHeatOptimized": float(optimized[active].sum()),
                    "totalHeatReference": float(reference[active].sum()),
                    "thermalEnergyOptimized": optimized_diagnostics["thermalEnergy"],
                    "thermalEnergyReference": reference_diagnostics["thermalEnergy"],
                    "boundaryHeatFluxOptimized": optimized_diagnostics["boundaryHeatFlux"],
                    "boundaryHeatFluxReference": reference_diagnostics["boundaryHeatFlux"],
                }
            )

        if step < steps and scenario == "convection":
            start = perf_counter_ns()
            optimized, velocity_optimized, _ = convection_step(
                optimized, velocity_optimized,
                flow_solver=flow_solver, heat_solver=solver,
                conductivity=conductivity, heat_capacity=heat_capacity,
                fixed_mask=fixed_mask, fixed_temperature=fixed_temperature,
                fluid_mask=assembly.fluid_mask,
                buoyancy_coefficient=buoyancy_coefficient,
            )
            optimized_ns += perf_counter_ns() - start

            start = perf_counter_ns()
            reference, velocity_reference, _ = convection_step(
                reference, velocity_reference,
                flow_solver=flow_solver, heat_solver=solver,
                conductivity=conductivity, heat_capacity=heat_capacity,
                fixed_mask=fixed_mask, fixed_temperature=fixed_temperature,
                fluid_mask=assembly.fluid_mask,
                buoyancy_coefficient=buoyancy_coefficient,
            )
            reference_ns += perf_counter_ns() - start
        elif step < steps:
            step_source = base_source if scenario == "electronics" else None
            step_fixed_temperature = fixed_temperature
            if scenario == "thermal_wave":
                # No volumetric source at all -- the rod is driven purely by
                # a time-varying *temperature* (not flux) at one face, which
                # `fixed_mask`/`fixed_temperature` already support per step.
                driven_time = step * config.dt
                driven_value = ambient_temperature + THERMAL_WAVE_AMPLITUDE * np.cos(
                    2 * np.pi * driven_time / THERMAL_WAVE_PERIOD
                )
                step_fixed_temperature = fixed_temperature.copy()
                step_fixed_temperature[assembly.cold_plate] = driven_value
            step_transport_kwargs = transport_kwargs
            start = perf_counter_ns()
            if gpu_solver is not None and optimized_tensor is not None:
                optimized_tensor = gpu_solver.step(
                    optimized_tensor,
                    alpha=alpha,
                    conductivity=conductivity,
                    volumetric_heat_capacity=heat_capacity,
                    source=step_source,
                    fixed_mask=fixed_mask,
                    fixed_temperature=step_fixed_temperature,
                    **step_transport_kwargs,
                )
            else:
                optimized = solver.step(
                    optimized,
                    alpha=alpha,
                    conductivity=conductivity,
                    volumetric_heat_capacity=heat_capacity,
                    source=step_source,
                    fixed_mask=fixed_mask,
                    fixed_temperature=step_fixed_temperature,
                    **step_transport_kwargs,
                )
            optimized_ns += perf_counter_ns() - start

            start = perf_counter_ns()
            reference = solver.step(
                reference,
                alpha=alpha,
                conductivity=conductivity,
                volumetric_heat_capacity=heat_capacity,
                source=step_source,
                fixed_mask=fixed_mask,
                fixed_temperature=step_fixed_temperature,
                **step_transport_kwargs,
            )
            reference_ns += perf_counter_ns() - start

    if gpu_solver is not None and gpu_solver.device.startswith("cuda"):
        import torch

        torch.cuda.synchronize()

    optimized_ms = _ns_per_step_to_ms(optimized_ns, steps)
    reference_ms = _ns_per_step_to_ms(reference_ns, steps)
    min_temperature = min(frame["minTemperature"] for frame in frames)
    max_temperature = max(frame["maxTemperature"] for frame in frames)
    max_absolute_error = max(frame["maxAbsoluteError"] for frame in frames)
    max_relative_error = max(frame["maxRelativeError"] for frame in frames)
    if scenario == "convection":
        max_velocity = max(float(np.max(np.abs(component))) for component in velocity_optimized)
    else:
        max_velocity = max(
            (float(np.max(np.abs(component))) for component in transport_kwargs.get("advection_velocity", ()) if component is not None),
            default=0.0,
        )
    cfl = max_velocity * config.dt / min(config.dx, config.dy, config.dz)
    return {
        "title": title,
        "grid": {"size": size},
        "display": {
            "minTemperature": min_temperature,
            "maxTemperature": max_temperature,
            "maxAbsoluteError": max_absolute_error,
            "maxRelativeError": max_relative_error,
        },
        "geometry": {
            "positions": _normalize_positions(coords, size),
            "materials": _materials(assembly.material, coords),
            "activeVoxels": int(coords.shape[0]),
            "simulationVoxels": int(all_coords.shape[0]),
            "renderStride": render_stride,
            "wireframeSegments": _wireframe_segments(active, assembly.material, size),
        },
        "config": {
            "alpha": config.alpha,
            "dt": config.dt,
            "boundary": config.boundary.value,
            "ambientTemperature": ambient_temperature,
            "sourceStrength": assembly.source_strength,
            "sourceSchedule": _SOURCE_SCHEDULE[scenario],
            "transport": _TRANSPORT_DESCRIPTION[scenario],
            "thermalModel": "conservative conductivity/capacity transport",
            "materialProperties": material_properties,
            "inletTemperature": assembly.inlet_temperature,
            "interfaceHeatTransfer": 0.0,
            "backend": backend,
            "device": gpu_solver.device if gpu_solver is not None else "cpu",
            "scenario": scenario,
            "maxVelocity": max_velocity,
            "courantNumber": cfl,
        },
        "features": {
            "actual3dWebgl": True,
            "nontrivialGeometry": True,
            "scenarioDescription": scenario_description,
            "materialDiffusivity": True,
            "volumetricHeatSource": True,
            "advectiveFluidTransport": False,
            "sustainedCirculation": False,
            "fixedTemperatureColdPlate": True,
        },
        "performance": {
            "optimizedMsPerStep": optimized_ms,
            "referenceMsPerStep": reference_ms,
            "optimizedStepsPerSecond": _steps_per_second(optimized_ms),
            "referenceStepsPerSecond": _steps_per_second(reference_ms),
            "speedup": reference_ms / optimized_ms if optimized_ms > 0 else None,
            "measuredSteps": steps,
        },
        "frames": frames,
    }


def render_html(payload: dict[str, object]) -> str:
    data = json.dumps(payload, separators=(",", ":"))
    # `title` was computed per-scenario in build_demo_payload but never
    # actually reached the page: both the <title> tag and the <h1> below
    # were hardcoded to the same generic string regardless of scenario,
    # so every generated file looked identical in a browser tab or an
    # artifact gallery. A multi-case bundle has no single top-level
    # "title" (see `main()`), so fall back to the first case's.
    page_title = str(
        payload["title"] if "title" in payload else next(iter(payload["cases"].values()))["title"]
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{page_title}</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #0d1016;
      --panel: #171d25;
      --panel-2: #222b36;
      --ink: #eef2f6;
      --muted: #9aa4b2;
      --line: #354052;
      --accent: #38bdf8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      overflow: hidden;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--ink);
    }}
    header {{
      position: fixed;
      z-index: 2;
      top: 0;
      left: 0;
      right: 340px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 18px;
      min-height: 64px;
      padding: 14px 18px;
      border-bottom: 1px solid rgba(53,64,82,0.82);
      background: rgba(13,16,22,0.88);
      backdrop-filter: blur(10px);
    }}
    h1 {{
      margin: 0;
      font-size: clamp(21px, 3vw, 32px);
      letter-spacing: 0;
    }}
    .meta {{
      display: flex;
      flex-wrap: wrap;
      justify-content: flex-end;
      gap: 8px;
      color: var(--muted);
      font-size: 13px;
    }}
    .chip {{
      padding: 6px 9px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: rgba(23,29,37,0.95);
      white-space: nowrap;
    }}
    .chip.strong {{
      color: var(--ink);
      background: rgba(34,43,54,0.96);
    }}
    canvas {{
      position: fixed;
      inset: 0 340px 0 0;
      width: calc(100vw - 340px);
      height: 100vh;
      display: block;
      background: #070a0f;
    }}
    aside {{
      position: fixed;
      z-index: 3;
      top: 0;
      right: 0;
      bottom: 0;
      width: 340px;
      padding: 18px;
      border-left: 1px solid var(--line);
      background: var(--panel);
      overflow: auto;
    }}
    .controls {{
      display: grid;
      gap: 14px;
      padding-top: 2px;
    }}
    .segmented {{
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 1px;
      padding: 3px;
      border: 1px solid var(--line);
      border-radius: 7px;
      background: #11161d;
    }}
    .segmented.three {{
      grid-template-columns: repeat(3, 1fr);
    }}
    button {{
      min-height: 38px;
      border: 1px solid #4b5563;
      border-radius: 6px;
      color: var(--ink);
      background: var(--panel-2);
      cursor: pointer;
      font-weight: 650;
    }}
    button:hover {{ border-color: var(--accent); }}
    .segmented button {{
      min-height: 32px;
      border-color: transparent;
      color: var(--muted);
      background: transparent;
    }}
    .segmented button.active {{
      color: var(--ink);
      border-color: #4b5563;
      background: var(--panel-2);
    }}
    input[type="range"] {{
      width: 100%;
      accent-color: var(--accent);
    }}
    select {{
      width: 100%;
      min-height: 38px;
      padding: 0 10px;
      border: 1px solid var(--line);
      border-radius: 6px;
      color: var(--ink);
      background: var(--panel-2);
      font: inherit;
    }}
    .range-row {{
      display: grid;
      gap: 6px;
    }}
    .range-label {{
      display: flex;
      justify-content: space-between;
      color: var(--muted);
      font-size: 12px;
    }}
    .check-row {{
      display: flex;
      align-items: center;
      gap: 8px;
      color: var(--muted);
      font-size: 13px;
    }}
    .check-row input {{ accent-color: var(--accent); }}
    .readout {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }}
    .metric {{
      padding: 10px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #121820;
    }}
    .metric.wide {{
      grid-column: 1 / -1;
    }}
    .label {{
      margin-bottom: 4px;
      color: var(--muted);
      font-size: 12px;
    }}
    .value {{
      font-variant-numeric: tabular-nums;
      font-size: 16px;
      overflow-wrap: anywhere;
    }}
    .legend {{
      display: grid;
      gap: 7px;
    }}
    .legend-bar {{
      height: 18px;
      border: 1px solid var(--line);
      border-radius: 4px;
      background: linear-gradient(90deg, #111827, #1d4ed8, #0891b2, #16a34a, #facc15, #f97316, #ffffff);
    }}
    .legend-labels {{
      display: flex;
      justify-content: space-between;
      color: var(--muted);
      font-size: 12px;
      font-variant-numeric: tabular-nums;
    }}
    @media (max-width: 900px) {{
      body {{ overflow: auto; }}
      header {{
        position: relative;
        right: auto;
        flex-direction: column;
        align-items: flex-start;
      }}
      canvas {{
        position: relative;
        inset: auto;
        width: 100vw;
        height: 70vh;
      }}
      aside {{
        position: relative;
        width: auto;
        border-left: 0;
        border-top: 1px solid var(--line);
      }}
      .meta {{ justify-content: flex-start; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>{page_title}</h1>
    <div class="meta" id="meta"></div>
  </header>
  <canvas id="scene" aria-label="Rotatable 3D thermal volume"></canvas>
  <aside>
    <div class="controls">
      <div class="range-row">
        <div class="range-label"><span>Case</span></div>
        <select id="caseSelect" aria-label="Thermal case"></select>
      </div>
      <button id="play">Pause</button>
      <div class="segmented three" aria-label="Field mode">
        <button id="optimizedMode" type="button" class="active">StoneLab</button>
        <button id="referenceMode" type="button">Reference</button>
        <button id="errorModeButton" type="button">Error</button>
      </div>
      <div class="segmented" aria-label="Error mode">
        <button id="absoluteMode" type="button" class="active">Absolute</button>
        <button id="relativeMode" type="button">Relative</button>
      </div>
      <div class="range-row">
        <div class="range-label"><span>Time</span><span id="frameText"></span></div>
        <input id="frame" type="range" min="0" max="0" value="0" aria-label="Frame">
      </div>
      <div class="range-row">
        <div class="range-label"><span>Opacity Floor</span><span id="thresholdText"></span></div>
        <input id="threshold" type="range" min="0" max="100" value="0" aria-label="Opacity floor">
      </div>
      <div class="range-row">
        <div class="range-label"><span>Structure Opacity</span><span id="structureOpacityText"></span></div>
        <input id="structureOpacity" type="range" min="0" max="100" value="65" aria-label="Structure opacity">
      </div>
      <div class="range-row">
        <div class="range-label"><span>Heat Gain</span><span id="heatGainText"></span></div>
        <input id="heatGain" type="range" min="50" max="300" value="100" aria-label="Heat gain">
      </div>
      <label class="check-row"><input id="wireframeToggle" type="checkbox" checked> Object wireframe</label>
      <div class="readout">
        <div class="metric"><div class="label">Step</div><div class="value" id="step"></div></div>
        <div class="metric"><div class="label">Visible Voxels</div><div class="value" id="visible"></div></div>
        <div class="metric"><div class="label">StoneLab</div><div class="value" id="optimizedRuntime"></div></div>
        <div class="metric"><div class="label">Reference</div><div class="value" id="referenceRuntime"></div></div>
        <div class="metric"><div class="label">Speedup</div><div class="value" id="speedup"></div></div>
        <div class="metric"><div class="label" id="errorMetricLabel">Max Absolute Error</div><div class="value" id="errorText"></div></div>
        <div class="metric wide"><div class="label">Scenario</div><div class="value" id="scenarioDescription"></div></div>
      </div>
      <div class="legend">
        <div class="legend-bar"></div>
        <div class="legend-labels"><span id="legendMin"></span><span id="legendMax"></span></div>
      </div>
    </div>
  </aside>
  <script>
    const collection = {data};
    const queryCase = new URLSearchParams(window.location.search).get("case");
    const caseNames = collection.cases ? Object.keys(collection.cases) : [collection.config.scenario];
    const selectedCase = queryCase && caseNames.includes(queryCase) ? queryCase : caseNames[0];
    const demo = collection.cases ? collection.cases[selectedCase] : collection;
    const canvas = document.getElementById("scene");
    const gl = canvas.getContext("webgl2", {{ antialias: true }});
    if (!gl) throw new Error("WebGL2 is required for this viewer.");

    const frameInput = document.getElementById("frame");
    const thresholdInput = document.getElementById("threshold");
    const structureOpacityInput = document.getElementById("structureOpacity");
    const heatGainInput = document.getElementById("heatGain");
    const wireframeToggle = document.getElementById("wireframeToggle");
    const playButton = document.getElementById("play");
    const caseSelect = document.getElementById("caseSelect");
    const performance = demo.performance;
    const display = demo.display;
    let frameIndex = 0;
    let fieldMode = "optimized";
    let errorMode = "absolute";
    let heatGain = 1;
    let playing = true;
    let yaw = 0.9;
    let pitch = 0.5;
    // A close default distance combined with a yaw/pitch near the bounding
    // box's space diagonal (the old -0.75/0.55/3.1) puts the camera almost
    // exactly on that diagonal: every face's edges converge toward the near
    // and far corners, producing a 1-point-perspective "starburst" that
    // reads as visual noise instead of a recognizable 3D assembly. This
    // default keeps enough distance to stay a clean 3/4 view.
    let distance = 5.6;
    let dragging = false;
    let lastX = 0;
    let lastY = 0;
    let visibleCount = 0;

    for (const name of caseNames) {{
      const option = document.createElement("option");
      option.value = name;
      option.textContent = {{ electronics: "Electronics cooling", thermal_wave: "Thermal wave", convection: "Convection", thermal_stress: "Thermal stress" }}[name] || name;
      option.selected = name === selectedCase;
      caseSelect.appendChild(option);
    }}
    caseSelect.addEventListener("change", () => {{
      window.location.search = `?case=${{encodeURIComponent(caseSelect.value)}}`;
    }});

    const positions = new Float32Array(demo.geometry.positions.flat());
    // A perfectly regular voxel lattice produces strong moire/line artifacts
    // under perspective projection at most camera angles (every point lines
    // up with its neighbors along the view direction). A small deterministic
    // per-point jitter -- well under one grid cell, so it never misrepresents
    // which voxel is which -- breaks that alignment without visibly
    // distorting the geometry.
    function hash(i) {{
      const s = Math.sin(i * 12.9898 + 78.233) * 43758.5453;
      return s - Math.floor(s);
    }}
    {{
      const cellSize = 2 / Math.max(demo.grid.size - 1, 1);
      const jitter = cellSize * 0.45;
      for (let i = 0; i < positions.length; i++) {{
        positions[i] += (hash(i * 7 + 3) - 0.5) * jitter;
      }}
    }}
    // Deformed-geometry scenarios (thermal_stress) ship a per-frame
    // `displacement` offset alongside the usual color-field arrays; other
    // scenarios have none, and `renderPositions` then just stays an exact
    // copy of the static `positions` (skipped below, no per-frame cost).
    // `displacementExaggeration` visually amplifies real but tiny
    // simulation displacements to something actually visible -- standard
    // practice in engineering deformation plots (real FEA viewers do the
    // same), not a fabricated effect: the color field (stress) is never
    // touched by it, only the rendered position.
    const renderPositions = new Float32Array(positions);
    const materialIds = new Float32Array(demo.geometry.materials);
    const values = new Float32Array(demo.geometry.activeVoxels);
    const opacity = new Float32Array(demo.geometry.activeVoxels);
    const initialFrame = demo.frames[0];
    for (let i = 0; i < demo.geometry.activeVoxels; i++) {{
      const denom = Math.max(display.maxTemperature - display.minTemperature, 1e-9);
      const normalized = (initialFrame.optimized[i] - display.minTemperature) / denom;
      values[i] = initialFrame.optimized[i];
      opacity[i] = Math.max(0.34, Math.pow(Math.max(0, Math.min(1, normalized)), 0.7));
    }}

    document.getElementById("meta").innerHTML =
      `<span class="chip strong">${{demo.grid.size}}³ grid</span>` +
      `<span class="chip strong">${{demo.geometry.activeVoxels}} voxels</span>` +
      `<span class="chip strong">${{formatSpeedup(performance.speedup)}} speedup</span>` +
      Object.entries(demo.config)
        .map(([key, value]) => `<span class="chip">${{key}}: ${{value}}</span>`)
        .join("");
    document.getElementById("scenarioDescription").textContent = demo.features.scenarioDescription;
    frameInput.max = demo.frames.length - 1;

    const program = createProgram(gl, vertexShaderSource(), fragmentShaderSource());
    const wireframeProgram = createProgram(gl, wireframeVertexShaderSource(), wireframeFragmentShaderSource());
    gl.useProgram(program);
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);

    const positionBuffer = bindAttribute(gl, program, "aOffset", renderPositions, 3);
    const valueBuffer = bindAttribute(gl, program, "aValue", values, 1);
    const opacityBuffer = bindAttribute(gl, program, "aOpacity", opacity, 1);
    const materialBuffer = bindAttribute(gl, program, "aMaterial", materialIds, 1);
    gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, renderPositions, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, materialBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, materialIds, gl.STATIC_DRAW);
    const wireframeVao = gl.createVertexArray();
    gl.bindVertexArray(wireframeVao);

    const uniforms = {{
      projection: gl.getUniformLocation(program, "uProjection"),
      view: gl.getUniformLocation(program, "uView"),
      minValue: gl.getUniformLocation(program, "uMinValue"),
      maxValue: gl.getUniformLocation(program, "uMaxValue"),
      restValue: gl.getUniformLocation(program, "uRestValue"),
      pointSize: gl.getUniformLocation(program, "uPointSize"),
      mode: gl.getUniformLocation(program, "uMode")
    }};
    const wireframeUniforms = {{
      projection: gl.getUniformLocation(wireframeProgram, "uProjection"),
      view: gl.getUniformLocation(wireframeProgram, "uView")
    }};
    const wireframeBuffer = gl.createBuffer();
    const wireframeSegments = new Float32Array(demo.geometry.wireframeSegments);
    gl.bindBuffer(gl.ARRAY_BUFFER, wireframeBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, wireframeSegments, gl.STATIC_DRAW);
    const wireframeLocation = gl.getAttribLocation(wireframeProgram, "aPosition");
    gl.enableVertexAttribArray(wireframeLocation);
    gl.vertexAttribPointer(wireframeLocation, 3, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(vao);

    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    // Structural voxels are now rendered near-opaque (see the shader's
    // alpha floor), so writing depth lets near voxels properly occlude far
    // ones -- the geometry reads as a solid object instead of every layer
    // of the volume showing through every other layer as an X-ray haze.
    gl.depthMask(true);
    gl.clearColor(0.027, 0.039, 0.059, 1);

    function updateValues() {{
      const frame = demo.frames[frameIndex];
      const field = selectedField(frame);
      const min = fieldMode === "error"
        ? 0
        : demo.config.ambientTemperature + heatGain * (display.minTemperature - demo.config.ambientTemperature);
      const max = fieldMode === "error"
        ? Math.max(selectedGlobalErrorMax(), 1e-9)
        : demo.config.ambientTemperature + heatGain * (display.maxTemperature - demo.config.ambientTemperature);
      const floor = Number(thresholdInput.value) / 100;
      const structureOpacity = Number(structureOpacityInput.value) / 100;
      visibleCount = 0;
      for (let i = 0; i < field.length; i++) {{
        const normalized = max > min ? (field[i] - min) / (max - min) : 1;
        values[i] = field[i];
        const thermalOpacity = floor <= 0
          ? Math.max(0.28, Math.pow(normalized, 0.62))
          : smoothstep(floor, 1, normalized);
        opacity[i] = fieldMode === "error" ? thermalOpacity : Math.max(structureOpacity, thermalOpacity);
        visibleCount += opacity[i] > 0.04 ? 1 : 0;
      }}
      gl.bindBuffer(gl.ARRAY_BUFFER, valueBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, values, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, opacityBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, opacity, gl.DYNAMIC_DRAW);
      if (frame.displacement) {{
        const exaggeration = demo.features.displacementExaggeration || 1;
        for (let i = 0; i < demo.geometry.activeVoxels; i++) {{
          const [dx, dz, dy] = frame.displacement[i];
          renderPositions[i * 3] = positions[i * 3] + dx * exaggeration;
          renderPositions[i * 3 + 1] = positions[i * 3 + 1] + dz * exaggeration;
          renderPositions[i * 3 + 2] = positions[i * 3 + 2] + dy * exaggeration;
        }}
        gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
        gl.bufferData(gl.ARRAY_BUFFER, renderPositions, gl.DYNAMIC_DRAW);
      }}
      gl.uniform1f(uniforms.minValue, min);
      gl.uniform1f(uniforms.maxValue, max);
      // Heat gain scales (display - ambient), so ambient itself maps to
      // ambient regardless of gain -- it never needs the heatGain scaling
      // applied to min/max.
      gl.uniform1f(uniforms.restValue, demo.config.ambientTemperature);
      gl.uniform1i(uniforms.mode, fieldMode === "error" ? 1 : 0);
      updateReadout(frame, min, max);
    }}

    function selectedField(frame) {{
      if (fieldMode === "optimized") return applyHeatGain(frame.optimized);
      if (fieldMode === "reference") return applyHeatGain(frame.reference);
      return errorMode === "absolute" ? frame.absoluteError : frame.relativeError;
    }}
    function applyHeatGain(field) {{
      if (heatGain === 1) return field;
      const ambient = demo.config.ambientTemperature;
      return field.map((value) => ambient + heatGain * (value - ambient));
    }}
    function selectedErrorMax(frame) {{
      return errorMode === "absolute" ? frame.maxAbsoluteError : frame.maxRelativeError;
    }}
    function selectedGlobalErrorMax() {{
      return errorMode === "absolute" ? display.maxAbsoluteError : display.maxRelativeError;
    }}

    function updateReadout(frame, min, max) {{
      const errorLabel = errorMode === "absolute" ? "Max Absolute Error" : "Max Relative Error";
      document.getElementById("step").textContent = frame.step;
      document.getElementById("frameText").textContent = `${{frameIndex + 1}} / ${{demo.frames.length}}`;
      document.getElementById("thresholdText").textContent = `${{thresholdInput.value}}%`;
      document.getElementById("structureOpacityText").textContent = `${{structureOpacityInput.value}}%`;
      document.getElementById("heatGainText").textContent = `${{Math.round(heatGain * 100)}}%`;
      document.getElementById("visible").textContent = `${{visibleCount}}`;
      document.getElementById("optimizedRuntime").textContent = `${{formatMs(performance.optimizedMsPerStep)}} ms`;
      document.getElementById("referenceRuntime").textContent = `${{formatMs(performance.referenceMsPerStep)}} ms`;
      document.getElementById("speedup").textContent = formatSpeedup(performance.speedup);
      document.getElementById("errorMetricLabel").textContent = errorLabel;
      document.getElementById("errorText").textContent = formatError(selectedErrorMax(frame));
      document.getElementById("legendMin").textContent = fieldMode === "error" ? "0" : min.toFixed(2);
      document.getElementById("legendMax").textContent =
        fieldMode === "error" ? formatError(max) : max.toFixed(2);
    }}

    function render() {{
      resize();
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      const aspect = canvas.width / canvas.height;
      gl.useProgram(program);
      gl.bindVertexArray(vao);
      gl.uniformMatrix4fv(uniforms.projection, false, perspective(45 * Math.PI / 180, aspect, 0.1, 100));
      gl.uniformMatrix4fv(uniforms.view, false, orbitView(yaw, pitch, distance));
      gl.uniform1f(uniforms.pointSize, Math.max(3.0, Math.min(10.0, canvas.height / demo.grid.size * 0.72)));
      gl.drawArrays(gl.POINTS, 0, demo.geometry.activeVoxels);
      if (wireframeToggle.checked && wireframeSegments.length) {{
        gl.disable(gl.DEPTH_TEST);
        gl.useProgram(wireframeProgram);
        gl.bindVertexArray(wireframeVao);
        gl.uniformMatrix4fv(wireframeUniforms.projection, false, perspective(45 * Math.PI / 180, aspect, 0.1, 100));
        gl.uniformMatrix4fv(wireframeUniforms.view, false, orbitView(yaw, pitch, distance));
        gl.drawArrays(gl.LINES, 0, wireframeSegments.length / 3);
        gl.useProgram(program);
        gl.bindVertexArray(vao);
        gl.enable(gl.DEPTH_TEST);
      }}
      requestAnimationFrame(render);
    }}

    function resize() {{
      const dpr = Math.min(devicePixelRatio || 1, 2);
      const width = Math.floor(canvas.clientWidth * dpr);
      const height = Math.floor(canvas.clientHeight * dpr);
      if (canvas.width !== width || canvas.height !== height) {{
        canvas.width = width;
        canvas.height = height;
      }}
    }}

    function setButtonGroup(buttons, active) {{
      for (const [mode, button] of Object.entries(buttons)) {{
        button.classList.toggle("active", mode === active);
      }}
    }}

    playButton.addEventListener("click", () => {{
      playing = !playing;
      playButton.textContent = playing ? "Pause" : "Play";
    }});
    frameInput.addEventListener("input", () => {{
      frameIndex = Number(frameInput.value);
      playing = false;
      playButton.textContent = "Play";
      updateValues();
    }});
    thresholdInput.addEventListener("input", updateValues);
    structureOpacityInput.addEventListener("input", updateValues);
    heatGainInput.addEventListener("input", () => {{
      heatGain = Number(heatGainInput.value) / 100;
      updateValues();
    }});

    const fieldButtons = {{
      optimized: document.getElementById("optimizedMode"),
      reference: document.getElementById("referenceMode"),
      error: document.getElementById("errorModeButton")
    }};
    for (const [mode, button] of Object.entries(fieldButtons)) {{
      button.addEventListener("click", () => {{
        fieldMode = mode;
        setButtonGroup(fieldButtons, mode);
        updateValues();
      }});
    }}
    document.getElementById("absoluteMode").addEventListener("click", () => {{
      errorMode = "absolute";
      document.getElementById("absoluteMode").classList.add("active");
      document.getElementById("relativeMode").classList.remove("active");
      updateValues();
    }});
    document.getElementById("relativeMode").addEventListener("click", () => {{
      errorMode = "relative";
      document.getElementById("relativeMode").classList.add("active");
      document.getElementById("absoluteMode").classList.remove("active");
      updateValues();
    }});
    canvas.addEventListener("pointerdown", event => {{
      dragging = true;
      lastX = event.clientX;
      lastY = event.clientY;
      canvas.setPointerCapture(event.pointerId);
    }});
    canvas.addEventListener("pointermove", event => {{
      if (!dragging) return;
      yaw += (event.clientX - lastX) * 0.008;
      // Keep a tiny margin from the exact pole so lookAt has a stable up axis,
      // while still allowing practical top and bottom views.
      pitch = Math.max(-1.56, Math.min(1.56, pitch + (event.clientY - lastY) * 0.008));
      lastX = event.clientX;
      lastY = event.clientY;
    }});
    canvas.addEventListener("pointerup", () => {{ dragging = false; }});
    canvas.addEventListener("wheel", event => {{
      event.preventDefault();
      distance = Math.max(1.8, Math.min(9.0, distance + event.deltaY * 0.002));
    }}, {{ passive: false }});
    setInterval(() => {{
      if (!playing) return;
      frameIndex = (frameIndex + 1) % demo.frames.length;
      frameInput.value = frameIndex;
      updateValues();
    }}, 180);

    updateValues();
    render();

    function vertexShaderSource() {{
      return `#version 300 es
      precision highp float;
      in vec3 aOffset;
      in float aValue;
      in float aOpacity;
      in float aMaterial;
      uniform mat4 uProjection;
      uniform mat4 uView;
      uniform float uMinValue;
      uniform float uMaxValue;
      uniform float uRestValue;
      uniform float uPointSize;
      uniform int uMode;
      out vec4 vColor;
      // The heat ramp itself (cool blue through white-hot). Deliberately has
      // no near-black/near-background entry: at heat=0 this function is
      // never sampled directly in the temperature view (see materialColor
      // below) -- a near-black "cold" swatch on a near-black canvas is what
      // made every unheated voxel (i.e. most of the geometry, most of the
      // time) invisible.
      vec3 heatRamp(float t) {{
        t = clamp(pow(t, 0.82), 0.0, 1.0);
        vec3 c1 = vec3(0.114, 0.306, 0.847);
        vec3 c2 = vec3(0.031, 0.569, 0.698);
        vec3 c3 = vec3(0.086, 0.639, 0.290);
        vec3 c4 = vec3(0.980, 0.800, 0.082);
        vec3 c5 = vec3(0.976, 0.451, 0.086);
        vec3 c6 = vec3(1.000, 1.000, 1.000);
        float x = t * 5.0;
        if (x < 1.0) return mix(c1, c2, x);
        if (x < 2.0) return mix(c2, c3, x - 1.0);
        if (x < 3.0) return mix(c3, c4, x - 2.0);
        if (x < 4.0) return mix(c4, c5, x - 3.0);
        return mix(c5, c6, x - 4.0);
      }}
      // A visible-at-ambient structural tint per material id, so the
      // geometry itself (housing/blades/hub, base/fins/chip, shell/ribs/
      // fluid) reads as a real 3D object before any heat is applied, not
      // just a glow with nothing around it.
      vec3 materialColor(float material) {{
        if (material == 1.0) return vec3(0.42, 0.48, 0.58);
        if (material == 2.0) return vec3(0.58, 0.64, 0.74);
        if (material == 3.0) return vec3(0.70, 0.56, 0.42);
        if (material == 4.0) return vec3(0.33, 0.55, 0.64);
        return vec3(0.45, 0.49, 0.55);
      }}
      void main() {{
        float denom = max(uMaxValue - uMinValue, 1e-9);
        float heat = clamp((aValue - uMinValue) / denom, 0.0, 1.0);
        vec3 color;
        float alpha;
        if (uMode == 0) {{
          // Temperature view: start from the material's own structural
          // color and only fade toward the hot ramp as a cell moves away
          // from *ambient*, not away from heat=0. Scenarios that only ever
          // heat up from ambient (electronics, the exchanger, ...) have
          // ambient sitting at the bottom of the display range, so this is
          // equivalent to the old heat-based blend for them. But a
          // symmetric oscillation (the thermal wave) has ambient sitting at
          // the *middle* of the range (heat ~= 0.5) -- blending on raw heat
          // there made every near-ambient cell (i.e. most of the object,
          // most of the time) render as a strongly-tinted "active" color
          // instead of the neutral structural one, which is what actually
          // produced a uniformly-tinted-looking object with only the true
          // extremes reading as distinct.
          float restHeat = clamp((uRestValue - uMinValue) / denom, 0.0, 1.0);
          float restSpan = max(max(restHeat, 1.0 - restHeat), 1e-6);
          float disturbance = clamp(abs(heat - restHeat) / restSpan, 0.0, 1.0);
          color = mix(materialColor(aMaterial), heatRamp(heat), smoothstep(0.05, 0.85, disturbance));
          alpha = mix(0.82, 0.98, disturbance) * aOpacity;
        }} else {{
          // Error view: zero error should be genuinely invisible so only
          // real discrepancies stand out, so this keeps the old low floor.
          color = heatRamp(heat);
          alpha = mix(0.18, 0.94, heat) * aOpacity;
        }}
        gl_Position = uProjection * uView * vec4(aOffset, 1.0);
        gl_PointSize = uPointSize / max(gl_Position.w * 0.34, 0.55);
        vColor = vec4(color, alpha);
      }}`;
    }}
    function fragmentShaderSource() {{
      return `#version 300 es
      precision highp float;
      in vec4 vColor;
      out vec4 outColor;
      void main() {{
        vec2 p = gl_PointCoord * 2.0 - 1.0;
        float r = dot(p, p);
        if (r > 1.0) discard;
        if (vColor.a <= 0.0) discard;
        float edge = smoothstep(1.0, 0.55, r);
        outColor = vec4(vColor.rgb, vColor.a * edge);
      }}`;
    }}
    function wireframeVertexShaderSource() {{
      return `#version 300 es
      precision highp float;
      in vec3 aPosition;
      uniform mat4 uProjection;
      uniform mat4 uView;
      void main() {{ gl_Position = uProjection * uView * vec4(aPosition, 1.0); }}`;
    }}
    function wireframeFragmentShaderSource() {{
      return `#version 300 es
      precision highp float;
      out vec4 outColor;
      void main() {{ outColor = vec4(0.72, 0.80, 0.88, 0.12); }}`;
    }}
    function createProgram(gl, vertexSource, fragmentSource) {{
      const vertex = compileShader(gl, gl.VERTEX_SHADER, vertexSource);
      const fragment = compileShader(gl, gl.FRAGMENT_SHADER, fragmentSource);
      const program = gl.createProgram();
      gl.attachShader(program, vertex);
      gl.attachShader(program, fragment);
      gl.linkProgram(program);
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
      return program;
    }}
    function compileShader(gl, type, source) {{
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      return shader;
    }}
    function bindAttribute(gl, program, name, data, size) {{
      const location = gl.getAttribLocation(program, name);
      const buffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(location);
      gl.vertexAttribPointer(location, size, gl.FLOAT, false, 0, 0);
      return buffer;
    }}
    function smoothstep(edge0, edge1, x) {{
      const t = Math.max(0, Math.min(1, (x - edge0) / Math.max(edge1 - edge0, 1e-9)));
      return t * t * (3 - 2 * t);
    }}
    function perspective(fovy, aspect, near, far) {{
      const f = 1 / Math.tan(fovy / 2);
      const nf = 1 / (near - far);
      return new Float32Array([
        f / aspect, 0, 0, 0,
        0, f, 0, 0,
        0, 0, (far + near) * nf, -1,
        0, 0, 2 * far * near * nf, 0
      ]);
    }}
    function orbitView(yaw, pitch, radius) {{
      const eye = [
        radius * Math.sin(yaw) * Math.cos(pitch),
        radius * Math.sin(pitch),
        radius * Math.cos(yaw) * Math.cos(pitch)
      ];
      return lookAt(eye, [0, 0, 0], [0, 1, 0]);
    }}
    function lookAt(eye, center, up) {{
      const z = normalize([eye[0]-center[0], eye[1]-center[1], eye[2]-center[2]]);
      const x = normalize(cross(up, z));
      const y = cross(z, x);
      return new Float32Array([
        x[0], y[0], z[0], 0,
        x[1], y[1], z[1], 0,
        x[2], y[2], z[2], 0,
        -dot(x, eye), -dot(y, eye), -dot(z, eye), 1
      ]);
    }}
    function cross(a, b) {{
      return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
    }}
    function dot(a, b) {{ return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }}
    function normalize(v) {{
      const l = Math.hypot(v[0], v[1], v[2]) || 1;
      return [v[0]/l, v[1]/l, v[2]/l];
    }}
    function formatError(value) {{
      if (errorMode === "relative") return `${{(100 * value).toExponential(3)}}%`;
      return value.toExponential(3);
    }}
    function formatMs(value) {{
      if (value < 0.01) return value.toExponential(2);
      if (value < 10) return value.toFixed(3);
      return value.toFixed(1);
    }}
    function formatSpeedup(value) {{
      if (value === null || value === undefined) return "n/a";
      if (value >= 1000) return `${{value.toExponential(2)}}x`;
      if (value >= 10) return `${{value.toFixed(1)}}x`;
      return `${{value.toFixed(2)}}x`;
    }}
  </script>
</body>
</html>
"""


def _normalize_positions(coords: np.ndarray, size: int) -> list[list[float]]:
    scale = 2.0 / max(size - 1, 1)
    return [[float(x * scale - 1), float(z * scale - 1), float(y * scale - 1)] for z, y, x in coords]


def _wireframe_segments(active: np.ndarray, material: np.ndarray, size: int) -> list[float]:
    """Build object and material-interface edges from the voxel geometry."""

    edge_counts: dict[tuple[tuple[int, int, int], tuple[int, int, int]], int] = {}
    directions = ((0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0))
    for dz, dy, dx in directions:
        neighbor = np.zeros_like(active)
        source = (
            slice(max(0, -dz), min(size, size - dz)),
            slice(max(0, -dy), min(size, size - dy)),
            slice(max(0, -dx), min(size, size - dx)),
        )
        target = (
            slice(max(0, dz), min(size, size + dz)),
            slice(max(0, dy), min(size, size + dy)),
            slice(max(0, dx), min(size, size + dx)),
        )
        neighbor[target] = active[source]
        neighbor_material = np.zeros_like(material)
        neighbor_material[target] = material[source]
        exposed = active & (~neighbor | (material != neighbor_material))
        for z, y, x in np.argwhere(exposed):
            z0, z1 = int(z), int(z) + 1
            y0, y1 = int(y), int(y) + 1
            x0, x1 = int(x), int(x) + 1
            if dx:
                plane = x1 if dx > 0 else x0
                face = ((z0, y0, plane), (z0, y1, plane), (z1, y1, plane), (z1, y0, plane))
            elif dy:
                plane = y1 if dy > 0 else y0
                face = ((z0, plane, x0), (z1, plane, x0), (z1, plane, x1), (z0, plane, x1))
            else:
                plane = z1 if dz > 0 else z0
                face = ((plane, y0, x0), (plane, y0, x1), (plane, y1, x1), (plane, y1, x0))
            for index in range(4):
                edge = tuple(sorted((face[index], face[(index + 1) % 4])))
                edge_counts[edge] = edge_counts.get(edge, 0) + 1

    scale = 2.0 / max(size - 1, 1)
    segments: list[float] = []
    for (a, b), count in edge_counts.items():
        if count != 1:
            continue
        for z, y, x in (a, b):
            segments.extend((x * scale - 1, z * scale - 1, y * scale - 1))
    return segments


def _materials(material: np.ndarray, coords: np.ndarray) -> list[int]:
    return [int(material[z, y, x]) for z, y, x in coords]


def _material_properties(
    material: np.ndarray, scenario: str
) -> tuple[np.ndarray, np.ndarray, dict[str, dict[str, float]]]:
    """Return conductivity and volumetric heat capacity fields for each case."""

    heat_capacity = np.ones(material.shape, dtype=np.float64)
    if scenario == "thermal_wave":
        # The scenario is described as an *insulated* rod -- the analytical
        # comparison in stonelab.reference assumes the wave only ever
        # travels along one axis. The solver has no true zero-conductivity
        # "vacuum": `conductivity` must be strictly positive (see
        # `_coerce_optional_field`'s positive=True check), so insulation is
        # approximated with a conductivity low enough that the harmonic-mean
        # face flux (see Heat3D.step) into it is negligible.
        #
        # This was previously left at the same 0.1 "background" value the
        # electronics scenario uses for air -- fine there, but here it made
        # the rod's sides a real heat sink. At the demo's actual thickness
        # (half_width=2, a 5x5 cross-section) that sink dominates: measured
        # directly against the exact 1D solution, the wave's amplitude at
        # depth 8 was 0.57 versus the true 3.74 (an 85% shortfall), and by
        # depth 15 -- most of the rod's own length -- it had decayed to 0.05
        # versus 1.11, i.e. nothing left to see. That is the actual
        # "nothing is happening" bug, not a rendering issue: the field
        # itself carried almost no signal past the driven face. 1e-4
        # recovers the correct 1D decay/phase-lag curve to within normal
        # discretization error (verified against thermal_wave_analytical).
        conductivity = np.full(material.shape, 1e-4, dtype=np.float64)
        properties = {"rod": {"conductivity": THERMAL_WAVE_ALPHA, "volumetricHeatCapacity": 1.0}}
        conductivity[material == 1] = properties["rod"]["conductivity"]
        heat_capacity[material == 1] = properties["rod"]["volumetricHeatCapacity"]
    elif scenario == "convection":
        # Uniform diffusivity everywhere (fluid and both plates alike) --
        # matches how CONVECTION_RAYLEIGH_NUMBER was actually calibrated
        # (a single diffusivity/viscosity pair, see the module-level
        # comment on the CONVECTION_* constants). Material ids 1/2/3 here
        # mean fluid/hot-plate/cold-plate (see `rayleigh_benard_assembly`),
        # not electronics' base/fins/chip -- they must not fall through to
        # that branch's very different property values below.
        conductivity = np.full(material.shape, CONVECTION_DIFFUSIVITY, dtype=np.float64)
        properties = {"fluid": {"conductivity": CONVECTION_DIFFUSIVITY, "volumetricHeatCapacity": 1.0}}
    else:
        conductivity = np.full(material.shape, 0.1, dtype=np.float64)
        properties = {
            "base": {"conductivity": 3.2, "volumetricHeatCapacity": 4.0},
            "fins": {"conductivity": 3.75, "volumetricHeatCapacity": 3.0},
            "chip": {"conductivity": 0.7, "volumetricHeatCapacity": 2.0},
        }
        conductivity[material == 1] = properties["base"]["conductivity"]
        heat_capacity[material == 1] = properties["base"]["volumetricHeatCapacity"]
        conductivity[material == 2] = properties["fins"]["conductivity"]
        heat_capacity[material == 2] = properties["fins"]["volumetricHeatCapacity"]
        conductivity[material == 3] = properties["chip"]["conductivity"]
        heat_capacity[material == 3] = properties["chip"]["volumetricHeatCapacity"]
    return conductivity, heat_capacity, properties


def _sparse_reference_step(
    temperature: np.ndarray,
    config: Heat3DConfig,
    *,
    coords: np.ndarray,
    alpha: np.ndarray,
    source: np.ndarray,
    fixed_mask: np.ndarray,
    fixed_temperature: np.ndarray,
) -> np.ndarray:
    out = temperature.copy()
    for z, y, x in coords:
        if fixed_mask[z, y, x]:
            out[z, y, x] = fixed_temperature[z, y, x]
            continue

        center = temperature[z, y, x]
        left = _sample_insulated(temperature, z, y, x - 1)
        right = _sample_insulated(temperature, z, y, x + 1)
        up = _sample_insulated(temperature, z, y - 1, x)
        down = _sample_insulated(temperature, z, y + 1, x)
        back = _sample_insulated(temperature, z - 1, y, x)
        front = _sample_insulated(temperature, z + 1, y, x)
        laplacian = (
            (right - 2 * center + left) / config.dx**2
            + (down - 2 * center + up) / config.dy**2
            + (front - 2 * center + back) / config.dz**2
        )
        out[z, y, x] = center + config.dt * alpha[z, y, x] * laplacian + config.dt * source[z, y, x]

    out[fixed_mask] = fixed_temperature[fixed_mask]
    return out


def _sample_insulated(volume: np.ndarray, z: int, y: int, x: int) -> float:
    depth, rows, cols = volume.shape
    return float(
        volume[
            min(max(z, 0), depth - 1),
            min(max(y, 0), rows - 1),
            min(max(x, 0), cols - 1),
        ]
    )


def _round_values(volume: np.ndarray, coords: np.ndarray) -> list[float]:
    return np.round(volume[coords[:, 0], coords[:, 1], coords[:, 2]], 5).tolist()


def _round_displacement(
    displacement: tuple[np.ndarray, np.ndarray, np.ndarray], coords: np.ndarray, size: int
) -> list[list[float]]:
    """Per-voxel displacement, scaled and axis-ordered to match
    `_normalize_positions`'s `[x, z, y]` render-position layout, so the
    viewer can add it directly onto the static base positions. Only the
    *scale* factor matters here (not the `-1` shift `_normalize_positions`
    applies) since this is an offset, not an absolute position.
    """

    scale = 2.0 / max(size - 1, 1)
    uz, uy, ux = displacement
    z, y, x = coords[:, 0], coords[:, 1], coords[:, 2]
    offsets = np.stack([ux[z, y, x], uz[z, y, x], uy[z, y, x]], axis=1) * scale
    return np.round(offsets, 6).tolist()


def _relative_error(absolute_error: np.ndarray, reference: np.ndarray) -> np.ndarray:
    reference_scale = max(float(np.max(np.abs(reference))), 1.0)
    denominator = np.maximum(np.abs(reference), reference_scale * 1e-6)
    return absolute_error / denominator


def _ns_per_step_to_ms(total_ns: int, steps: int) -> float:
    return total_ns / steps / 1_000_000 if steps > 0 else 0.0


def _steps_per_second(ms_per_step: float) -> float:
    return 1000 / ms_per_step if ms_per_step > 0 else 0.0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a rotatable 3D thermal volume viewer.")
    parser.add_argument("--output", default="artifacts/heat3d_volume.html")
    parser.add_argument("--size", type=int, default=28)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--sample-every", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--dt", type=float, default=None)
    parser.add_argument("--ambient-temperature", type=float, default=22.0)
    parser.add_argument("--source-strength", type=float, default=10.0)
    parser.add_argument("--backend", choices=["numpy", "torch"], default="numpy")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--render-stride", type=int, default=1)
    parser.add_argument(
        "--scenario",
        choices=["electronics", "thermal_wave", "convection", "thermal_stress", "all"],
        default="electronics",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
