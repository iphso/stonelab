from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ThermalAssembly:
    """Structured-grid geometry, material, and boundary-condition data for a
    thermal scenario. Shared by electronics cooling, the thermal-wave rod,
    and Rayleigh-Benard convection -- see each `*_assembly()` function
    below for what its fields mean in that scenario specifically."""

    active: np.ndarray
    cold_plate: np.ndarray
    chip: np.ndarray
    alpha: np.ndarray
    material: np.ndarray
    ambient_temperature: float
    source_strength: float
    fluid_mask: np.ndarray | None = None
    inlet_temperature: float | None = None
    # A second pinned-temperature mask, additional to `cold_plate`, for
    # scenarios that need two independently-pinned regions at different
    # temperatures (Rayleigh-Benard's hot floor and cold ceiling) rather
    # than one plate pinned to `ambient_temperature`. `delta_temperature`
    # sets how far the two plates sit from `ambient_temperature` (each by
    # half of it); both default to leaving every earlier scenario's
    # single-plate-at-ambient behavior unchanged.
    hot_plate: np.ndarray | None = None
    delta_temperature: float = 0.0

    @property
    def fixed_mask(self) -> np.ndarray:
        fluid = self.fluid_mask if self.fluid_mask is not None else np.zeros_like(self.active)
        hot = self.hot_plate if self.hot_plate is not None else np.zeros_like(self.active)
        return ~self.active | (self.cold_plate & ~fluid) | (hot & ~fluid)

    @property
    def fixed_temperature(self) -> np.ndarray:
        values = np.full(self.active.shape, self.ambient_temperature, dtype=np.float64)
        values[self.cold_plate] = self.ambient_temperature - self.delta_temperature / 2
        if self.hot_plate is not None:
            values[self.hot_plate] = self.ambient_temperature + self.delta_temperature / 2
        return values

    @property
    def source(self) -> np.ndarray:
        values = np.zeros(self.active.shape, dtype=np.float64)
        values[self.chip] = self.source_strength
        return values

    def initial_temperature(self, *, dtype: np.dtype = np.dtype(np.float64)) -> np.ndarray:
        # The channel starts filled with ambient fluid; the inlet introduces the
        # warmer stream over time when the transport model is advanced.
        return np.full(self.active.shape, self.ambient_temperature, dtype=dtype)


def electronics_cooling_assembly(
    size: int,
    *,
    ambient_temperature: float = 22.0,
    source_strength: float = 10.0,
) -> ThermalAssembly:
    """Create a chip, base plate, fin stack, and cold mount on a cubic grid."""

    if size < 16:
        raise ValueError("size must be at least 16")

    z, y, x = np.mgrid[0:size, 0:size, 0:size]
    active = np.zeros((size, size, size), dtype=bool)
    material = np.zeros((size, size, size), dtype=np.int8)

    base_z = slice(2, max(5, size // 5))
    base_xy = (x >= size * 0.12) & (x <= size * 0.88) & (y >= size * 0.12) & (y <= size * 0.88)
    base = (z >= base_z.start) & (z < base_z.stop) & base_xy
    active |= base
    material[base] = 1

    fin_width = max(1, size // 18)
    fin_z0 = base_z.stop
    fin_z1 = int(size * 0.86)
    for fx in np.linspace(size * 0.22, size * 0.78, 5):
        fin = (
            (np.abs(x - int(round(fx))) <= fin_width)
            & (y >= size * 0.16)
            & (y <= size * 0.84)
            & (z >= fin_z0)
            & (z <= fin_z1)
        )
        active |= fin
        material[fin] = 2

    chip = (
        (z >= 0)
        & (z < max(2, size // 9))
        & (x >= size * 0.36)
        & (x <= size * 0.64)
        & (y >= size * 0.36)
        & (y <= size * 0.64)
    )
    active |= chip
    material[chip] = 3

    cold_plate = active & (z >= fin_z1 - 1) & (y >= size * 0.12) & (y <= size * 0.88)
    alpha = np.full((size, size, size), 0.15, dtype=np.float64)
    alpha[material == 1] = 0.8
    alpha[material == 2] = 1.25
    alpha[material == 3] = 0.35

    return ThermalAssembly(
        active=active,
        cold_plate=cold_plate,
        chip=chip,
        alpha=alpha,
        material=material,
        ambient_temperature=ambient_temperature,
        source_strength=source_strength,
    )


def thermal_wave_assembly(
    size: int,
    *,
    ambient_temperature: float = 20.0,
    source_strength: float = 0.0,
) -> ThermalAssembly:
    """Create a slender rod driven at one end by an oscillating temperature.

    No advection, no volumetric source, no complex geometry: a uniform
    insulated rod with a single face whose *temperature* (not heat flux) is
    driven sinusoidally by the caller each step. This is the classic
    periodic heat-conduction problem -- the same physics behind why deep
    soil, wine cellars, and building thermal mass lag and damp a surface
    temperature cycle -- and it has an exact closed-form solution for a
    semi-infinite solid:

        T(x, t) = ambient + amplitude * exp(-x/delta) * cos(omega*t - x/delta)

    where delta = sqrt(2*alpha/omega) is the penetration depth. That makes
    it possible to validate the solver against real ground truth instead of
    only against itself, which no other scenario in this codebase can do.
    `source_strength` is accepted only for interface consistency with the
    other scenarios' assembly functions; it is unused here.

    The `cold_plate` field is repurposed to mark the driven face (the mask
    of cells whose temperature the caller overwrites each step) rather than
    a literal cold plate -- it plugs into `ThermalAssembly.fixed_mask`'s
    existing `~active | cold_plate` logic without needing a new field.
    """

    if size < 12:
        raise ValueError("size must be at least 12")

    # `size` is also the rod's length (it spans the full z range). A
    # periodic thermal wave decays by a factor of e^(2*pi) (~535x) per
    # spatial wavelength -- there is no parameter choice that avoids this,
    # it is inherent to the diffusion equation's periodic solutions. A rod
    # much longer than the penetration depth (see `stonelab.reference
    # .thermal_wave_penetration_depth`) is therefore mostly inert padding:
    # only the portion within roughly 2 penetration depths of the driven
    # face ever shows meaningful variation. Callers should size the rod to
    # roughly 2x the penetration depth implied by their chosen alpha/period
    # (heat3d_volume.py's THERMAL_WAVE_* constants), not just pick a large
    # grid for resolution's sake -- the old default (size=48 against a
    # ~5.8-cell penetration depth) left ~80% of the rod inert, which read
    # as "a uniformly warm rod with one end flashing," not as a wave.
    z, y, x = np.mgrid[0:size, 0:size, 0:size]
    center = (size - 1) / 2
    half_width = max(2, int(size * 0.10))
    cross_section = (np.abs(x - center) <= half_width) & (np.abs(y - center) <= half_width)
    active = np.broadcast_to(cross_section, (size, size, size)).copy()

    material = np.zeros((size, size, size), dtype=np.int8)
    material[active] = 1

    driven_face = active & (z == 0)
    chip = np.zeros_like(active)
    alpha = np.full((size, size, size), 0.1, dtype=np.float64)
    alpha[material == 1] = 1.0

    return ThermalAssembly(
        active=active,
        cold_plate=driven_face,
        chip=chip,
        alpha=alpha,
        material=material,
        ambient_temperature=ambient_temperature,
        source_strength=0.0,
        fluid_mask=None,
        inlet_temperature=None,
    )


def rayleigh_benard_assembly(
    size: int,
    *,
    ambient_temperature: float = 20.0,
    delta_temperature: float = 40.0,
    source_strength: float = 0.0,
) -> ThermalAssembly:
    """A box of fluid between a fixed hot floor and fixed cold ceiling.

    Unlike every other scenario, this one is not driven by diffusion or a
    hand-specified velocity field: the caller couples this assembly to
    `stonelab.flow.NavierStokes3D` (via `stonelab.convection.convection_step`)
    so the fluid's own buoyancy-driven motion carries the heat -- real
    convection, solved for, not prescribed. `chip`/`source_strength` are
    accepted only for interface consistency with the other assembly
    functions; there is no volumetric heating here, only the two plates.

    The floor and ceiling are solid (excluded from `fluid_mask`) so they
    hold their pinned temperatures rather than advecting; everything
    between them is fluid. `size` must be large enough for a convection
    roll (which needs real width, not just height) to be visible: at least
    a handful of cells between the plates.
    """

    if size < 16:
        raise ValueError("size must be at least 16")

    shape = (size, size, size)
    z, _, _ = np.mgrid[0:size, 0:size, 0:size]
    active = np.ones(shape, dtype=bool)
    hot_plate = z == 0
    cold_plate = z == size - 1
    fluid_mask = ~(hot_plate | cold_plate)

    material = np.ones(shape, dtype=np.int8)
    material[hot_plate] = 2
    material[cold_plate] = 3

    chip = np.zeros(shape, dtype=bool)
    alpha = np.full(shape, 0.1, dtype=np.float64)

    return ThermalAssembly(
        active=active,
        cold_plate=cold_plate,
        chip=chip,
        alpha=alpha,
        material=material,
        ambient_temperature=ambient_temperature,
        source_strength=0.0,
        fluid_mask=fluid_mask,
        inlet_temperature=None,
        hot_plate=hot_plate,
        delta_temperature=delta_temperature,
    )


@dataclass(frozen=True)
class ThermalStressBar:
    """A vertical bar clamped at its base, heated unevenly across its
    cross-section -- the classic thermal-bending setup (the same physics
    that warps a bimetallic strip, or an unevenly-heated PCB or bracket).

    Deliberately does not reuse `ThermalAssembly`: there is no heat
    diffusion here at all (`temperature` is a fixed, prescribed field, not
    something `Heat3D` evolves), and the boundary condition that matters
    is `structural_fixed_mask` (a mechanical clamp, for
    `elastic.LinearThermoelastic3D`), not a thermal one. Reusing the same
    dataclass for a genuinely different physics problem would mean either
    dead fields or misleading ones.
    """

    active: np.ndarray
    material: np.ndarray
    structural_fixed_mask: np.ndarray
    temperature: np.ndarray
    ambient_temperature: float


def thermal_stress_bar_assembly(
    size: int,
    *,
    ambient_temperature: float = 20.0,
    delta_temperature: float = 90.0,
) -> ThermalStressBar:
    """A square-cross-section bar, clamped at its base (z=0), with one
    side of its cross-section held `delta_temperature` above the other.

    This is a real, if approximate, use of `elastic.LinearThermoelastic3D`:
    the base clamp is exact (a genuinely clamped boundary, which that
    solver validates exactly), but the bar's other five faces rely on its
    documented zero-gradient free-surface approximation, not an exact
    traction-free condition -- see that module's docstring. Confirmed
    directly (not assumed) that this specific configuration -- one full
    face clamped, everything else nominally free -- relaxes to a stable,
    bounded bend rather than the edge/corner instability that motivated
    scoping that limitation in the first place.
    """

    if size < 16:
        raise ValueError("size must be at least 16")

    shape = (size, size, size)
    z, y, x = np.mgrid[0:size, 0:size, 0:size]
    center = (size - 1) / 2
    half_width = max(3, int(size * 0.22))
    cross_section = (np.abs(x - center) <= half_width) & (np.abs(y - center) <= half_width)
    active = np.broadcast_to(cross_section, shape).copy()

    material = np.zeros(shape, dtype=np.int8)
    material[active] = 1

    structural_fixed_mask = active & (z == 0)

    temperature = np.full(shape, ambient_temperature, dtype=np.float64)
    hot_side = active & (x > center)
    temperature[hot_side] = ambient_temperature + delta_temperature

    return ThermalStressBar(
        active=active,
        material=material,
        structural_fixed_mask=structural_fixed_mask,
        temperature=temperature,
        ambient_temperature=ambient_temperature,
    )


# Thermal properties of the EM validation suite's materials, by `em.Material.name`: conductivity
# W/(m K) and volumetric heat capacity J/(m^3 K). A material missing here takes no part in heat
# flow (FieldHeating.active): air in a cavity convects, which a conduction solver can't model.
THERMAL_PROPERTIES: dict[str, tuple[float, float]] = {
    "ptfe": (0.25, 2.2e6),
    "alumina": (30.0, 3.4e6),  # 96% alumina: k ~ 25-35 W/(m K), rho c_p ~ 3900 kg/m^3 * 880 J/(kg K)
}
PTFE_CONDUCTIVITY, PTFE_VOLUMETRIC_HEAT_CAPACITY = THERMAL_PROPERTIES["ptfe"]
# Where a material stops being the solid the model treats it as: deg C, and what happens there.
MATERIAL_LIMITS: dict[str, tuple[float, str]] = {
    "ptfe": (327.0, "melts"),
    "alumina": (2072.0, "melts"),
}
# Inactive cells: next to nothing, so no heat crosses into them (they are pinned at ambient, and
# flux into a pinned cell would vanish from the energy balance). Heat3D needs k > 0.
INACTIVE_CONDUCTIVITY = 1e-9


@dataclass(frozen=True)
class FieldHeating:
    """A heat problem whose source is a field another solver computed: absorbed EM power as
    Heat3D's `source` (K/s), over conductivity and capacity fields, in SI units on a grid of
    spacing `dx, dy, dz` (m). Heat flows in `active` cells only (the rest are pinned at ambient);
    the walls are insulated, so the heat stored is exactly the absorbed power times time -- the
    check every backend has to pass."""

    dx: float
    dy: float
    dz: float
    conductivity: np.ndarray
    volumetric_heat_capacity: np.ndarray
    source: np.ndarray
    absorbed_power: float
    ambient_temperature: float
    #: the EM materials and drive behind `source`, per cell, so a live solver (the browser's
    #: FdtdSolver) can recompute the field: relative permittivity, loss tangent at `frequency`
    #: (Hz) -- a conductivity is converted there, so a live solver sweeping the drive has
    #: constant-loss-tangent semantics (Palace's), not constant conductivity
    permittivity: np.ndarray | None = None
    loss_tangent: np.ndarray | None = None
    frequency: float | None = None
    #: cells in the heat solve (default: all) and each cell's material index
    active: np.ndarray | None = None
    material: np.ndarray | None = None
    #: resonances solvers found for this geometry: dicts of solver, frequency (Hz), q
    modes: tuple[dict, ...] = ()
    #: where each heated material stops being the solid the model assumes: dicts of material
    #: (name), index (its `material` value), celsius, what (e.g. "melts")
    limits: tuple[dict, ...] = ()

    @property
    def shape(self) -> tuple[int, ...]:
        return self.source.shape

    @property
    def active_mask(self) -> np.ndarray:
        return np.ones(self.shape, dtype=bool) if self.active is None else self.active

    @property
    def alpha(self) -> np.ndarray:
        return self.conductivity / self.volumetric_heat_capacity

    @property
    def cell_volume(self) -> float:
        return self.dx * self.dy * self.dz

    def initial_temperature(self, *, dtype: np.dtype = np.dtype(np.float64)) -> np.ndarray:
        return np.full(self.shape, self.ambient_temperature, dtype=dtype)


def field_heating(
    problem,
    mode,
    *,
    power: float,
    ambient_temperature: float = 20.0,
    thermal: dict[str, tuple[float, float]] = THERMAL_PROPERTIES,
    modes: tuple[dict, ...] = (),
) -> FieldHeating:
    """Any EM solver's mode (`stonelab.em` Problem + Mode with a sampled field) driven to absorb
    `power` W, as a heat problem on the field's sample grid (which must have cubic cells for a
    live FDTD to reuse it). Materials in `thermal` conduct heat; the rest are inactive and must
    be lossless, or their share of the power would vanish."""

    from stonelab.em import EPS0, coupling

    if mode.field is None:
        raise ValueError("the mode has no sampled field; request one with Eigenmodes(sample=...)")
    grid = mode.field.grid
    index = problem.material_index(grid)
    materials = problem.materials
    f = mode.frequency
    for m in materials:
        if m.name not in thermal and not m.pec and m.effective_conductivity(f) > 0:
            raise ValueError(f"{m.name} absorbs power but has no thermal properties; add it to `thermal`")
    in_heat = np.array([m.name in thermal and not m.pec for m in materials])
    k = np.array([thermal[m.name][0] if m.name in thermal else INACTIVE_CONDUCTIVITY for m in materials])[index]
    capacity = np.array([thermal[m.name][1] if m.name in thermal else 1.0 for m in materials])[index]
    eps = np.array([1.0 if m.pec else m.permittivity for m in materials])[index]
    tan_delta = np.array([0.0 if m.pec else m.effective_conductivity(f) / (2 * math.pi * f * EPS0 * m.permittivity) for m in materials])[index]
    dx, dy, dz = grid.spacing
    return FieldHeating(
        dx=dx,
        dy=dy,
        dz=dz,
        conductivity=k,
        volumetric_heat_capacity=capacity,
        source=coupling.absorbed_heat_source(problem, mode, power, capacity),
        absorbed_power=power,
        ambient_temperature=ambient_temperature,
        permittivity=eps,
        loss_tangent=tan_delta,
        frequency=f,
        active=in_heat[index],
        material=index.astype(np.float64),
        modes=modes,
        limits=tuple(
            {"material": m.name, "index": i, "celsius": MATERIAL_LIMITS[m.name][0], "what": MATERIAL_LIMITS[m.name][1]}
            for i, m in enumerate(materials)
            if m.name in MATERIAL_LIMITS and in_heat[i]
        ),
    )


def microwave_cavity_heating(
    size: int = 20,
    *,
    power: float = 5.0,
    ambient_temperature: float = 20.0,
) -> FieldHeating:
    """The PTFE-filled cavity of the EM validation suite (`stonelab.em.validation`,
    cavity_ptfe_lossy: 100 x 60 x 80 mm, eps_r 2.1, tan(delta) 1e-3) with its TE101 mode driven to
    absorb `power` W. The source is that mode's closed-form loss density (`stonelab.em.coupling`),
    so it needs no EM solver; `loaded_block_heating` does the same from a solver's result. `size`
    cells along x, cubic cells (size a multiple of 5)."""

    from pathlib import Path

    from stonelab.em import Domain, Eigenmodes, Problem, Resolution, SampleGrid
    from stonelab.em.backends.reference import ReferenceBackend
    from stonelab.em.validation import BOX, PTFE

    if size < 10 or size % 5:
        raise ValueError("size must be a multiple of 5, at least 10")
    cells = (size * 4 // 5, size * 3 // 5, size)
    problem = Problem(
        "microwave_cavity_heating",
        Domain(BOX, background=PTFE),
        Eigenmodes(1e9, 2e9, n_modes=1, sample=SampleGrid.covering(BOX, cells)),
        Resolution(fdtd_cell=BOX.size[0] / size, fem_element=BOX.size[0] / size),
    )
    (mode,) = ReferenceBackend().run(problem, Path()).modes
    closed_form = ({"solver": "closed form", "label": "TE101", "frequency": mode.frequency, "q": mode.q},)
    return field_heating(problem, mode, power=power, ambient_temperature=ambient_temperature, modes=closed_form)


def loaded_block_heating(
    result_dir,
    *,
    mode: int = 0,
    power: float = 5.0,
    ambient_temperature: float = 20.0,
    compare=(),
) -> FieldHeating:
    """The validation suite's alumina block in a 100 x 60 x 80 mm cavity (cavity_loaded_block:
    no closed form), heated by mode `mode` of a cluster run in `result_dir` (result.json,
    fields.npz, case.json; e.g. runs/aicr/validation-palace/cavity_loaded_block). Only the block
    conducts heat; the air is inactive. `compare` adds other runs' resonances to `modes`, so a
    live solver can be checked against all of them."""

    from pathlib import Path

    from stonelab.em import EigenResult, Problem

    result_dir = Path(result_dir)
    result = EigenResult.load(result_dir)
    problem = Problem.load(result_dir / "case.json")
    found = []
    for run in (result_dir, *map(Path, compare)):
        other = result if run == result_dir else EigenResult.load(run)
        found += [
            {"solver": other.backend, "label": f"mode {i + 1}", "frequency": m.frequency, "q": None if math.isinf(m.q) else m.q}
            for i, m in enumerate(other.modes)
        ]
    return field_heating(problem, result.modes[mode], power=power, ambient_temperature=ambient_temperature, modes=tuple(found))
