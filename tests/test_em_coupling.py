"""EM -> heat coupling, checked end to end on the one case with exact answers: the TE101 mode of
a PTFE-filled cavity (closed-form field), its loss density, and Heat3D heating the dielectric
by exactly the power the mode dissipates."""

from __future__ import annotations

import math

import numpy as np
import pytest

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
    coupling,
)
from stonelab.em.backends import adopt_field_q
from stonelab.em.backends.reference import ReferenceBackend
from stonelab.em.reference import CavityMode, rectangular_mode_energy_integral
from stonelab.heat import Heat3D, Heat3DConfig, stable_dt_3d_field

BOX = Box((0.0, 0.0, 0.0), (0.10, 0.06, 0.08))
PTFE = Material("ptfe", permittivity=2.1, loss_tangent=1e-3)
CELLS = (24, 18, 30)


def _te101(tmp_path, *, f_ref=None):
    problem = Problem(
        "ptfe", Domain(BOX, background=PTFE),
        Eigenmodes(1e9, 2e9, n_modes=1, sample=SampleGrid.covering(BOX, CELLS)),
        Resolution(2e-3, 1e-2), reference_frequency=f_ref,
    )
    result = ReferenceBackend().run(problem, tmp_path)
    assert result.meta["labels"] == ["TE101"]
    return problem, result.modes[0]


def test_stored_energy_matches_closed_form_integral(tmp_path):
    problem, mode = _te101(tmp_path)
    te101 = CavityMode("TE", (1, 0, 1), mode.frequency, mode.q)
    exact = 0.5 * EPS0 * PTFE.permittivity * rectangular_mode_energy_integral(te101, BOX.size)
    assert coupling.stored_energy(problem, mode) == pytest.approx(exact, rel=1e-3)


def test_field_energy_balance_reproduces_mode_q(tmp_path):
    """omega W / P from the sampled field equals the closed-form Q (1/tan(delta) to first order)
    when the loss tangent is converted at the mode's own frequency."""
    problem, mode = _te101(tmp_path)
    problem = Problem(problem.name, problem.domain, problem.study, problem.resolution, reference_frequency=mode.frequency)
    assert coupling.loss_q(problem, mode) == pytest.approx(mode.q, rel=1e-6)
    assert mode.q == pytest.approx(1 / PTFE.loss_tangent, rel=1e-6)


def test_scaling_sets_power_and_energy(tmp_path):
    problem, mode = _te101(tmp_path)
    driven = coupling.scale_to_power(problem, mode, 25.0)
    assert coupling.dissipated_power(problem, driven) == pytest.approx(25.0, rel=1e-12)
    stored = coupling.scale_to_energy(problem, mode, 1e-6)
    assert coupling.stored_energy(problem, stored) == pytest.approx(1e-6, rel=1e-12)
    # steady state: P = omega W / Q
    w = coupling.stored_energy(problem, driven)
    assert 2 * math.pi * mode.frequency * w / 25.0 == pytest.approx(coupling.loss_q(problem, driven), rel=1e-12)


def test_loss_density_is_zero_in_lossless_material(tmp_path):
    problem, mode = _te101(tmp_path)
    vacuum_slab = Problem(problem.name, problem.domain, problem.study, problem.resolution,
                          solids=(Solid(Box((0, 0, 0), (0.1, 0.06, 0.02)), Material("air")),))
    q = coupling.loss_density(vacuum_slab, mode)
    _, _, Z = mode.field.grid.mesh()  # type: ignore[union-attr]
    assert np.all(q[Z < 0.02] == 0) and np.all(q[Z > 0.02] > 0)


def test_heat3d_absorbs_exactly_the_dissipated_power(tmp_path):
    """Microwave heating: the mode driven to dissipate P watts, as a Heat3D source in an
    insulated box, raises the stored heat by P t (to float precision) -- conduction moves heat
    around but the insulated, conservative solver loses none."""
    problem, mode = _te101(tmp_path)
    power, rho_cp, k = 50.0, 2.2e6, 0.25  # PTFE: rho c_p ~ 2.2 MJ/m^3 K, k ~ 0.25 W/m K
    grid = mode.field.grid  # type: ignore[union-attr]
    source = coupling.absorbed_heat_source(problem, mode, power, rho_cp)
    assert source.shape == grid.shape

    conductivity = np.full(grid.shape, k)
    capacity = np.full(grid.shape, rho_cp)
    dx, dy, dz = grid.spacing
    dt = stable_dt_3d_field(dx, dy, dz, conductivity=conductivity, volumetric_heat_capacity=capacity, safety=0.5)
    sim = Heat3D(Heat3DConfig(alpha=k / rho_cp, dx=dx, dy=dy, dz=dz, dt=dt))
    temperature = np.full(grid.shape, 20.0)
    steps = 200
    for _ in range(steps):
        temperature = sim.step(temperature, conductivity=conductivity, volumetric_heat_capacity=capacity, source=source)
    heat = float(np.sum((temperature - 20.0) * capacity) * grid.cell_volume)
    assert heat == pytest.approx(power * steps * dt, rel=1e-9)
    # and it lands where the field is strongest: the centre of the x-z face pattern
    centre = temperature[CELLS[0] // 2, :, CELLS[2] // 2].mean()
    corner = temperature[0, :, 0].mean()
    assert centre > corner


def test_coupling_requires_a_sampled_field(tmp_path):
    problem, mode = _te101(tmp_path)
    bare = type(mode)(mode.frequency, mode.q, None)
    with pytest.raises(ValueError, match="no sampled field"):
        coupling.loss_density(problem, bare)


def test_em_heat_stress_chain_on_one_grid(tmp_path):
    """The whole chain on one StoneLab grid: a TE101 loss pattern heats a fully clamped PTFE
    block (heat.py), and the temperature rise drives thermal stress (elastic.py's validated
    clamped case). The heated core goes into compression, most where it is hottest, and the
    mode's mirror symmetry in x survives both solvers."""
    from stonelab.elastic import Elastic3DConfig, LinearThermoelastic3D, stable_dt_3d_elastic

    cells = (12, 9, 15)
    problem = Problem("ptfe", Domain(BOX, background=PTFE),
                      Eigenmodes(1e9, 2e9, n_modes=1, sample=SampleGrid.covering(BOX, cells)), Resolution(2e-3, 1e-2))
    mode = ReferenceBackend().run(problem, tmp_path).modes[0]
    grid = mode.field.grid  # type: ignore[union-attr]
    dx, dy, dz = grid.spacing
    rho_cp, k = 2.2e6, 0.25
    source = coupling.absorbed_heat_source(problem, mode, 200.0, rho_cp)
    conductivity, capacity = np.full(cells, k), np.full(cells, rho_cp)
    dt = stable_dt_3d_field(dx, dy, dz, conductivity=conductivity, volumetric_heat_capacity=capacity, safety=0.5)
    heat = Heat3D(Heat3DConfig(alpha=k / rho_cp, dx=dx, dy=dy, dz=dz, dt=dt))
    temperature = np.full(cells, 20.0)
    for _ in range(100):
        temperature = heat.step(temperature, conductivity=conductivity, volumetric_heat_capacity=capacity, source=source)
    assert temperature.max() > 20.0

    # elastic.py works in consistent units; nondimensional moduli keep its explicit relaxation cheap
    dt_elastic = stable_dt_3d_elastic(1.0, 1.0, 1.0, density=1.0, young_modulus=1.0, poisson_ratio=0.3)
    config = Elastic3DConfig(dt=dt_elastic, young_modulus=1.0, poisson_ratio=0.3, thermal_expansion=1e-3, damping=0.5)
    solid = LinearThermoelastic3D(config)
    clamped = np.zeros(cells, dtype=bool)
    clamped[[0, -1], :, :] = clamped[:, [0, -1], :] = clamped[:, :, [0, -1]] = True
    u = tuple(np.zeros(cells) for _ in range(3))
    v = tuple(np.zeros(cells) for _ in range(3))
    for _ in range(800):
        u, v = solid.step(u, v, temperature=temperature, reference_temperature=20.0, fixed_mask=clamped)
    stress = solid.stress(u, temperature=temperature, reference_temperature=20.0)
    mean_normal = (stress["zz"] + stress["yy"] + stress["xx"]) / 3
    assert np.all(np.isfinite(mean_normal))
    interior = (slice(1, -1),) * 3
    hot = np.unravel_index(np.argmax(temperature[interior]), temperature[interior].shape)
    assert mean_normal[interior][hot] < 0  # compression where it is hottest
    np.testing.assert_allclose(mean_normal, mean_normal[:, :, ::-1], rtol=1e-6, atol=1e-12)


# ---- field_q: the energy-balance Q backends adopt in place of a ring-down fit ----

def _slab_te101(cells_z: int):
    """A PEC box with a lossy slab filling z < d across the whole cross-section, and the exact
    TE10 field of its lowest mode: E_y = sin(pi x / a) f(z), f = sin(k1 z) in the slab and
    B sin(k2 (c - z)) above it, with E_y and dE_y/dz continuous at z = d. Returns the problem,
    the mode, and the closed-form Q = omega int eps |E|^2 / int sigma |E|^2."""
    from scipy.optimize import brentq

    a, b, c, d = 0.10, 0.06, 0.08, 0.02
    slab = Material("slab", permittivity=4.0, conductivity=1e-3)
    box = Box((0.0, 0.0, 0.0), (a, b, c))
    kx = math.pi / a

    def ks(k0):
        return math.sqrt(slab.permittivity * k0**2 - kx**2), math.sqrt(k0**2 - kx**2)

    def mismatch(k0):
        k1, k2 = ks(k0)
        return k1 * math.cos(k1 * d) * math.sin(k2 * (c - d)) + k2 * math.sin(k1 * d) * math.cos(k2 * (c - d))

    # above the air region's cutoff (so the sine form holds there), below the empty TE101
    k0 = brentq(mismatch, 1.0001 * kx, 0.9999 * math.hypot(kx, math.pi / c))
    k1, k2 = ks(k0)
    f = k0 * 299792458.0 / (2 * math.pi)
    amp = math.sin(k1 * d) / math.sin(k2 * (c - d))
    i_slab = d / 2 - math.sin(2 * k1 * d) / (4 * k1)
    i_air = amp**2 * ((c - d) / 2 - math.sin(2 * k2 * (c - d)) / (4 * k2))
    q_exact = 2 * math.pi * f * EPS0 * (slab.permittivity * i_slab + i_air) / (slab.conductivity * i_slab)

    grid = SampleGrid.covering(box, (cells_z, 2, 20))
    X, _, Z = grid.mesh()
    ey = np.sin(kx * X) * np.where(Z < d, np.sin(k1 * Z), amp * np.sin(k2 * (c - Z)))
    e = np.zeros((3, *grid.shape), dtype=complex)
    e[1] = ey
    problem = Problem("slab", Domain(box), Eigenmodes(0.5 * f, 1.5 * f, sample=grid), Resolution(2e-3, 1e-2),
                      solids=(Solid(Box((0.0, 0.0, 0.0), (a, b, d)), slab),))
    return problem, Mode(f, 1.0, SampledField(grid, e)), q_exact


def test_field_q_matches_closed_form_for_a_partially_filled_cavity():
    """The case field_q exists for: loss in part of the cavity only. The x profile cancels; z
    is a midpoint rule on cells aligned with the slab face, second order."""
    problem, mode, q_exact = _slab_te101(cells_z=400)
    assert coupling.field_q(problem, mode) == pytest.approx(q_exact, rel=1e-4)


def test_field_q_evaluates_a_loss_tangent_at_the_mode_frequency(tmp_path):
    problem, mode = _te101(tmp_path, f_ref=1e9)
    # the reference backend's Q is the closed form; field_q must not care about f_ref
    assert coupling.field_q(problem, mode) == pytest.approx(1 / PTFE.loss_tangent, rel=1e-9)
    assert mode.q == pytest.approx(1 / PTFE.loss_tangent, rel=1e-6)


def test_field_q_declines_where_the_energy_balance_is_not_the_whole_q(tmp_path):
    problem, mode = _te101(tmp_path)
    open_top = dict(problem.domain.boundaries, z_max="absorbing")
    assert coupling.field_q(Problem("open", Domain(BOX, PTFE, open_top), problem.study, problem.resolution), mode) is None
    partial = SampleGrid(BOX.lo, mode.field.grid.spacing, (CELLS[0] // 2, CELLS[1], CELLS[2]))
    half = Mode(mode.frequency, mode.q, SampledField(partial, mode.field.e[:, : CELLS[0] // 2]))
    assert coupling.field_q(problem, half) is None
    assert coupling.field_q(problem, Mode(mode.frequency, mode.q)) is None
    metal = Material("steel", conductivity=1.4e6)
    lossy_wall = Problem("steel", Domain(BOX, PTFE), problem.study, problem.resolution,
                         solids=(Solid(Box((0.0, 0.0, 0.0), (0.01, 0.06, 0.08)), metal),))
    assert coupling.field_q(lossy_wall, mode) is None


def test_adopt_field_q_replaces_fits_and_says_so():
    problem, mode, q_exact = _slab_te101(cells_z=400)
    no_field = Mode(mode.frequency * 1.1, 321.0)
    modes = [mode, no_field]
    assert adopt_field_q(problem, modes)["q_source"] == ["field", "fit"]
    assert modes[0].q == pytest.approx(q_exact, rel=1e-4)
    assert modes[1].q == 321.0


def test_mode_overlaps_flag_a_mixed_field_but_not_eigenmodes(tmp_path):
    problem = Problem("ptfe", Domain(BOX, background=PTFE), Eigenmodes(1e9, 2.3e9, n_modes=3, sample=SampleGrid.covering(BOX, CELLS)),
                      Resolution(2e-3, 1e-2))
    modes = ReferenceBackend().run(problem, tmp_path).modes
    assert len(modes) >= 2 and max(coupling.mode_overlaps(problem, modes)) < 1e-9
    a, b = modes[0].field.e, modes[1].field.e
    mixed = Mode(modes[0].frequency, 1.0, SampledField(modes[0].field.grid, a / np.linalg.norm(a) + 0.2 * b / np.linalg.norm(b)))
    overlaps = coupling.mode_overlaps(problem, [mixed, modes[1], Mode(3e9)])
    assert overlaps[0] == pytest.approx(0.2 / math.sqrt(1.04), rel=1e-6) and overlaps[2] is None


def test_purify_fields_removes_exactly_a_leaked_mode(tmp_path):
    problem = Problem("ptfe", Domain(BOX, background=PTFE), Eigenmodes(1e9, 2.3e9, n_modes=3, sample=SampleGrid.covering(BOX, CELLS)),
                      Resolution(2e-3, 1e-2))
    clean = ReferenceBackend().run(problem, tmp_path).modes[:2]
    a, b = (m.field.e / np.linalg.norm(m.field.e) for m in clean)
    # the strong mode leaks into the weak one's field
    modes = [Mode(clean[0].frequency, 1.0, SampledField(clean[0].field.grid, 0.1 * a + 0.03 * b)),
             Mode(clean[1].frequency, 1.0, SampledField(clean[1].field.grid, b))]
    removed = coupling.purify_fields(problem, modes)
    assert removed[0] == pytest.approx(0.03**2 / (0.1**2 + 0.03**2), rel=1e-9) and removed[1] == pytest.approx(0, abs=1e-12)
    e = modes[0].field.e
    assert abs(np.vdot(e, b)) < 1e-12 * np.linalg.norm(e)
    assert max(coupling.mode_overlaps(problem, modes)) < 1e-9
