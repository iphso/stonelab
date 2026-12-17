"""Physics-level checks for linear thermoelasticity (thermal stress).

Scope note, matching elastic.py's module docstring: this solver's
free/unconstrained boundary treatment (a zero-gradient displacement ghost)
is a known, real limitation, not a physically correct traction-free
surface -- validated here only for clamped-boundary configurations, which
are exact. A test asserting "a largely free body relaxes to zero stress"
would legitimately fail against the current implementation; that is not
an oversight, see elastic.py for what was tried and why it was reverted.
"""

from __future__ import annotations

import numpy as np

from stonelab.elastic import Elastic3DConfig, LinearThermoelastic3D, stable_dt_3d_elastic
from stonelab.reference import fully_constrained_thermal_stress

E = 100.0
NU = 0.3
ALPHA = 0.01
DENSITY = 1.0


def _cube_config(size: int, *, safety: float = 0.4, damping: float = 2.0) -> Elastic3DConfig:
    dt = stable_dt_3d_elastic(1.0, 1.0, 1.0, density=DENSITY, young_modulus=E, poisson_ratio=NU, safety=safety)
    return Elastic3DConfig(
        dx=1.0, dy=1.0, dz=1.0, dt=dt, density=DENSITY,
        young_modulus=E, poisson_ratio=NU, thermal_expansion=ALPHA, damping=damping,
    )


def test_stable_dt_3d_elastic_matches_p_wave_cfl() -> None:
    config = _cube_config(12, safety=1.0)
    dt = stable_dt_3d_elastic(1.0, 1.0, 1.0, density=DENSITY, young_modulus=E, poisson_ratio=NU, safety=1.0)
    assert dt == pytest_approx(1.0 / config.p_wave_speed)


def test_zero_temperature_change_produces_no_motion() -> None:
    # No thermal loading at all: whatever the boundary treatment, there is
    # no force anywhere, so a zero-initial-condition field must stay
    # exactly at rest. Valid regardless of the free-surface limitation --
    # this doesn't exercise it.
    size = 10
    shape = (size, size, size)
    config = _cube_config(size)
    solver = LinearThermoelastic3D(config)
    temperature = np.full(shape, 20.0)
    fixed_mask = np.zeros(shape, dtype=bool)
    fixed_mask[0, :, :] = True
    u = (np.zeros(shape), np.zeros(shape), np.zeros(shape))
    v = (np.zeros(shape), np.zeros(shape), np.zeros(shape))
    for _ in range(200):
        u, v = solver.step(u, v, temperature=temperature, reference_temperature=20.0, fixed_mask=fixed_mask)
    assert all(np.all(component == 0.0) for component in u)
    assert all(np.all(component == 0.0) for component in v)


def test_fully_constrained_uniform_temperature_matches_exact_formula() -> None:
    # The flagship validation, same standard as thermal_wave_analytical
    # and the Taylor-Green vortex: a genuine closed-form solution, not
    # just internal self-consistency. With every point on the boundary
    # clamped to zero displacement and a spatially uniform temperature
    # rise, u=0 exactly satisfies both the boundary condition and the
    # equilibrium equation (see fully_constrained_thermal_stress's
    # docstring) -- the resulting stress must match
    # -E*alpha*delta_T/(1-2*nu) on all three normal components, with zero
    # shear, from the very first step (no relaxation needed: it's already
    # the equilibrium).
    size = 12
    shape = (size, size, size)
    delta_temperature = 10.0
    config = _cube_config(size)
    solver = LinearThermoelastic3D(config)

    temperature = np.full(shape, 20.0 + delta_temperature)
    fixed_mask = np.zeros(shape, dtype=bool)
    fixed_mask[0, :, :] = fixed_mask[-1, :, :] = True
    fixed_mask[:, 0, :] = fixed_mask[:, -1, :] = True
    fixed_mask[:, :, 0] = fixed_mask[:, :, -1] = True

    u = (np.zeros(shape), np.zeros(shape), np.zeros(shape))
    v = (np.zeros(shape), np.zeros(shape), np.zeros(shape))
    for _ in range(1500):
        u, v = solver.step(u, v, temperature=temperature, reference_temperature=20.0, fixed_mask=fixed_mask)

    stress = solver.stress(u, temperature=temperature, reference_temperature=20.0)
    expected = fully_constrained_thermal_stress(
        young_modulus=E, poisson_ratio=NU, thermal_expansion=ALPHA, delta_temperature=delta_temperature,
    )
    center = size // 2
    assert stress["xx"][center, center, center] == pytest_approx(expected)
    assert stress["yy"][center, center, center] == pytest_approx(expected)
    assert stress["zz"][center, center, center] == pytest_approx(expected)
    for shear in ("xy", "yz", "zx"):
        assert abs(stress[shear][center, center, center]) < 1e-8


def test_cantilever_with_localized_heating_reaches_a_stable_symmetric_equilibrium() -> None:
    # Not a closed-form check (this exercises the unconstrained-boundary
    # approximation, which is not exact -- see the module docstring) --
    # a stability and sanity check instead: a bar clamped at one end with
    # a heated band partway along it must relax to a *finite*, symmetric,
    # non-oscillating state, not diverge. This is exactly the
    # configuration (a supported solid with localized heating) a real
    # thermal-stress demo needs, so it must not be numerically fragile
    # even where it isn't exactly validated.
    size = 12
    shape = (size, size, size)
    config = _cube_config(size)
    solver = LinearThermoelastic3D(config)

    temperature = np.full(shape, 20.0)
    temperature[3:9, :, :] = 40.0
    fixed_mask = np.zeros(shape, dtype=bool)
    fixed_mask[0, :, :] = True

    u = (np.zeros(shape), np.zeros(shape), np.zeros(shape))
    v = (np.zeros(shape), np.zeros(shape), np.zeros(shape))
    for _ in range(3000):
        u, v = solver.step(u, v, temperature=temperature, reference_temperature=20.0, fixed_mask=fixed_mask)
        assert all(np.all(np.isfinite(component)) for component in u)

    # Settled, not still ringing: one more step barely changes anything.
    u_next, _ = solver.step(u, v, temperature=temperature, reference_temperature=20.0, fixed_mask=fixed_mask)
    max_change = max(np.max(np.abs(a - b)) for a, b in zip(u_next, u))
    assert max_change < 1e-4

    # The heated band is centered in x and y, so the bar should bow
    # symmetrically, not lean to one side.
    import pytest

    center = size // 2
    assert u[2][6, center, center - 3] == pytest.approx(-u[2][6, center, center + 3], abs=1e-6)


def pytest_approx(value, rel: float = 1e-6):
    import pytest

    return pytest.approx(value, rel=rel)
