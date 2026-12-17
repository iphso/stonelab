"""Axisymmetric EHD solver checks against exact solutions.

Same approach as tests/test_thermal_wave.py and tests/test_flow.py: the
solver must reproduce genuine closed-form answers, not just be internally
consistent. Coaxial wire-in-tube has two: Laplace (phi ~ ln r) and the full
Kaptsov space-charge corona, whose field profile and current per unit
length follow from Gauss + continuity (stonelab.ehd.coaxial_kaptsov).
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from stonelab.ehd import (  # noqa: E402
    AxiElectrostatics,
    AxiGrid,
    Conductor,
    coaxial_kaptsov,
    coaxial_laplace,
    graded_faces,
    peek_onset_field,
    rod_sdf,
    solve_corona,
)

R, R0, MU = 0.1, 5e-4, 2.0e-4
LZ = 0.02


def _coax(V, h_coarse=2.5e-4):
    rf = graded_faces(0.0, R, [R0], R0 / 20, h_coarse, growth=1.1)
    g = AxiGrid(rf, np.array([0.0, LZ / 2, LZ]))
    rod = Conductor("rod", rod_sdf(R0), potential=V, emits=True, onset_field=peek_onset_field(R0))
    return g, AxiElectrostatics(g, [rod])


def test_laplace_matches_logarithmic_profile() -> None:
    g, es = _coax(30e3, h_coarse=2e-3)
    phi = es.solve()
    gas = g.rc > R0
    np.testing.assert_allclose(phi[gas, 0], coaxial_laplace(g.rc[gas], 30e3, R0, R), atol=1e-6 * 30e3)
    _, E_cut, _ = es.link_fields(phi)
    np.testing.assert_allclose(E_cut, 30e3 / (R0 * np.log(R / R0)), rtol=1e-6)


@pytest.mark.parametrize("V", [25e3, 30e3, 40e3])
def test_kaptsov_coaxial_corona_matches_exact(V) -> None:
    g, es = _coax(V)
    sol = solve_corona(es, MU, +1, D_ion=0.0)  # the exact solution is drift-only
    assert sol.converged
    IL_exact, r, E_exact = coaxial_kaptsov(V, R0, R, peek_onset_field(R0), MU)
    assert sol.current_wall / LZ == pytest.approx(IL_exact, rel=5e-3)
    assert sol.E_r[-1, 0] == pytest.approx(np.interp(g.rc[-1], r, E_exact), rel=5e-3)
    # every emitted ion reaches the wall (no particles, no gas flow)
    assert sol.current_emitted == pytest.approx(sol.current_wall, rel=5e-3)
    np.testing.assert_allclose(sol.surface_field_ratio, 1.0, atol=1e-3)


def test_below_onset_carries_no_current() -> None:
    V_on = peek_onset_field(R0) * R0 * np.log(R / R0)
    _, es = _coax(0.95 * V_on)
    sol = solve_corona(es, MU, +1)
    assert sol.current_wall == 0.0 and np.all(sol.rho_ion == 0.0)


def test_negative_corona_is_the_mirror_image() -> None:
    _, es_p = _coax(30e3)
    _, es_n = _coax(-30e3)
    sp, sn = solve_corona(es_p, MU, +1), solve_corona(es_n, MU, -1)
    assert sn.current_wall == pytest.approx(-sp.current_wall, rel=1e-6)
    np.testing.assert_allclose(sn.rho_ion, -sp.rho_ion, rtol=1e-6, atol=1e-15)


def test_peek_delta_is_one_at_25C() -> None:
    """Peek's delta = 1 is 25 C, 76 cm Hg (delta = 3.92 b / (273 + t)); StoneLab's rel_air_density is
    relative to 20 C. Fixed 2026-10-24: the 20 C density was used as delta, onset 1.0-1.5 % low."""
    import numpy as np
    from stonelab.ehd import peek_delta, peek_onset_field
    assert peek_delta(293.15 / 298.15) == pytest.approx(1.0, rel=1e-12)
    assert 3.92 * 76.0 / (273.0 + 25.0) == pytest.approx(peek_delta(293.15 / 298.15), rel=1e-3)
    for r in (3.8e-5, 1e-4, 1.5e-4, 2e-3):
        # at 25 C, 1 atm it is Peek's formula with delta = 1
        assert peek_onset_field(r, 293.15 / 298.15) == pytest.approx(3.1e6 * (1 + 0.0308 / np.sqrt(r)), rel=1e-12)
        # at 20 C the gas is 1.7 % denser than Peek's reference: onset 1.0-1.5 % higher than delta = 1
        assert 1.009 < peek_onset_field(r, 1.0) / (3.1e6 * (1 + 0.0308 / np.sqrt(r))) < 1.016
