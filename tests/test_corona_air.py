"""Humid-air corona parameters (stonelab.corona_air) against experiment.

Validation-ladder rung 2. Data (digitized from figures, see each constant):

* Nouri, Zouzou, Moreau, Dascalescu & Zebboudj, J. Electrostatics 69 (2011),
  doi:10.1016/j.elstat.2011.08.011 -- one 0.2 mm wire midway between plates
  100 mm apart (200 x 100 mm plates), clean air, 22 C, 1e5 Pa. Townsend slope
  C of I = C V (V - V0), Fig. 6, read by marker centroid at 300 dpi
  (+-0.004 uA/kV^2).
* Ait Said, Aissou, Nouri & Zebboudj, Acta Phys. Pol. A 135 (2019) 320 -- nine
  0.4 mm wires, 2a = 40 mm, h = 50 mm, 18 C, 760 mmHg. Townsend slopes fitted
  to colour-mask samples of Figs. 3-4 (15-31 kV).

StoneLab is axisymmetric; wire-to-plane is represented exactly by a ring wire
of radius RC >> h between coaxial grounded cylinders at RC -/+ h (curvature
error O(h/RC) cancels to first order between the two sides; halving RC moves
the current < 0.01%). Corona current under drift + Einstein diffusion is
exactly proportional to mobility, so one solve at a reference mobility serves
every humidity.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from stonelab import corona_air as ca  # noqa: E402
from stonelab.ehd import (  # noqa: E402
    AxiElectrostatics,
    AxiGrid,
    Conductor,
    graded_faces,
    peek_onset_field,
    rod_sdf,
    solve_corona,
)

# Nouri 2011 Fig. 6, 1W-ESP: RH (%) -> C (uA/kV^2), positive / negative corona
NOURI_C = {+1: {10: 0.3076, 80: 0.2245}, -1: {10: 0.3832, 80: 0.2734}}
NOURI_T, NOURI_P, R0, H, WIRE_LEN, PLATE_HALF = 22.0, 1.0e5, 1e-4, 0.05, 0.10, 0.10
# Ait Said 2019: Townsend C (uA/kV^2, as measured) at RH 50/60/70 %
AIT_C = {+1: {50: 1.088, 60: 1.006, 70: 0.930}, -1: {50: 1.337, 60: 1.305, 70: 1.242}}

RC, MU_REF = 5.0, 1e-4


def _nouri_current_uA(V):
    """Plate-collected current (uA) of the 1W-ESP at mobility MU_REF, coarse grid
    (within ~2% of a 4x finer one at 16-40 kV)."""
    rf = graded_faces(RC - H - 1.5e-3, RC + H, [RC - R0, RC + R0, RC - H], R0 / 5, 5e-3, growth=1.3)
    zf = graded_faces(-0.2, 0.2, [-R0, R0], R0 / 5, 1e-2, growth=1.3)
    g = AxiGrid(rf, zf)
    E_on = ca.onset_field(R0, NOURI_T, NOURI_P)
    wire = Conductor("wire", lambda r, z: np.hypot(r - RC, z) - R0, potential=V, emits=True, onset_field=E_on)
    es = AxiElectrostatics(g, [wire, Conductor("plane", rod_sdf(RC - H), potential=0.0)])
    sol = solve_corona(es, MU_REF, +1)
    assert sol.converged
    L = es.links
    _, _, E_wall = es.link_fields(sol.phi)
    j = np.maximum(E_wall, 0) * np.abs(sol.rho_ion).ravel()[L.wp] * L.warea
    frac = j[np.abs(g.zc[L.wp % g.nz]) <= PLATE_HALF].sum() / j.sum()
    return abs(sol.current_emitted) / (2 * np.pi * RC) * WIRE_LEN * frac * 1e6


@pytest.fixture(scope="module")
def nouri_townsend_C_ref():
    V = np.array([16e3, 28e3, 40e3])
    I = np.array([_nouri_current_uA(v) for v in V])
    Vk = V / 1e3
    C, _ = np.polyfit(Vk, I / Vk, 1)
    return C  # uA/kV^2 at MU_REF


def test_moist_air_state() -> None:
    # the tube exhaust: 35 C saturated
    assert ca.absolute_humidity(35.0, 100.0) == pytest.approx(39.6, abs=0.3)
    assert ca.absolute_humidity(20.0, 100.0) == pytest.approx(17.3, abs=0.1)
    assert ca.relative_air_density(35.0) == pytest.approx(293.15 / 308.15)
    assert ca.vapour_pressure(25.0, ah=ca.absolute_humidity(25.0, 60.0)) == pytest.approx(
        ca.vapour_pressure(25.0, rh=60.0))


def test_onset_defaults_reduce_to_ehd_peek() -> None:
    """Opt-in module: with no humidity term it is exactly the existing Peek law."""
    for r in (1e-4, 5e-4, 2e-3):
        assert ca.onset_field(r) == peek_onset_field(r)
        assert ca.onset_field(r, 35.0, rh=100.0) == peek_onset_field(r, 293.15 / 308.15)
    p = ca.corona_parameters(-1, 5e-4, T_C=35.0, rh=100.0)
    assert p.onset_field == peek_onset_field(5e-4, p.rel_air_density)
    assert p.mobility == ca.ion_mobility(-1, 35.0, rh=100.0)


def test_mobility_falls_and_saturates_with_humidity() -> None:
    for pol in (+1, -1):
        mus = [ca.ion_mobility(pol, 20.0, ah=a) for a in (0, 5, 10, 20, 40)]
        assert all(np.diff(mus) < 0)
        assert mus[-1] / mus[0] > 0.5                      # saturating, not linear
        assert ca.ion_mobility(pol, 20.0, p_Pa=50662.5) == pytest.approx(2 * mus[0])  # ~1/N
    assert ca.ion_mobility(-1, 22.0, rh=50) > ca.ion_mobility(+1, 22.0, rh=50)


@pytest.mark.parametrize("pol,rh", [(+1, 10), (+1, 80), (-1, 10), (-1, 80)])
def test_nouri_townsend_slope(nouri_townsend_C_ref, pol, rh) -> None:
    """StoneLab's wire-plane I-V slope with the humid mobility vs Nouri 2011.
    Tolerance 10%: fit residual of the model to all 16 RH 10-80% points is 1.9%
    rms, coarse test grid ~2%, digitization <2%, hygrometer +-3% RH -> +-1-2%
    in mobility. The production constants (1.4e-4 / 2.1e-4) miss three of the
    four points by 12-34% and fail this test. (The model was fitted to this
    dataset; the independent check is the Ait Said test below.)"""
    mu = ca.ion_mobility(pol, NOURI_T, NOURI_P, rh=rh)
    C = nouri_townsend_C_ref * mu / MU_REF
    assert C == pytest.approx(NOURI_C[pol][rh], rel=0.10)


@pytest.mark.parametrize("rh", [50, 60, 70])
def test_ait_said_polarity_ratio(rh) -> None:
    """Independent rig (wire array, 18 C): in the same geometry the I-V slope
    is proportional to mobility, so C-/C+ must equal mu-/mu+. Tolerance 10%
    (two digitized slopes, each ~+-3%). Production constants give 1.50 against
    the measured 1.23-1.34."""
    ratio = AIT_C[-1][rh] / AIT_C[+1][rh]
    model = ca.ion_mobility(-1, 18.0, rh=rh) / ca.ion_mobility(+1, 18.0, rh=rh)
    assert model == pytest.approx(ratio, rel=0.10)


# ---- mobility_model="cluster_blanc" (hydrate equilibrium + Blanc's law) ----------------------

CB = dict(mobility_model="cluster_blanc")


@pytest.mark.parametrize("pol", [+1, -1])
def test_cluster_blanc_dry_limit_is_existing_value(pol) -> None:
    for T in (20.0, 35.0, 70.0):
        assert ca.ion_mobility(pol, T, ah=0.0, **CB) == pytest.approx(ca.ion_mobility(pol, T, ah=0.0), rel=1e-12)
    assert ca.ion_mobility(pol, **CB) == pytest.approx(ca.MOBILITY_FIT[pol]["mu_dry"], rel=1e-12)


@pytest.mark.parametrize("pol", [+1, -1])
def test_cluster_blanc_falls_with_humidity_without_saturating(pol) -> None:
    for T in (20.0, 35.0, 50.0, 80.0):
        mus = [ca.ion_mobility(pol, T, rh=rh, **CB) for rh in (1, 5, 10, 30, 50, 70, 90, 100)]
        assert all(np.diff(mus) < 0), (T, mus)
    # the Nouri fit saturates (RH 50 and 90 % at 70 C equal within 0.1 %); the mixture does not
    nf = [ca.ion_mobility(pol, 70.0, rh=rh) for rh in (50, 90)]
    assert nf[1] / nf[0] == pytest.approx(1.0, abs=1e-3)
    cb = [ca.ion_mobility(pol, 70.0, rh=rh, **CB) for rh in (50, 90)]
    assert cb[1] / cb[0] < 0.8
    # Blanc's law switched off (water as mobile as air) leaves only cluster growth: a mild fall
    cg = [ca.ion_mobility(pol, 70.0, rh=rh, water_mobility_ratio=1.0, **CB) for rh in (50, 90)]
    assert 0.9 < cg[1] / cg[0] < 1.0


@pytest.mark.parametrize("pol", [+1, -1])
def test_cluster_blanc_temperature_trends(pol) -> None:
    p_w = 2000.0
    # hotter gas holds fewer waters per ion at the same vapour pressure (exothermic clustering) ...
    n = [ca.mean_hydration(pol, T, p_w) for T in (20.0, 35.0, 50.0, 80.0)]
    assert all(np.diff(n) < 0)
    # ... so the reduced mobility mu N / N0 rises with T at fixed p_w
    red = [ca.ion_mobility(pol, T, ah=ca.absolute_humidity(T, 100 * p_w / ca.saturation_vapour_pressure(T)), **CB)
           * ca.relative_air_density(T) for T in (20.0, 35.0, 50.0, 80.0)]
    assert all(np.diff(red) > 0)
    # saturated gas: the water mole fraction (Blanc) wins -- 80 C saturated is far slower than 35 C
    assert ca.ion_mobility(pol, 80.0, rh=100, **CB) < 0.6 * ca.ion_mobility(pol, 35.0, rh=100, **CB)


def test_cluster_blanc_polarity_and_inputs() -> None:
    # hydrate mobilities reproduce Wolanska 2023's measured K0 (m = 1-3) within 4 %
    for pol in (+1, -1):
        K = ca.cluster_K0(pol, [1, 2, 3])
        assert np.allclose(K, ca.CLUSTER_K0_DATA[pol][:3], rtol=0.04)
        A = ca.cluster_abundances(pol, 22.0, 1000.0)
        assert A.sum() == pytest.approx(1.0) and A[-1] < 1e-6       # tail converged
    # negative cluster ions are faster than positive ones in the same gas (Ait Said 2019: C-/C+ 1.23-1.34)
    for T, rh in ((18.0, 60.0), (35.0, 100.0), (70.0, 90.0)):
        r = ca.ion_mobility(-1, T, rh=rh, **CB) / ca.ion_mobility(+1, T, rh=rh, **CB)
        assert 1.05 < r < 1.4
    # room-temperature hydration: H3O+(H2O)~5-8 (atmospheric small ions), O2-(H2O)~4-8
    assert 4.5 < ca.mean_hydration(+1, 22.0, 0.1 * ca.saturation_vapour_pressure(22.0)) < 6
    assert 7 < ca.mean_hydration(+1, 22.0, 0.8 * ca.saturation_vapour_pressure(22.0)) < 8.5
    p = ca.corona_parameters(-1, 1e-4, T_C=35.0, rh=100.0, **CB)
    assert p.mobility == ca.ion_mobility(-1, 35.0, rh=100.0, **CB)
    with pytest.raises(ValueError):
        ca.ion_mobility(+1, 20.0, rh=50.0, mobility_model="bogus")


def test_onset_humidity_empirical_is_opt_in_and_fits_nouri() -> None:
    from stonelab import corona_onset as co
    r = 1e-4
    assert ca.onset_field(r, 22.0, rh=80.0) == ca.onset_field(r, 22.0)            # off by default
    assert co.onset_humidity_factor(0.0) == pytest.approx(1.0)
    f = [co.onset_humidity_factor(rh) for rh in (0, 10, 30, 50, 70, 90, 100)]
    assert all(np.diff(f) < 0) and 0.65 < f[-1] < 0.75
    E = ca.onset_field(r, 22.0, rh=80.0, onset_humidity="empirical_nouri")
    assert E == pytest.approx(ca.onset_field(r, 22.0) * co.onset_humidity_factor(80.0))
    # reproduces the Nouri 2011 V0 it was fitted to (RH 10-90 %, rms 1.8 %, max 3.7 %)
    V0 = {+1: [12.578, 12.499, 12.282, 10.937, 9.56, 9.538, 9.496, 9.195, 8.968],
          -1: [13.322, 12.894, 11.85, 11.116, 10.309, 9.517, 9.401, 9.343, 9.216]}
    V0_dry = {+1: 12.906, -1: 13.174}
    for pol in (+1, -1):
        pred = [V0_dry[pol] * co.onset_humidity_factor(rh) for rh in range(10, 100, 10)]
        assert np.allclose(pred, V0[pol], rtol=0.04)
    p = ca.corona_parameters(+1, r, T_C=22.0, rh=80.0, onset_humidity="empirical_nouri")
    assert p.onset_field == pytest.approx(E)
