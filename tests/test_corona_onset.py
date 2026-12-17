"""Ionization-integral corona onset (stonelab.corona_onset): sanity and trends.

Validation against measured onsets lives in validation/corona_onset/ (Peek's
and Whitehead's d.c. wire data, Luebbert, Ait Said, Nouri, Fu); these tests pin
the physics the criterion must have whatever the data say.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from stonelab import corona_air, corona_onset as co  # noqa: E402
from stonelab.ehd import AxiElectrostatics, AxiGrid, Conductor, graded_faces, peek_onset_field, rod_sdf  # noqa: E402

DRY20 = co.GasState.from_TP(20.0, 101325.0, 0.0)


def test_morrow_lowke_fits_are_continuous_and_give_the_critical_field() -> None:
    N = DRY20.N
    for EN_join in (1.5e-15, 1.05e-15):            # V cm^2, the fits' branch points
        E = EN_join * N * 1e-6 * 100               # V/m
        a_lo, e_lo = co.morrow_lowke(E * (1 - 1e-9), N)
        a_hi, e_hi = co.morrow_lowke(E * (1 + 1e-9), N)
        assert a_hi == pytest.approx(a_lo, rel=1e-2)
        assert e_hi == pytest.approx(e_lo, rel=1e-2)
    # air's measured critical field (alpha = eta) is 2.6-2.8 MV/m at 20 C, 1 atm
    assert 2.55e6 < co.critical_field(DRY20) < 2.85e6
    assert 2.55e6 < co.critical_field(DRY20, model="pedersen") < 2.85e6


def test_reproduces_peek_in_the_large_radius_limit() -> None:
    """Within 5 % over the thick end of Peek's own data (r = 0.5-2.5 cm). Further out the
    criterion goes to the uniform-field critical field (2.7 MV/m) while Peek's fit goes to 3.1."""
    for r in (5e-3, 1e-2, 2e-2):
        for pol in (+1, -1):
            E = co.cylinder_onset_field(r, DRY20, pol)
            assert E == pytest.approx(peek_onset_field(r), rel=0.05)
    assert co.cylinder_onset_field(10.0, DRY20, +1) == pytest.approx(co.critical_field(DRY20), rel=0.03)


def test_onset_field_falls_and_onset_voltage_rises_with_radius() -> None:
    R = 0.1
    radii = [2e-5, 5e-5, 1e-4, 3e-4, 1e-3, 3e-3]
    E = [co.cylinder_onset_field(r, DRY20, +1, R=R) for r in radii]
    V = [e * r * np.log(R / r) for e, r in zip(E, radii)]
    assert np.all(np.diff(E) < 0)
    assert np.all(np.diff(V) > 0)
    # thin wires need more than the uniform-field strength by a lot, thick ones approach it
    assert E[0] > 5 * co.critical_field(DRY20)
    assert E[-1] < 2.2 * co.critical_field(DRY20)


def test_pressure_scaling_is_peek_like() -> None:
    """E_on ~ delta at large radius; E_on/delta grows as delta * r falls (similarity in N r)."""
    r = 1e-3
    ratios = []
    for d in (1.0, 0.5, 0.25):
        gas = co.GasState.from_delta(d)
        ratios.append(co.cylinder_onset_field(r, gas, +1) / d)
    assert np.all(np.diff(ratios) > 0)
    # similarity: onset field / N depends only on N r
    a = co.cylinder_onset_field(1e-3, co.GasState.from_delta(0.5), +1) / 0.5
    b = co.cylinder_onset_field(0.5e-3, co.GasState.from_delta(1.0), +1)
    assert a == pytest.approx(b, rel=2e-3)


def test_temperature_enters_through_gas_density() -> None:
    hot = co.GasState.from_TP(60.0, 101325.0)
    assert co.cylinder_onset_field(1e-4, hot, +1) < co.cylinder_onset_field(1e-4, DRY20, +1)


def test_humidity_models_bracket_dry_air() -> None:
    ah = corona_air.absolute_humidity(35.0, 100.0)            # ~40 g/m^3
    wet = co.GasState.from_TP(35.0, 101325.0, ah)
    E = {h: co.cylinder_onset_field(1e-4, wet, +1, humidity=h) for h in ("mixture", "none", "iec")}
    assert E["mixture"] < E["none"] < E["iec"]
    assert E["mixture"] / E["none"] > 0.97                    # water lowers onset only slightly ...
    assert E["iec"] / E["none"] < 1.12                        # ... the IEC sphere-gap shift raises it ~8 %
    # monotone in humidity
    Es = [co.cylinder_onset_field(1e-4, co.GasState.from_TP(35.0, 101325.0, h), +1) for h in (0, 10, 20, 40)]
    assert np.all(np.diff(Es) < 0)


def test_negative_onset_is_slightly_below_positive() -> None:
    for r in (5e-5, 1e-4, 1e-3):
        Ep = co.cylinder_onset_field(r, DRY20, +1)
        En = co.cylinder_onset_field(r, DRY20, -1)
        assert 0.95 * Ep < En < Ep
    # without attachment the two criteria coincide: gamma (e^K - 1) = 1
    prof = co.coaxial_profile(1e-4, 0.1)
    no_att = dict(K=np.log(1 + co.Q_LOWKE))
    orig = co.COEFFS["morrow_lowke"]
    try:
        co.COEFFS["morrow_lowke"] = lambda E, N: (orig(E, N)[0] - orig(E, N)[1], 0.0 * E)
        p = co.onset(prof, DRY20, +1, **no_att).voltage
        n = co.onset(prof, DRY20, -1).voltage
    finally:
        co.COEFFS["morrow_lowke"] = orig
    assert n == pytest.approx(p, rel=2e-3)


def test_grid_field_line_matches_the_analytic_coaxial_profile() -> None:
    r0, R = 1e-4, 0.1
    g = AxiGrid(graded_faces(0, R, [r0], r0 / 10, 2e-3, growth=1.12), np.linspace(0, 0.01, 5), periodic_z=True)
    es = AxiElectrostatics(g, [Conductor("w", rod_sdf(r0), 1.0, emits=True)])
    num = co.conductor_onset_field(es, 0, DRY20)
    ana = co.onset(co.coaxial_profile(r0, R), DRY20, +1)
    assert num.voltage == pytest.approx(ana.voltage, rel=0.01)


def test_hyperboloid_tip_field() -> None:
    r, d = 1e-4, 0.05
    prof = co.hyperboloid_profile(r, d)
    assert prof.E1[0] == pytest.approx(2 / (r * np.log(4 * d / r)), rel=2e-3)
    assert np.all(np.diff(prof.E1) < 0)


def test_wire_tube_section_default_is_peek_and_ionization_is_opt_in() -> None:
    from stonelab.ehd_particles import WireTubeSection
    r0, R, delta, ah = 0.5e-3, 0.05, 0.95, 30.0
    kw = dict(R=R, wire_radius=r0, period=0.02, n_periods=1, voltage=-20e3, nz=2, wire_cells=10,
              h_coarse=2e-3, growth=1.12, rel_air_density=delta)
    _, es = WireTubeSection(**kw).build()
    assert es.conductors[0].onset_field == peek_onset_field(r0, delta)
    sec = WireTubeSection(**kw, onset_model="ionization", abs_humidity=ah)
    _, es2 = sec.build()
    E_on = es2.conductors[0].onset_field
    assert E_on == pytest.approx(sec.onset_result.surface_field)
    assert 0.85 < E_on / peek_onset_field(r0, delta) < 1.15
    # on a uniform wire the grid's field line is the analytic coaxial one: same onset voltage
    ana = co.onset(co.coaxial_profile(r0, R), co.GasState.from_delta(delta, ah), -1)
    assert sec.onset_result.voltage == pytest.approx(ana.voltage, rel=0.01)
    with pytest.raises(ValueError):
        WireTubeSection(**kw, onset_model="nope").build()


def test_corona_air_onset_option() -> None:
    assert corona_air.onset_field(2e-4, 35.0, rh=80.0) == peek_onset_field(2e-4, 293.15 / 308.15)
    E = corona_air.onset_field(2e-4, 35.0, rh=80.0, onset_model="ionization", polarity=-1)
    gas = co.GasState.from_TP(35.0, 101325.0, corona_air.absolute_humidity(35.0, 80.0))
    assert E == pytest.approx(co.cylinder_onset_field(2e-4, gas, -1))
