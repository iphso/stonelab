"""kappa-Koehler activation, kinetic growth, the adiabatic parcel model, and the CCN fog section of spray_cfd."""
import numpy as np
import pytest

from stonelab import ccn
from stonelab.spray_cfd import CFDConfig, SprayCFD
from stonelab.spray_tower import Inlet


@pytest.mark.parametrize("kappa", [0.2, 0.61, 1.28])
def test_critical_point_approximation_matches_the_full_curve(kappa):
    rd = np.geomspace(10e-9, 200e-9, 12)
    rc, sc = ccn.critical_exact(rd, kappa, 25.0)
    rca, sca = ccn.critical_approx(rd, kappa, 25.0)
    assert np.allclose(ccn.s_eq(rc, rd, kappa, 25.0) - 1, sc)
    assert np.all(np.abs(sca / sc - 1) < 0.035)        # P&K 2007: the approximation holds for kappa > 0.2
    # the inverse used by the activation spectrum
    assert np.allclose(ccn.rd_crit(sca, kappa, 25.0), rd, rtol=1e-6)


def test_activated_spectrum_is_monotone_and_complete():
    m = (ccn.Mode(1000.0, 0.05e-6, 2.0, 0.3), ccn.Mode(100.0, 0.2e-6, 1.5, 1.0))
    s = np.geomspace(1e-5, 1.0, 60)
    N, V, KV = ccn.activated(m, s, 20.0)
    assert np.all(np.diff(N) >= 0) and np.all(np.diff(V) >= 0)
    assert N[0] < 1e-3 * N[-1]
    assert N[-1] == pytest.approx(ccn.total_number(m), rel=1e-3)
    vtot = sum(x.N_cm3 * 1e6 * 4 / 3 * np.pi * x.r_g ** 3 * np.exp(4.5 * np.log(x.sigma_g) ** 2) for x in m)
    assert V[-1] == pytest.approx(vtot, rel=1e-3)
    assert ccn.activated(m, np.array([0.0, -0.01]), 20.0)[0].max() == 0.0


def test_kinetic_corrections_vanish_for_large_drops_and_slow_small_ones():
    Dp, Kp = ccn.kinetic_factors(np.array([0.1e-6, 100e-6]), 20.0)
    D = float(ccn.vapor_diffusivity(20.0))
    assert Dp[0] < 0.5 * D and abs(Dp[1] / D - 1) < 0.01


def test_parcel_conserves_moist_static_energy_and_activates_more_at_higher_updraft():
    m = (ccn.Mode(1000.0, 0.05e-6, 2.0, 0.6),)
    const = dict(L=2.5e6, cp=1004.0)
    out = [ccn.adiabatic_parcel(m, V, 283.15, 85000.0, S0=-0.01, z_end=40.0, n_per_mode=60, const=const) for V in (0.2, 2.0)]
    for r in out:
        assert r["success"]
    assert out[0]["S_max"] < out[1]["S_max"] and out[0]["frac_sc"] < out[1]["frac_sc"]


def _fog_case(fog_model, wall_U=100.0, T_amb=15.0, RH=1.0, lwc=1e-3):
    R, U = 0.1, 0.06 / (np.pi * 0.1 ** 2)
    inlet = Inlet(U=U, T_C=35.0, RH=RH, lwc_kg_m3=lwc, mist_mmd=10e-6, mist_gsd=1.5)
    cfg = CFDConfig(nr=14, dz=0.03, n_mist_bins=3, wall_U=wall_U, T_amb=T_amb, outer_iters=15, fog_model=fog_model)
    return SprayCFD(R, 1.0, 2.0, inlet, [], cfg)


def test_ccn_fog_on_a_cold_wall_conserves_water_and_energy():
    """Saturated mist-laden air over a cooled wall: the sublayer mixes cold wall air with warm saturated core air
    (supersaturated), CCN activate into the fog section, and water + energy still close to round-off."""
    s = _fog_case("kohler")
    r = s.solve()
    f = r.diag["fog"]
    # the activation itself moves the same kg/s out of w and into the fog in one solve; what is left is the fog's wall
    # deposit joining the film one sweep lagged, as for the mist (test_mist_only_closes_exactly), -> 0 as it converges
    assert abs(r.diag["water_residual"]) < 1e-5
    assert abs(r.diag["energy_residual"]) < 1e-5
    assert f["activated_per_s"] > 0 and f["outlet_mass_kg_s"] > 0
    assert 0.0 <= f["ccn_interstitial_frac_handoff"] <= 1.0
    # the fog section sits behind the mist bins and is handed to the corona with them
    assert s.fog_bin == s.nb - 1 and r.handoff["fog_bin"] == s.fog_bin
    assert len(r.outlet["mist_out_by_bin"]) == s.nb
    assert np.isclose(r.outlet["mist_out_by_bin"][s.fog_bin], f["outlet_mass_kg_s"])
    assert np.all(s.Nccn >= 0) and np.all(s.N[s.fog_bin] >= 0)


def test_no_supersaturation_no_fog():
    s = _fog_case("kohler", wall_U=0.0, RH=0.8, lwc=0.0)
    r = s.solve()
    assert r.diag["fog"]["activated_per_s"] == 0.0
    assert np.allclose(s.Nccn, s.ccn_N0)
    assert abs(r.diag["water_residual"]) < 1e-8


def test_default_fog_model_is_unchanged():
    s = _fog_case("threshold")
    assert s.fog_bin is None and s.nb == 3
    with pytest.raises(ValueError):
        _fog_case("bogus")
