"""stonelab.spray_cfd wall options (2026-10-25): local molecular properties (Le != 1), the falling
film's conduction resistance, phoretic mist deposition, and a gravity vector -- plus the 1-D
correlation reference they are checked against (stonelab.wall_transfer).

The full ladder (dry and condensing walls, vapor mass fraction 0.04-0.40, Re 1e4-3e4) is
validation/wall_transfer; here one case per rung."""
import numpy as np
import pytest

from stonelab import wall_transfer as WT
from stonelab.spray_cfd import CFDConfig, SprayCFD, film_conductance, thermophoretic_K
from stonelab.spray_tower import CP_A, CP_V, MU_G, G, Inlet, Injector, k_liquid, mu_liquid, p_sat, rho_dry, w_from_pv

SST = dict(nr=20, dz=0.015, turbulence="sst", outer_iters=60, min_outer=12, simple_first=80, simple_per_outer=15)


def _tube(T_in, RH, Tw, Re, props, R=0.05, L=1.0, **kw):
    w_in = float(w_from_pv(RH * p_sat(T_in)))
    rho0 = float(rho_dry(T_in, w_in)) * (1 + w_in)
    U = Re * MU_G / (rho0 * 2 * R)
    s = SprayCFD(R, 0.015, L, Inlet(U=U, T_C=T_in, RH=RH, lwc_kg_m3=0.0, mist_mmd=5e-6, mist_gsd=1.5), [],
                 CFDConfig(**dict(SST, wall_U=1e6, T_amb=Tw, molecular_props=props, **kw)))
    r = s.solve()
    ref = WT.tube_condenser_1d(2 * R, L, U, T_in, RH, 1e6, Tw, props="model" if props == "constant" else "real",
                               rho0=rho0)
    return s, r, ref


def test_local_properties_match_the_film_theory_reference_at_high_vapor_fraction():
    """80 C, RH 0.8 (vapor mass fraction 0.27) over a 30 C wall, Re 3e4: with local properties the
    condensation is within 6 % of Gnielinski-Sh + Stefan suction (real properties); the plain tiers'
    constant set (D_MOL on the inlet dry-air density) is 15 % short of its OWN reference -- the
    sublayer's dry-air density (and so the Stefan flux) is the cold wall's, not the inlet's."""
    s, r, ref = _tube(80.0, 0.8, 30.0, 3e4, "local")
    assert r.diag["converged"]
    assert abs(r.outlet["wall_condensation"] / ref["condensation"] - 1) < 0.06
    assert abs(r.outlet["T_out"] - ref["T_out"]) < 0.6
    assert abs(r.diag["water_residual"]) < 1e-6 and abs(r.diag["energy_residual"]) < 1e-3
    s, r, ref = _tube(80.0, 0.8, 30.0, 3e4, "constant")
    assert r.outlet["wall_condensation"] / ref["condensation"] - 1 < -0.10


def test_local_properties_dry_wall_still_matches_gnielinski():
    s, r, ref = _tube(70.0, 0.05, 30.0, 1e4, "local")
    mdd = s.mdot_air
    Qs = mdd * (CP_A + s.w_in * CP_V) * (70.0 - r.outlet["T_out"])
    Qr = mdd * (CP_A + ref["w_out"] * CP_V) * (70.0 - ref["T_out"])
    assert abs(r.outlet["wall_condensation"]) < 1e-12
    assert abs(Qs / Qr - 1) < 0.07


def test_film_conductance_is_nusselt_below_re_30_and_continuous_into_wavy():
    T = 30.0
    P = 2 * np.pi * 0.05
    Gam = 0.005                                    # kg/(m s)
    h, d, Re = film_conductance(Gam * P, P, T)
    mu = float(mu_liquid(T))
    d_nu = (3 * mu * Gam / (998.0 ** 2 * G)) ** (1 / 3)
    assert Re < 30 and abs(d / d_nu - 1) < 1e-12 and abs(h * d_nu / float(k_liquid(T)) - 1) < 1e-12
    # just below / above Re_f = 30 the Kutateladze factor is ~1: no jump
    G30 = 30 * mu / 4
    h1, _, _ = film_conductance(0.999 * G30 * P, P, T)
    h2, _, _ = film_conductance(1.001 * G30 * P, P, T)
    assert abs(h2 / h1 - 1) < 0.01
    h0, d0, _ = film_conductance(0.0, P, T)
    assert np.isinf(h0) and d0 == 0


def test_thermophoretic_coefficient_limits():
    """Talbot et al. (1980): ~0.55 in the free-molecular limit, 2 C_s k_g/k_p / (1 + 2 k_g/k_p) for
    drops much larger than the mean free path (water: k_p/k_g ~ 23)."""
    assert 0.45 < float(thermophoretic_K(1e-9, 25.0)) < 0.6
    kr = 0.026 / 0.6
    big = 2 * 1.17 * kr / (1 + 2 * kr)
    assert abs(float(thermophoretic_K(1e-3, 25.0)) / big - 1) < 0.01


def _fu_like(**kw):
    inlet = Inlet(U=0.72, T_C=70.0, RH=0.67, lwc_kg_m3=0.05, mist_mmd=5e-6, mist_gsd=1.5, ccn_per_m3=3e8)
    return SprayCFD(0.052, 0.015, 0.95, inlet, [], CFDConfig(**dict(SST, n_mist_bins=4, wall_U=140.0, T_amb=25.0,
                                                                     **kw)))


def test_phoresis_deposits_mist_on_a_condensing_wall_and_closes():
    """Stefan flow + thermophoresis toward a condensing 25 C wall: fog that turbulence alone hardly
    deposits (~1e-4 kg/h) arrives at ~ c (v_Stefan + v_th) A -- order 0.03 kg/h for 50 g/m^3."""
    r0 = _fu_like().solve()
    r1 = _fu_like(mist_phoresis=True, molecular_props="local", film_resistance=True).solve()
    d0, d1 = r0.outlet["mist_deposited"] * 3600, r1.outlet["mist_deposited"] * 3600
    assert d1 > 30 * max(d0, 1e-6) and 0.005 < d1 < 0.2
    for r in (r0, r1):
        assert r.diag["converged"]
        assert abs(r.diag["water_residual"]) < 3e-5 and abs(r.diag["energy_residual"]) < 1e-3   # mist deposit: one sweep lagged


def test_phoresis_is_inert_without_gradients():
    """Saturated, isothermal, adiabatic: nothing drives a drift, so the option changes nothing."""
    R = 0.1
    U = 0.06 / (np.pi * R ** 2)
    inl = Inlet(U=U, T_C=35.0, RH=1.0, lwc_kg_m3=1e-3, mist_mmd=10e-6, mist_gsd=1.5)
    a = SprayCFD(R, 1.0, 2.5, inl, [], CFDConfig())
    ra = a.solve()
    b = SprayCFD(R, 1.0, 2.5, inl, [], CFDConfig(mist_phoresis=True))
    rb = b.solve()
    assert abs(rb.outlet["mist_out"] / ra.outlet["mist_out"] - 1) < 1e-3


def _drop_case(gravity, **kw):
    """Big slow drops released on the axis, pointing down the tube, into a gentle updraft."""
    R = 0.15
    inl = Inlet(U=0.1, T_C=25.0, RH=0.9, lwc_kg_m3=0.0, mist_mmd=10e-6, mist_gsd=1.5)
    inj = [Injector(z=1.0, flow_kg_s=1e-3, T_C=25.0, d_mmd=300e-6, gsd=1.05, v0=1.0, cone_half_angle_deg=2.0)]
    s = SprayCFD(R, 1.2, 1.5, inl, inj, CFDConfig(n_per_bin=40, outer_iters=4, min_outer=2, gravity=gravity, **kw))
    return s.solve()


def test_gravity_vector():
    """Vertical (default, compiled kernel): the drops fall to the inlet end. Transverse (horizontal
    duct, Python trace): they fall sideways onto the wall within ~0.2 m. A non-default but vertical
    vector (Python trace) reproduces the kernel's fates."""
    v = _drop_case((0.0, 0.0, -G)).outlet["spray_fates"]
    assert v["bottom"] > 0.95
    v2 = _drop_case((0.0, 0.0, -G * (1 + 1e-9))).outlet["spray_fates"]
    assert abs(v2["bottom"] - v["bottom"]) < 0.03
    h = _drop_case((-G, 0.0, 0.0))
    assert h.outlet["spray_fates"]["wall"] > 0.95
