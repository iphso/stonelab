"""stonelab.spray_cfd: axisymmetric RANS + Lagrangian spray condenser.

Validated against: Colebrook friction (the mixing-length model's developed
pipe flow), Gnielinski wall heat transfer with the entrance correction (the
resolved sublayer is the wall model), exact water/energy closure without
spray, and -- with spray -- the adiabatic mixing ceiling and closure of the
defect-corrected two-way coupling."""
import numpy as np
import pytest

from stonelab.spray_cfd import CFDConfig, SprayCFD, developed_pipe, NU_G
from stonelab.spray_tower import CP_A, CP_L, CP_V, Inlet, Injector, h_moist, p_sat, w_from_pv, w_sat

R = 0.1


def _inlet(U, RH=1.0, lwc=0.0, T=35.0):
    return Inlet(U=U, T_C=T, RH=RH, lwc_kg_m3=lwc, mist_mmd=10e-6, mist_gsd=1.5)


@pytest.mark.parametrize("Re", [2e4, 4e4, 8e4])
def test_developed_friction_matches_colebrook(Re):
    U = Re * NU_G / (2 * R)
    rc = np.linspace(0, R, 50)
    _, _, _, f, _ = developed_pipe(R, U, rc, rc, 1.15)
    fc = 0.02
    for _ in range(50):
        fc = (1 / (-2 * np.log10(2.51 / (Re * np.sqrt(fc))))) ** 2
    assert abs(f / fc - 1) < 0.03


def test_no_spray_no_mist_is_identity_and_flow_stays_developed():
    U = 0.06 / (np.pi * R ** 2)
    s = SprayCFD(R, 1.0, 2.5, _inlet(U), [], CFDConfig())
    r = s.solve()
    assert abs(r.outlet["vapor_removed_frac"]) < 1e-9
    assert abs(r.outlet["T_out"] - 35.0) < 1e-6
    assert np.abs(s.u - s.u[:, :1]).max() < 0.05
    expect = s.f_dev * 2.5 / (2 * R) * 0.5 * s.rho0 * U ** 2
    assert abs(r.outlet["dp_Pa"] / expect - 1) < 0.06


@pytest.mark.parametrize("Q", [0.055, 0.2])
def test_wall_heat_transfer_matches_gnielinski(Q):
    U = Q / (np.pi * R ** 2)
    s = SprayCFD(R, 0.5, 2.5, _inlet(U, RH=0.1), [], CFDConfig(wall_U=1e6, T_amb=25.0, outer_iters=6, min_outer=6))
    r = s.solve()
    Tin, Tout, Tw = 35.0, r.outlet["T_out"], 25.0
    Qh = s.mdot_air * (CP_A + s.w_in * CP_V) * (Tin - Tout)
    dTlm = ((Tin - Tw) - (Tout - Tw)) / np.log((Tin - Tw) / (Tout - Tw))
    Nu = Qh / (2 * np.pi * R * 2.5 * dTlm) * 2 * R / 0.0265
    Re = U * 2 * R / 1.6e-5
    f = (0.79 * np.log(Re) - 1.64) ** -2
    Nu_g = (f / 8) * (Re - 1000) * 0.71 / (1 + 12.7 * np.sqrt(f / 8) * (0.71 ** (2 / 3) - 1)) * (1 + (2 * R / 2.5) ** (2 / 3))
    assert abs(Nu / Nu_g - 1) < 0.05
    assert abs(r.diag["energy_residual"]) < 1e-3


def test_mist_only_closes_exactly():
    U = 0.06 / (np.pi * R ** 2)
    s = SprayCFD(R, 1.0, 2.5, _inlet(U, lwc=1e-3), [], CFDConfig())
    r = s.solve()
    assert abs(r.diag["water_residual"]) < 1e-5   # deposited mist joins the film one sweep lagged
    assert abs(r.diag["energy_residual"]) < 1e-4
    assert r.diag["max_supersat"] < 0.01


def test_cold_spray_converges_to_the_mixing_ceiling_and_closes():
    """0.8 L/min of 20 C, 60 um spray into 0.06 m^3/s of saturated 35 C air:
    entrained, momentum-stirred spray reaches the whole cross-section, so the
    vapor removed approaches -- and must not exceed -- the adiabatic
    air + spray mixing ceiling (10.5%)."""
    U = 0.06 / (np.pi * R ** 2)
    inj = [Injector(z=1.0, flow_kg_s=0.8 / 60, T_C=20, d_mmd=60e-6, v0=10)]
    s = SprayCFD(R, 1.0, 2.5, _inlet(U, lwc=1e-3), inj, CFDConfig(n_per_bin=150, outer_iters=25))
    r = s.solve()
    # ceiling
    ma, Ti, wi, ms, Ts = s.mdot_air, 35.0, s.w_in, 0.8 / 60, 20.0
    lo, hi = Ts, Ti
    for _ in range(60):
        Tf = 0.5 * (lo + hi)
        wf = min(float(w_sat(Tf)), wi)
        rel = ma * (h_moist(Ti, wi) - h_moist(Tf, wf)) - ms * CP_L * (Tf - Ts) - ma * (wi - wf) * CP_L * Tf
        lo, hi = (Tf, hi) if rel > 0 else (lo, Tf)
    ceiling = (wi - wf) / wi
    vr = r.outlet["vapor_removed_frac"]
    assert 0.8 * ceiling < vr < ceiling * 1.01 + 0.002
    assert r.diag["n_outer"] < 25
    assert abs(r.diag["water_residual"]) < 1e-2
    assert abs(r.diag["energy_residual"]) < 2e-3
    assert r.diag["max_supersat"] < 0.05


def _cold_spray_case(**cfg):
    U = 0.06 / (np.pi * R ** 2)
    inj = [Injector(z=1.0, flow_kg_s=0.8 / 60, T_C=20, d_mmd=60e-6, v0=10)]
    return SprayCFD(R, 1.0, 2.5, _inlet(U, lwc=1e-3), inj, CFDConfig(**cfg))


def test_convergence_report():
    """Every solve says how its outer iteration ended (status, residuals, trailing-window
    bands of dp / outlet humidity / spray force, cells held to the physical envelope)."""
    U = 0.06 / (np.pi * R ** 2)
    r = SprayCFD(R, 1.0, 2.5, _inlet(U), [], CFDConfig()).solve()
    cv = r.diag["convergence"]
    assert r.diag["converged"] and cv["status"] == "converged" and cv["bounded_total"] == 0
    r = _cold_spray_case(n_per_bin=150, outer_iters=25).solve()
    cv = r.diag["convergence"]
    assert cv["status"] in ("converged", "noise_floor") and cv["bounded_cells"] == 0
    assert len(cv["history"]["dp"]) == cv["n_outer"] == r.diag["n_outer"]
    assert abs(cv["history"]["dp"][-1] - r.outlet["dp_Pa"]) < 1e-12 * max(1.0, abs(r.outlet["dp_Pa"]))
    assert cv["dp_band"] < 0.01 and cv["w_out_band"] < 0.01


def test_scalar_bounds_hold_the_envelope_and_leave_physical_states_alone():
    s = _cold_spray_case()
    T_lo, T_hi, w_lo, w_hi = s._scalar_envelope()
    assert T_lo == 19.5 and T_hi == 35.5 and w_lo < w_sat(20.0) and w_hi > w_sat(35.0)
    w, h = s.w.copy(), s.h.copy()
    w2, h2 = s._bound_scalars(w, h)
    assert np.array_equal(w2, w) and np.array_equal(h2, h) and s._n_bounded == 0
    w[0, :3] = [-0.03, 0.4, np.nan]
    h[1, 0] = h_moist(-270000.0, 0.03)
    w2, h2 = s._bound_scalars(w, h)
    T2 = (h2 - w2 * 2.501e6) / (CP_A + w2 * CP_V + s.l * CP_L)
    assert np.isfinite(w2).all() and np.isfinite(h2).all() and s._n_bounded >= 4
    assert w2.min() >= w_lo and w2.max() <= w_hi and T2.min() >= T_lo - 1e-9 and T2.max() <= T_hi + 1e-9
    assert np.array_equal(w2[5:], s.w[5:]) and np.array_equal(h2[5:], s.h[5:])


def test_spray_solve_does_not_depend_on_the_linear_solver(monkeypatch):
    """Same spray kernel, wck GridLU vs scipy SuperLU for every grid solve: the converged
    answer must agree to round-off, not land on a different state."""
    from stonelab import gridsolve
    import scipy.sparse.linalg as spla
    cfg = dict(n_per_bin=60, outer_iters=12, min_outer=12)
    ra = _cold_spray_case(**cfg).solve()
    monkeypatch.setattr(gridsolve, "solve", lambda A, b, *a, **k: spla.spsolve(A.tocsc(), b))
    monkeypatch.setattr(gridsolve, "factorized", lambda A, *a, **k: spla.splu(A.tocsc()))
    rb = _cold_spray_case(**cfg).solve()
    for k in ("dp_Pa", "outlet_total_water_frac", "T_out"):
        assert abs(ra.outlet[k] - rb.outlet[k]) <= 1e-8 * max(abs(ra.outlet[k]), 1e-3), k
    # vapor_removed_frac = (w_in - w_out) / w_in is a difference of ~10% of the inlet vapour, so its
    # round-off scales with w_in, i.e. with 1 in these units, not with its own value: same 1e-8 there
    k = "vapor_removed_frac"
    assert abs(ra.outlet[k] - rb.outlet[k]) <= 1e-8, k


@pytest.mark.parametrize("kernel", ["reference", "compiled"])
@pytest.mark.parametrize("seed", [1, 2])
def test_small_drops_through_a_patchy_gas_stay_finite_and_physical(kernel, seed):
    """12 um drops (tau_T ~ 1e-4 s) stepping dt ~ 1e-2 s through cells that alternate between
    cold-saturated and warm-dry gas: the flux-based temperature update amplified the wet
    bulb's error by dt / tau_T (before the fix: NaN sources for both seeds). Drop temperatures
    must stay between the spray's and the gas's."""
    U = 0.06 / (np.pi * R ** 2)
    inj = [Injector(z=1.0, flow_kg_s=0.8 / 60, T_C=9.0, d_mmd=12e-6, gsd=1.8, v0=4)]
    s = SprayCFD(R, 1.0, 2.0, _inlet(U), inj, CFDConfig(n_per_bin=200, dt_max=0.02, seed=seed))
    rng = np.random.default_rng(seed)
    T = np.where(rng.random(s.T.shape) < 0.5, 9.0, 35.0)
    w = np.where(T < 20, w_sat(9.0), 0.25 * w_sat(35.0))
    s.w, s.h = w, h_moist(T, w)
    s.diagnose_T()
    s.u = s.u + 1.5 * rng.standard_normal(s.u.shape)
    Er = np.zeros((s.nr + 1, s.nz))
    if kernel == "reference":
        acc = s.trace_reference(np.random.default_rng(seed), Er)[0]
    else:
        from stonelab.spray_cfd import _spray_kernel
        if _spray_kernel() is None:
            pytest.skip("wasm-compute-kit not importable")
        acc = s.trace(np.random.default_rng(seed), Er)[0]
    for k, v in acc.items():
        if isinstance(v, np.ndarray):
            assert np.isfinite(v).all(), k
    has = acc["Cap"] > 0
    Tm = acc["CapT"][has] / acc["Cap"][has]
    assert Tm.min() > 9.0 - 0.1 and Tm.max() < 35.0


def test_stall_detector_separates_noise_from_drift():
    """Source averaging starts only once dp / w_out stop trending: a noise floor qualifies, a
    slow drift (e.g. a film or hold-up still building up) or a geometric approach does not."""
    from stonelab.spray_cfd import _no_trend
    rng = np.random.default_rng(3)
    t = np.arange(8.0)
    hits = [_no_trend(40 + 0.4 * rng.standard_normal(8)) for _ in range(200)]
    assert np.mean(hits) > 0.75
    assert not any(_no_trend(30 + 0.25 * t + 0.05 * rng.standard_normal(8)) for _ in range(50))
    assert not _no_trend(11.46 - 0.8 * 0.7 ** t)


# ---------------------------------------------------------------------------------------------------
# Mist-laden, sub-saturated inlets (no spray): the mist must evaporate, the gas approach saturation
# from below, and water and energy close. Before the fix (Fu 2022 validation, 70 C / RH 67 % / 25 C
# wall) this did not converge ('oscillating'), closed water to -12..-300 %, and grew the mist.

def _hot_mist(lwc_g_m3, wall_U=0.0, U=0.72, mmd=5e-6):
    inlet = Inlet(U=U, T_C=70.0, RH=0.67, lwc_kg_m3=lwc_g_m3 * 1e-3, mist_mmd=mmd, mist_gsd=1.5, ccn_per_m3=300e6)
    cfg = CFDConfig(nr=16, dz=0.025, n_mist_bins=3, turbulence="sst", simple_first=60, simple_per_outer=15,
                    min_outer=8, tol=5e-4, wall_U=wall_U, T_amb=25.0, outer_iters=60)
    return SprayCFD(0.052, 0.015, 0.6, inlet, [], cfg)


def _mean_out(s, f):
    G = s.rho_d * s.u[:, -1] * s.ring
    return float((G * f[:, -1]).sum() / G.sum())


@pytest.mark.parametrize("lwc", [1.0, 10.0])
def test_unsaturated_mist_inlet_evaporates_toward_saturation_and_closes(lwc):
    """1 g/m^3 of 5 um mist in 70 C, RH 67 % air evaporates completely; 10 g/m^3 is more than the
    air can take up, so the gas saturates at the inlet's adiabatic-saturation temperature and the
    rest stays liquid. Mist never grows, nothing goes negative, water and energy close."""
    s = _hot_mist(lwc)
    r = s.solve()
    o, d = r.outlet, r.diag
    assert d["converged"] and d["convergence"]["bounded_total"] == 0
    assert abs(d["water_residual"]) < 1e-3 and abs(d["energy_residual"]) < 1e-3
    assert o["mist_out"] < o["mist_in"]
    assert np.all(s.M >= 0) and np.all(s.N >= 0) and np.all(s.l >= 0)
    # the evaporated mist is exactly the vapor gained
    assert abs((o["vapor_out"] - o["vapor_in"]) - (o["mist_in"] - o["mist_out"] - o["fog_out"])) < 1e-3 * o["total_in"]
    S_in = s.w_in / float(w_sat(70.0))
    S_out = _mean_out(s, s.w / w_sat(s.T))
    T_as = s._adiabatic_saturation_T()
    assert S_in < S_out < 1.0 + 2e-3 and d["max_supersat"] < 5e-3
    assert T_as - 0.2 < o["T_out"] < 70.0
    if lwc == 1.0:
        assert o["mist_out"] < 1e-3 * o["mist_in"] and S_out < 0.9
    else:
        assert S_out > 0.99 and abs(o["T_out"] - T_as) < 0.5 and o["mist_out"] > 0.3 * o["mist_in"]


def test_unsaturated_mist_inlet_with_a_cooled_wall_converges_and_closes():
    """The Fu 2022 reproducer: the same hot mist-laden inlet with a 25 C cooled wall."""
    s = _hot_mist(10.0, wall_U=140.0)
    r = s.solve()
    o, d = r.outlet, r.diag
    assert d["convergence"]["status"] == "converged"
    assert abs(d["water_residual"]) < 1e-3 and abs(d["energy_residual"]) < 1e-3
    assert o["wall_condensation"] > 0 and o["mist_out"] < o["mist_in"]
    assert d["max_supersat"] < 0.1 and np.all(s.M >= 0)


def test_saturated_inlet_at_the_wall_temperature_does_nothing():
    """Limit: saturated, mist-laden air at the coolant temperature, no spray -- no driving force,
    so the outlet is the inlet (no condensation, no evaporation, no mist growth)."""
    U = 0.06 / (np.pi * R ** 2)
    s = SprayCFD(R, 0.5, 1.5, _inlet(U, lwc=1e-3, T=25.0), [], CFDConfig(wall_U=100.0, T_amb=25.0, outer_iters=20))
    r = s.solve()
    o = r.outlet
    assert abs(o["vapor_out"] / o["vapor_in"] - 1) < 1e-4 and abs(o["T_out"] - 25.0) < 0.02
    assert abs(o["wall_condensation"]) < 1e-4 * o["vapor_in"]
    assert abs(r.diag["water_residual"]) < 1e-4
    assert o["mist_out"] <= o["mist_in"] * (1 + 1e-3)


def test_nozzle_discharge_coefficient_is_a_parameter():
    """pump_W from the launch speed via v0 = Cd sqrt(2 dp / rho): default Cd 0.85, settable (Tokgoz
    2019 measured 0.62-0.72 on pressure-swirl atomizers)."""
    from stonelab.spray_tower import NOZZLE_CD, NOZZLE_CD_TOKGOZ2019
    assert CFDConfig().nozzle_cd == NOZZLE_CD == 0.85 and NOZZLE_CD_TOKGOZ2019 == 0.67
    pw = {}
    for cd in (0.85, 0.67):
        s = _cold_spray_case(n_per_bin=20, outer_iters=1, min_outer=1, nozzle_cd=cd)
        pw[cd] = s.solve().outlet["pump_W"]
    assert abs(pw[0.67] / pw[0.85] - (0.85 / 0.67) ** 2) < 1e-9


def test_spray_fates_are_averaged_with_the_sources_the_gas_receives():
    """Each trace conserves water (fates - injected = vapor its drops condensed). The gas receives
    the relaxed / averaged sources, so the reported fates (and the film's wall deposit) must be the
    same average: then the fates sum to 1 + the condensation the gas actually lost, exactly. With the
    last trace's fates instead, an entrained ring spray closed water to -13 %."""
    s = _cold_spray_case(n_per_bin=60, outer_iters=12, min_outer=12, src_average=4)
    r = s.solve()
    o = r.outlet
    cond = -float(s.src["Sw"].sum()) / o["spray_in"]
    assert cond > 0.005
    assert abs(sum(o["spray_fates"].values()) - 1 - cond) < 1e-9
    assert abs(o["spray_condensed_frac"] - cond) < 1e-9
    assert abs(r.diag["water_residual"]) < 2e-3


# ---------------------------------------------------------------------------------------------------
# Scavenged mist follows its collectors (cfg.mist_scavenge_fate, a bug fix: before it, mist caught by
# spray drops left the water balance as its own sink, so mist carried up the tube inside entrained
# drops was missing from the outlet and the corona handoff).

def _entrained_case(fate, d=20e-6, z=1.0, v0=10.0, **cfg):
    U = 0.06 / (np.pi * R ** 2)
    inj = [Injector(z=z, flow_kg_s=0.8 / 60, T_C=20, d_mmd=d, v0=v0)]
    kw = dict(n_per_bin=40, outer_iters=10, min_outer=10, mist_scavenge_fate=fate)
    kw.update(cfg)
    return SprayCFD(R, 1.0, 2.5, _inlet(U, lwc=1e-3), inj, CFDConfig(**kw))


def test_scavenged_mist_carried_up_by_entrained_spray_reaches_the_outlet():
    r_old = _entrained_case(False).solve()
    old = r_old.outlet
    s = _entrained_case(True)
    r = s.solve()
    o = r.outlet
    scav, f = o["mist_scavenged"], o["mist_scavenged_by_fate"]
    assert o["spray_fates"]["top"] > 0.95 and scav > 0.01 * o["total_in"]
    assert abs(sum(f.values()) / scav - 1) < 1e-9
    assert f["top"] > 0.95 * scav
    assert abs(o["spray_top"] - o["spray_top_drops"] - f["top"]) < 1e-12
    assert abs(o["spray_top_by_cls"].sum() / o["spray_top"] - 1) < 1e-9
    # closure is that of the old accounting (the captured mist is moved between outputs, not created;
    # 10 outer iterations leave both at the same unconverged residual)
    assert abs(r.diag["water_residual"] - r_old.diag["water_residual"]) < 1e-6
    assert abs(r.diag["energy_residual"] - r_old.diag["energy_residual"]) < 1e-6
    # the outlet gains what the old accounting dropped
    gain = o["outlet_total_water_frac"] - old["outlet_total_water_frac"]
    assert abs(gain / (f["top"] / o["total_in"]) - 1) < 0.1
    assert old["mist_scavenged_by_fate"] is None and old["spray_top"] == old["spray_top_drops"]


def test_scavenged_mist_on_falling_drops_goes_down_with_them():
    """Coarse (800 um) drops launched down fall out of the bottom or onto the wall: the mist they catch
    goes there too, nothing of it to the outlet beyond the few drops carried up, and water closes."""
    s = _entrained_case(True, d=800e-6, v0=3.0)
    r = s.solve()
    o = r.outlet
    f, fs = o["mist_scavenged_by_fate"], o["spray_fates"]
    assert fs["top"] < 0.1
    assert f["bottom"] + f["wall"] > 0.7 * o["mist_scavenged"]
    assert f["top"] < 0.3 * o["mist_scavenged"]
    assert abs(r.diag["water_residual"]) < 2e-3


# ---------------------------------------------------------------------------------------------------
# Phoretic drift of the mist (cfg.mist_phoresis): thermophoresis (Talbot 1980) and diffusiophoresis +
# Stefan flow (Waldmann & Schmitt 1966) toward a cold, condensing wall.

def test_phoretic_drift_vanishes_without_gradients_and_keeps_the_mist_well_mixed():
    """Saturated mist-laden air at the coolant temperature: no temperature or vapor gradient anywhere,
    so no drift -- the solution is the one without phoresis, to round-off (no spurious accumulation)."""
    U = 0.06 / (np.pi * R ** 2)
    res = {}
    for ph in (False, True):
        s = SprayCFD(R, 0.5, 1.5, _inlet(U, lwc=1e-3, T=25.0), [],
                     CFDConfig(wall_U=100.0, T_amb=25.0, outer_iters=20, mist_phoresis=ph))
        r = s.solve()
        res[ph] = (s, r)
    s1, r1 = res[True]
    s0, r0 = res[False]
    v = s1._phoretic_drift(s1._mist_radius(0))
    assert np.abs(v).max() < 1e-7
    # the residual drift (the 1e-4 trace of wall condensation this case keeps) moves no bin by more
    # than 0.3 % anywhere, and the outlet by less than 1e-5
    dM = np.abs(s1.M - s0.M).max(axis=(1, 2)) / s0.M.max(axis=(1, 2))
    assert dM.max() < 3e-3
    assert abs(r1.outlet["mist_out"] / r0.outlet["mist_out"] - 1) < 1e-5
    assert abs(r1.diag["water_residual"]) < 1e-4


def test_phoresis_drains_the_mist_pile_up_at_a_cold_condensing_wall():
    """The Fu 2022 reproducer (70 C, RH 67 %, 10 g/m^3 of 5 um mist, 25 C coolant): without phoresis
    the mist grows to ~1 kg/kg in the condensing sublayer, held there with nothing to take it to the
    wall; the Stefan flow of the condensing vapor and thermophoresis drain it."""
    out = {}
    for ph in (False, True):
        s = _hot_mist(10.0, wall_U=140.0)
        s.cfg.mist_phoresis = ph
        r = s.solve()
        out[ph] = (s, r)
    s0, r0 = out[False]
    s1, r1 = out[True]
    M_in = float((s1.mist_N0 * s1.mist_m0).sum())
    assert s0.M.sum(axis=0).max() > 50 * M_in                # the pile-up
    assert s1.M.sum(axis=0).max() < 10 * M_in
    assert r1.diag["convergence"]["status"] == "converged"
    assert abs(r1.diag["water_residual"]) < 1e-3 and abs(r1.diag["energy_residual"]) < 1e-3
    assert r1.outlet["mist_deposited"] > 20 * r0.outlet["mist_deposited"]
    v = s1._phor_parts
    vth, vdp = v["v_th"][-1], v["v_dp"][-1]
    assert np.all(vth > 0) and np.all(vdp > 0)               # both toward the wall
    assert 2e-5 < np.median(vth) < 5e-4 and np.median(vdp) > 2 * np.median(vth)


def test_adjacent_transfers_keep_every_cells_net_flux_and_reach_one_cell():
    """cfg.adjacent_transfers: a jump over several cells becomes a chain of neighbour moves with the same
    flux; every cell's net (in - out) capacity flux is unchanged, so the Eulerian drop model's balance is."""
    s = _cold_spray_case(adjacent_transfers=True)
    nr, nz = s.nr, s.nz
    rng = np.random.default_rng(1)
    n = 400
    i0, j0 = rng.integers(0, nr, n), rng.integers(0, nz, n)
    i1 = np.clip(i0 + rng.integers(-5, 6, n), 0, nr - 1)
    j1 = np.clip(j0 + rng.integers(-3, 4, n), 0, nz - 1)
    keep = (i0 != i1) | (j0 != j1)
    f, t, v = (i0 * nz + j0)[keep], (i1 * nz + j1)[keep], rng.random(keep.sum())
    f2, t2, v2 = s._transfers(f, t, v)
    net = lambda f_, t_, v_: np.bincount(t_, v_, nr * nz) - np.bincount(f_, v_, nr * nz)   # noqa: E731
    assert np.allclose(net(f2, t2, v2), net(f, t, v), atol=1e-12)
    assert np.abs(f2 // nz - t2 // nz).max() <= 1 and np.abs(f2 % nz - t2 % nz).max() <= 1
    assert np.all(f2 != t2) and len(f2) > len(f)
    s.cfg.adjacent_transfers = False
    assert all(np.array_equal(a, b) for a, b in zip(s._transfers(f, t, v), (f, t, v)))


def test_adjacent_transfers_reach_the_same_steady_state():
    """phi only sets the outer iteration's convergence rate: with neighbour-only transfers the converged
    spray stage is the same within the trace's noise."""
    r0 = _cold_spray_case(n_per_bin=100, outer_iters=25).solve()
    r1 = _cold_spray_case(n_per_bin=100, outer_iters=25, adjacent_transfers=True).solve()
    for k in ("vapor_out", "T_out", "dp_Pa"):
        assert abs(r1.outlet[k] / r0.outlet[k] - 1) < 0.01, k
    assert abs(r1.diag["water_residual"]) < 1e-3


def test_settle_band_tells_a_damped_approach_from_a_cycle():
    """cfg.settle_band: at the cap, a trailing window inside a few % (a slow damped swing) is 'settling',
    a near-flooding cycle (tens of %) stays 'oscillating'; off (0) keeps the old report."""
    from types import SimpleNamespace
    t = np.arange(200.0)
    damped = 55 + 0.8 * np.exp(-t / 400) * np.sin(2 * np.pi * t / 110)    # 1.7 % band in the window
    cycle = 140 + 60 * np.sin(2 * np.pi * t / 24)
    w = 0.0176 * (1 + 0.002 * np.sin(2 * np.pi * t / 70))
    for band, dp, want in ((0.0, damped, "oscillating"), (0.03, damped, "settling"), (0.03, cycle, "oscillating")):
        fake = SimpleNamespace(cfg=CFDConfig(settle_band=band))
        rep = SprayCFD._convergence_report(fake, False, list(w), list(dp), list(dp), [0.0] * 200, [0] * 200, [1e-4])
        assert rep["status"] == want, (band, rep["status"], rep["dp_band"])

def test_core_graded_radial_faces_honour_the_wall_cell_and_tile_the_radius():
    from stonelab.spray_tower import core_graded_radial_faces, graded_radial_faces
    for Rt, dw, g, dc in ((0.2, 1.67e-4, 1.35, 0.012), (0.1, 6e-5, 1.2, 0.005), (0.12, 3e-4, 1.6, 0.018)):
        rf = core_graded_radial_faces(Rt, dw, g, dc)
        w = np.diff(rf)
        assert rf[0] == 0.0 and abs(rf[-1] - Rt) < 1e-12 and np.all(w > 0)
        assert abs(w[-1] - dw) < 1e-12 * Rt                    # the wall cell is exactly dr_wall
        assert w.max() <= dc * (1 + 1e-9)                       # a resolved core, no cell above dr_core
        assert (w[:-1] / w[1:]).max() <= g * (1 + 1e-9)        # neighbours never differ by more than `growth`
    # the legacy grid of the coarse presets: nr 20 cannot reach R from 6e-5 at 1.35, so the series is
    # rescaled -- the wall cell is ~2.9x dr_wall and the axis cell a quarter of the radius
    w = np.diff(graded_radial_faces(0.2, 20, 6e-5, 1.35))
    assert w[-1] > 2.5 * 6e-5 and w[0] > 0.25 * 0.2


def _axial_rain(seed=0, **grid):
    """A saturated isothermal tube (no heat or mass exchange, no buoyancy) with an axial nozzle raining
    500 um drops down a 30-degree cone against a 0.6 m/s updraft: dp is the drag the spray puts on the
    gas, ~95 % the weight of its hold-up, and the hold-up depends on the downdraft the spray drives
    along the axis."""
    inj = [Injector(z=1.0, flow_kg_s=0.15, T_C=20.0, d_mmd=500e-6, gsd=1.3, v0=2.0, cone_half_angle_deg=30.0)]
    cfg = dict(n_spray_bins=2, n_mist_bins=0, n_per_bin=600, outer_iters=60, min_outer=8, simple_first=60,
               simple_per_outer=15, turbulence="sst", tol=5e-4, buoyancy=False, seed=seed)
    cfg.update(grid)
    s = SprayCFD(R, 1.0, 1.2, _inlet(0.6, RH=1.0, T=20.0), inj, CFDConfig(**cfg))
    r = s.solve()
    return s, r


def test_spray_drag_is_grid_converged_on_a_core_resolving_grid():
    """Grid sensitivity of the two-way coupled spray drag (realism roadmap, spray-stage dp grid
    convergence). The legacy radial grid puts a quarter of the radius into the axis cell, where an
    axial spray drives its downdraft; there the downdraft is smeared, the drops fall through a gas
    moving up too fast, and dp (the hold-up) comes out high and falls slowly with refinement . A core-resolving grid (dr_core) is converged at the
    coarse level. Same seed on every grid (same parcels): the differences are the grid's."""
    s_m, r_m = _axial_rain(dr_wall=2e-4, growth=1.37, dr_core=0.012, dz=0.02)
    s_c, r_c = _axial_rain(dr_wall=3e-4, growth=1.6, dr_core=0.018, dz=0.03)
    s_l, r_l = _axial_rain(nr=8, dr_wall=1.5e-4, growth=1.6, dz=0.03)     # legacy grid, as coarse
    for s, r in ((s_m, r_m), (s_c, r_c), (s_l, r_l)):
        assert r.diag["convergence"]["status"] in ("converged", "noise_floor")
        b = r.diag["dp_budget"]
        assert abs(b["closure"]) < 0.02 * b["dp"]                # the budget closes on the discrete dp
        assert 0.85 < b["holdup_weight"] / b["spray"] < 1.0       # falling drops: the drag is their weight
    dp_m, dp_c, dp_l = (r.outlet["dp_Pa"] for r in (r_m, r_c, r_l))
    assert abs(dp_c / dp_m - 1) < 0.02
    assert dp_l / dp_m - 1 > 0.03
