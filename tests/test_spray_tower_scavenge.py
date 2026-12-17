"""stonelab.spray_tower: mist scavenged by spray drops follows its collectors' fate
(the fast tier's version of spray_cfd's mist_scavenge_fate fix)."""
from stonelab.spray_tower import Inlet, Injector, SprayTower, TowerConfig


def _run(fate):
    inlet = Inlet(U=2.5, T_C=35.0, RH=1.0, lwc_kg_m3=1e-3, mist_mmd=10e-6, mist_gsd=1.5)
    inj = [Injector(z=0.5, flow_kg_s=0.5 / 60, T_C=20, d_mmd=40e-6, v0=3)]      # fine drops: carried up
    return SprayTower(0.1, 1.0, 2.0, inlet, inj, TowerConfig(seed=0, mist_scavenge_fate=fate)).solve()


def test_scavenged_mist_on_entrained_drops_leaves_with_them():
    old, new = _run(False), _run(True)
    o = new.outlet
    assert old.outlet["spray_top"] > 0 and o["mist_scavenged_top"] > 0
    # same solve, the captured share on drops that left the top moved from the sink into outlet water
    assert abs(o["spray_top"] - old.outlet["spray_top"] - o["mist_scavenged_top"]) < 1e-12
    assert abs(o["mist_scavenged"] - old.outlet["mist_scavenged"]) < 1e-12
    assert o["total_out"] > old.outlet["total_out"]
    assert abs(new.diag["water_residual"] - old.diag["water_residual"]) < 1e-9
    assert abs(new.diag["energy_residual"] - old.diag["energy_residual"]) < 1e-9


def _march_case():
    import numpy as np
    inlet = Inlet(U=2.5, T_C=35.0, RH=1.0, lwc_kg_m3=1e-3, mist_mmd=10e-6, mist_gsd=1.5)
    inj = [Injector(z=0.8, flow_kg_s=0.5 / 60, T_C=20, d_mmd=60e-6, v0=8)]
    t = SprayTower(0.1, 1.0, 1.2, inlet, inj, TowerConfig(seed=0, n_per_bin=60, nr=16, dz=0.02, n_spray_bins=4,
                                                         n_mist_bins=3))
    nz, nr = t.nz, t.nr
    wall = dict(T=np.full(nz, t.T_in), w=np.full(nz, t.w_in), active=np.zeros(nz, bool))
    z = lambda *s: np.zeros(s + (nr, nz))   # noqa: E731
    sp0 = dict(A=z(), Aws=z(), B=z(), BTd=z(), rhoq=z(), coll_n=z(4), coll_v=z(4), coll_q2=z(4), coll_a=np.zeros(4))
    F, _, _, _ = t.march(sp0, wall)
    sp = t.trace(F, t.gauss_field(sp0["rhoq"]), np.random.default_rng(0))[0]
    return t, sp, wall


def _water_budget(t, out, wfl):
    """kg/s in - out of one gas march (vapour, fog, mist; scavenged sink; wall; spray exchange)."""
    Gr, mdot = t.Gr, t.mdot_air
    w_in = mdot * (t.w_in + (t.mist_N0 * t.mist_m0).sum())
    w_out = (Gr * out["w"]).sum() + (Gr * out["l"]).sum() + (out["M"] * Gr[None] * out["fs"]).sum()
    sink = wfl["scav"].sum() - wfl["scav_ev"].sum()
    return w_in - w_out - sink - wfl["wall_vap"].sum() + wfl["spray_vap"].sum()


def test_scavenged_mist_on_evaporating_drops_returns_to_vapour():
    """Mist caught by drops that then evaporate is vapour, not removed liquid (fast tier). With every class's
    collectors evaporating, all the captured mist goes back into w; the march still conserves water."""
    import numpy as np
    t, sp, wall = _march_case()
    nc = sp["coll_n"].shape[0]
    _, out0, wfl0, _ = t.march(dict(sp, f_top=np.zeros(nc), f_evap=np.zeros(nc)), wall)
    _, out1, wfl1, _ = t.march(dict(sp, f_top=np.zeros(nc), f_evap=np.ones(nc)), wall)
    scav = wfl1["scav"].sum()
    assert scav > 0 and wfl0["scav_ev"].sum() == 0.0
    assert abs(wfl1["scav_ev"].sum() - scav) < 1e-9 * scav            # all of it returned
    assert (t.Gr * out1["w"]).sum() > (t.Gr * out0["w"]).sum()       # as vapour
    # closure: the march's water budget moves by < 2 % of the water returned (its own discretisation)
    assert abs(_water_budget(t, out1, wfl1) - _water_budget(t, out0, wfl0)) < 0.02 * scav
    # nothing on evaporating or entrained drops: bit-identical to the legacy accounting
    _, outL, wflL, _ = t.march(dict(sp), wall)
    assert np.array_equal(outL["w"], out0["w"]) and np.array_equal(wflL["scav"], wfl0["scav"])


def test_scavenged_mist_fate_split_is_per_spray_class():
    """Each class's fate fraction weights only that class's share of the capture."""
    import numpy as np
    t, sp, wall = _march_case()
    nc = sp["coll_n"].shape[0]
    f = np.zeros(nc)
    f[0] = 1.0
    _, _, wfl, _ = t.march(dict(sp, f_top=f, f_evap=np.zeros(nc)), wall)
    assert wfl["scav_top_cls"][0] > 0 and np.all(wfl["scav_top_cls"][1:] == 0)
    assert 0 < wfl["scav_top"].sum() < wfl["scav"].sum()
