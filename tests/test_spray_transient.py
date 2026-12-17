"""stonelab.spray_cfd's time-accurate spray (solve_transient, trace_reference's window mode)
and the flooding diagnostic.

Validated against: the steady trace (window-mode parcels carried step to step through a
frozen gas average to the same sources and fates), the steady solve on a case that has a
steady state, and the drift-flux flooding limit (Wallis 1969: j_G,flood -> v_t as the
liquid loading vanishes, and falls with loading)."""
import numpy as np
import pytest

from stonelab.spray_cfd import CFDConfig, SprayCFD
from stonelab.spray_tower import Inlet, Injector, terminal_velocity

R = 0.1


def _inlet(U, RH=1.0, lwc=0.0, T=35.0):
    return Inlet(U=U, T_C=T, RH=RH, lwc_kg_m3=lwc, mist_mmd=10e-6, mist_gsd=1.5)


def _rain(U, flow=0.1, d=400e-6, **cfg):
    inj = [Injector(z=0.9, flow_kg_s=flow, T_C=20, d_mmd=d, gsd=1.3, v0=2.0)]
    return SprayCFD(R, 1.0, 2.0, _inlet(U), inj, CFDConfig(**cfg))


def test_window_trace_averages_to_the_steady_trace_in_a_frozen_gas():
    """Parcels injected a batch per window and carried across windows (persistent hold-up)
    through a frozen gas: once the oldest batch has left, the window sources and fates are
    the steady trace's -- the same integral, sliced in time."""
    s = _rain(0.5, n_per_bin=400, n_spray_bins=3)
    Er = np.zeros((s.nr + 1, s.nz))
    acc0, _, _, _, f0, _, _ = s.trace_reference(np.random.default_rng(0), Er)
    rng = np.random.default_rng(1)
    dt, carry, sums, n = 0.05, None, {}, 0
    s.cfg.n_per_bin = 60
    for step in range(70):
        P = s._spawn(rng)
        if carry is not None and len(carry["x"]):
            k = len(P["x"])
            P = {key: np.concatenate([P[key], carry[key]]) for key in P} | dict(
                t=np.concatenate([np.zeros(k), carry["t"]]), tin=np.concatenate([np.zeros(k), carry["tin"]]),
                cellp=np.concatenate([np.full(k, -1), carry["cellp"]]), Teq=np.concatenate([P["T"][:k] - 1, carry["Teq"]]),
                cr=np.concatenate([np.zeros((k, 6)), carry["cr"]]))
        acc, _, _, _, f, _, _ = s.trace_reference(rng, Er, P0=P, window=dt)
        carry = s._carry
        if step >= 30:
            for key in ("Fz", "Sh", "Sw", "liq"):
                sums[key] = sums.get(key, 0.0) + acc[key].sum()
            for key in ("bottom", "wall", "top"):
                sums["f_" + key] = sums.get("f_" + key, 0.0) + f[key]
            n += 1
    for key in ("Fz", "Sh", "Sw", "liq"):
        assert sums[key] / n == pytest.approx(acc0[key].sum(), rel=0.05), key
    for key in ("bottom", "wall", "top"):
        assert sums["f_" + key] / n == pytest.approx(f0[key], abs=0.03 * f0["spray_in"]), key


def test_flooding_ratio_follows_the_drift_flux_limit():
    """A narrow (gsd 1.01) spray class floods when the updraft reaches j_G,flood, which tends
    to the terminal velocity at light loading and falls with loading."""
    def flood(U, flow):
        inj = [Injector(z=0.9, flow_kg_s=flow, T_C=20, d_mmd=300e-6, gsd=1.01, v0=2.0)]
        return SprayCFD(R, 1.0, 2.0, _inlet(U), inj, CFDConfig(n_spray_bins=1)).flooding()
    vt = float(terminal_velocity(150e-6, 1.12))
    light = flood(0.5 * vt, 1e-4)
    assert light["flood_ratio_mm"] == pytest.approx(0.5, rel=0.03) and light["entrained_frac"] == 0.0
    assert flood(1.1 * vt, 1e-4)["entrained_frac"] == 1.0
    assert flood(0.5 * vt, 2.0)["flood_ratio_mm"] > light["flood_ratio_mm"] * 1.05     # loading lowers j_G,flood


def test_transient_average_matches_the_steady_solution_where_one_exists():
    """A cold spray with a steady state: the time average of the time-accurate run is the
    steady solve's answer (vapor removal, pressure drop) to within its own uncertainty."""
    U = 0.06 / (np.pi * R ** 2)
    inj = [Injector(z=1.0, flow_kg_s=0.8 / 60, T_C=20, d_mmd=60e-6, v0=10)]
    s = SprayCFD(R, 1.0, 2.5, _inlet(U, lwc=1e-3), inj,
                 CFDConfig(n_per_bin=150, outer_iters=25, tr_dt=0.04, tr_spin=2.0, tr_avg=2.4, tr_n_per_bin=15, tr_batches=6))
    st = s.solve()
    tr = s.solve_transient()
    se = tr.diag["transient"]["se"]
    assert tr.diag["convergence"]["status"] == "unsteady_averaged"
    assert tr.outlet["vapor_removed_frac"] == pytest.approx(st.outlet["vapor_removed_frac"], abs=3 * se["vapor_removed_frac"] + 0.01)
    assert tr.outlet["dp_Pa"] == pytest.approx(st.outlet["dp_Pa"], abs=3 * se["dp_Pa"] + 0.05 * abs(st.outlet["dp_Pa"]))
    # the per-window residual of a short transient is hold-up noise: seeds 0 / 1 / 2 give +0.002 / +0.038 /
    # -0.010 (and a 1e-12 perturbation of the gas at step 66 moves seed 0 to +0.034), so 0.03 was inside
    # the noise
    assert abs(tr.diag["water_residual"]) < 0.06


def test_drift_is_told_apart_from_a_cycle():
    """'drifting' (iterate on) vs 'oscillating' (no steady state): a slow monotone creep, even
    after a start-up overshoot, reverses at most once; a limit cycle reverses every half period."""
    from stonelab.spray_cfd import _drifting
    t = np.arange(100.0)
    rng = np.random.default_rng(0)
    creep = 50 + 20 * (1 - np.exp(-t / 300)) + 0.05 * rng.standard_normal(100)
    overshoot = 50 + 10 * np.exp(-t / 8) * np.cos(t / 6) + 0.05 * t
    cycle = 140 + 60 * np.sin(2 * np.pi * t / 24) + rng.standard_normal(100)
    noise = 50 + rng.standard_normal(100)
    assert _drifting(creep, 25, 12) and _drifting(overshoot, 25, 12)
    assert not _drifting(cycle, 25, 12) and not _drifting(noise, 25, 12)
