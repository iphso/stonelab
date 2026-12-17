"""Corona-mist coupling near quench and extinction.

  - A warm-started corona solve agrees with a cold (continuation) solve when
    the particle space charge has pushed part of the emitter below onset: the
    old injection there must not survive as a fixed source. (On a wire-in-tube
    cell: the drops charge up along the period, so the downstream wire drops
    below onset first.)
  - With common random numbers (march_section(crn=True, crn_coupling="lam")) the self-consistent
    quench state is a deterministic, monotone function of the mist load:
    more mist, less corona current, and lam stays in [0, 1].
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from stonelab.ehd import solve_corona  # noqa: E402
from stonelab.ehd_particles import (  # noqa: E402
    Parcels,
    PipeFlow,
    flow_around_emitters,
    ion_loss_rate,
    march_section,
    track_period,
    WireTubeSection,
)


def _section(n_periods=1):
    # wire-in-tube precipitator (Luebbert's 2012 continuous ESP dimensions: 0.1 m tube, 1 mm wire), 20 kV.
    # The corona is uniform along a clean wire; the mist's space charge builds up along the period, so the
    # wire's surface field falls downstream and a loaded wire can emit from only part of its length.
    return WireTubeSection(R=0.05, wire_radius=0.5e-3, period=0.04, n_periods=n_periods, voltage=20e3,
                           nz=8, wire_cells=4, h_coarse=4e-3, growth=1.3)


def test_warm_start_drops_injection_on_links_pushed_below_onset() -> None:
    sec = _section()
    g, es = sec.build()
    flow = PipeFlow(U=2.0, R=sec.R)
    ur, uz = flow_around_emitters(es, flow)
    n = 1e11
    Q = flow.U * np.pi * sec.R ** 2
    par = Parcels.uniform_inlet(np.array([3e-6, 10e-6]), np.array([n, n / 10]) * Q, 400, flow, np.random.default_rng(0))
    base = solve_corona(es, sec.mobility, +1, gas_velocity=(ur, uz))
    r0 = track_period(es, base, par, flow, sec.mobility, +1, np.random.default_rng(7), n_classes=2,
                      gas_velocity=(ur, uz))
    rho_ref, kl_ref = r0.rho_particles, ion_loss_rate(r0.ion_capture, base.rho_ion)
    L = es.links
    E_on = np.array([c.onset_field for c in es.conductors])[L.ccond]
    emits = np.array([c.emits for c in es.conductors])[L.ccond]

    def r_max(lam):
        _, Ec, _ = es.link_fields(es.solve(lam * rho_ref))
        return float(np.max(np.where(emits, Ec / E_on, 0.0)))

    # the load at which the strongest link sits 0.1% above onset: the rest of the wire is below it
    lo, hi = 0.0, 1.0
    assert r_max(hi) < 1.0 < r_max(lo)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if r_max(mid) > 1.001 else (lo, mid)
    lam = lo
    active0 = int(np.sum(base.history[-1]["inj"] > 0))
    warm = solve_corona(es, sec.mobility, +1, rho_particles=lam * rho_ref, k_loss=lam * kl_ref,
                        gas_velocity=(ur, uz), initial=base)
    cold = solve_corona(es, sec.mobility, +1, rho_particles=lam * rho_ref, k_loss=lam * kl_ref,
                        gas_velocity=(ur, uz))
    assert active0 > 1                                  # the clean corona emits from more than that one link
    assert warm.converged and cold.converged
    assert warm.current_emitted == pytest.approx(cold.current_emitted, rel=1e-3, abs=1e-3 * abs(base.current_emitted))
    # barely above onset: a small fraction of the clean current
    assert abs(warm.current_emitted) < 0.1 * abs(base.current_emitted)


def test_crn_coupling_is_deterministic_and_monotone_in_load() -> None:
    sec = _section(n_periods=2)
    I, lams = [], []
    for n in (1e10, 3e10, 1e11, 3e11):
        r = march_section(sec, +1, 2.0, [3e-6, 10e-6], [n, n / 10], n_per_class=300, seed=3,
                          adaptive_iters=16, crn=True, crn_coupling="lam")
        I.append(abs(r.current_per_period[0]) / abs(r.current_no_mist))
        lams.append([q["lam"] for q in r.periods])
    assert all(a >= b - 1e-9 for a, b in zip(I, I[1:])), I
    assert I[0] > 0.5 and I[-1] < 0.1
    assert all(0.0 <= lam <= 1.0 + 1e-9 for ls in lams for lam in ls if lam is not None), lams
    again = march_section(sec, +1, 2.0, [3e-6, 10e-6], [1e11, 1e10], n_per_class=300, seed=3,
                          adaptive_iters=16, crn=True, crn_coupling="lam")
    assert abs(again.current_per_period[0]) / abs(again.current_no_mist) == pytest.approx(I[2], rel=1e-12)


# On the wire-in-tube cell at the heavier load the ramp stops at a state that passes its scalar
# (total drop charge) consistency test but is not the field fixed point: emitted current 0.43 of
# clean, where a long relaxed Picard iteration on (rho_p, k_loss) from either a clean or a dead
# corona settles at ~0.15 and the lam state gives 0.17. On a disc-emitter cell the same test
# passes; the ramp's acceptance test needs fixing, not this tolerance.
@pytest.mark.parametrize("n", [3e10, pytest.param(1e11, marks=pytest.mark.xfail(
    strict=True, reason="ramp accepts a non-fixed point on a heavily loaded wire (scalar consistency only)"))])
def test_ramped_fixed_point_is_self_consistent_and_close_to_lam_state(n) -> None:
    sec = _section()
    kw = dict(n_per_class=300, seed=3, adaptive_iters=16, crn=True)
    ramp = march_section(sec, +1, 2.0, [3e-6, 10e-6], [n, n / 10], crn_coupling="ramp", **kw)
    lam = march_section(sec, +1, 2.0, [3e-6, 10e-6], [n, n / 10], crn_coupling="lam", **kw)
    info = ramp.periods[0]["scan"]
    assert info["ok"] and info["consistency"] < 0.02
    I_r = abs(ramp.periods[0]["emitted"]) / abs(ramp.no_mist.current_emitted)
    I_l = abs(lam.periods[0]["emitted"]) / abs(lam.no_mist.current_emitted)
    # the one-parameter lam family is an approximation of the full field fixed point
    assert I_r == pytest.approx(I_l, rel=0.25, abs=0.01), (n, I_r, I_l)
