"""Checks for charged-droplet transport against exact or limiting answers.

  - Pauthenier field charging: the exact update reproduces
    q(t) = q_s t / (t + tau) in one step of any size.
  - Well-mixed condition: with no field, a uniform-in-area inlet stays
    uniform after a full period, and deposition stays near zero (the
    near-wall damping of the eddy diffusivity is what makes this true).
  - Deutsch-Anderson: uniform outward drift w with strong mixing collects
    1 - exp(-2 w L / (R U)).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy")

from stonelab.ehd import AxiElectrostatics, AxiGrid, graded_faces  # noqa: E402
from stonelab.ehd_particles import (  # noqa: E402
    MU_AIR,
    Parcels,
    PipeFlow,
    cunningham,
    field_charge_step,
    pauthenier_saturation,
    track_period,
)


def test_pauthenier_exact_update() -> None:
    a, E, n_ion, mu = 5e-6, 3e5, 1e14, 2e-4
    q_s = pauthenier_saturation(a, E)
    tau = 4 * 8.8541878128e-12 / (n_ion * 1.602176634e-19 * mu)
    for t in (0.1 * tau, tau, 10 * tau):
        q, _ = field_charge_step(np.array([a]), np.array([0.0]), np.array([E]), np.array([n_ion]), mu, +1, t)
        # diffusion charging adds a little on top; field part must match exactly
        assert q[0] >= q_s * t / (t + tau) * (1 - 1e-12)
        assert q[0] == pytest.approx(q_s * t / (t + tau), rel=0.05)


def _empty_cell(R=0.05, L=0.5):
    g = AxiGrid(graded_faces(0.0, R, [], 1e-3, 2.5e-3), np.linspace(0.0, L, 21), periodic_z=True)
    es = AxiElectrostatics(g, [])
    zero = np.zeros((g.nr, g.nz))
    return g, es, zero


def test_well_mixed_condition_and_no_spurious_deposition() -> None:
    R, L = 0.05, 0.5
    g, es, zero = _empty_cell(R, L)
    sol = SimpleNamespace(E_r=zero, E_z=zero, rho_ion=zero)
    rng = np.random.default_rng(0)
    flow = PipeFlow(U=2.0, R=R)
    p = Parcels.uniform_inlet([5e-6], [1.0], 40000, flow, rng)
    res = track_period(es, sol, p, flow, 2e-4, +1, rng, n_classes=1, settle=False)
    assert res.stalled == 0
    assert res.wall_number[0] < 0.01  # < 1% of the number flow deposits by turbulence alone
    # Well-mixed: concentration stays uniform, so the exit FLUX keeps the
    # inlet's u(r) r dr shape. Compare exit vs entrance radial histograms.
    h_in, edges = np.histogram(p.r / R, bins=8, range=(0, 1))
    h_out, _ = np.histogram(res.exiting.r / R, bins=edges)
    assert np.max(np.abs(h_out / h_in - 1)) < 0.06


def test_deutsch_anderson_limit() -> None:
    # Deutsch needs mixing to win against drift: w R / D_t << 1. (At w ~ 2 u*
    # the answer correctly sits between Deutsch and the no-mixing limit.)
    R, L, U = 0.05, 2.0, 2.0
    g, es, zero = _empty_cell(R, L)
    a, q0, E = 5e-6, 4.1e-17, 2e5
    w = q0 * E * cunningham(a) / (6 * np.pi * MU_AIR * a)
    sol = SimpleNamespace(E_r=np.full_like(zero, E), E_z=zero, rho_ion=zero)  # no ions: charge frozen
    rng = np.random.default_rng(1)
    flow = PipeFlow(U=U, R=R)
    p = Parcels.uniform_inlet([a], [1.0], 20000, flow, rng, q0=[q0])
    res = track_period(es, sol, p, flow, 2e-4, +1, rng, n_classes=1, settle=False)
    eta = res.wall_number[0]
    assert w * R / PipeFlow(U=U, R=R).D_t(R / 2) < 1.0
    assert eta == pytest.approx(1 - np.exp(-2 * w * L / (R * U)), abs=0.03)


# ---------------------------------------------------------------------------
# The compiled kernel (wasm-compute-kit's ehd_particles.rs) against this
# module's Python reference, and the section march
# ---------------------------------------------------------------------------

def _kernel():
    from stonelab import gridsolve
    gridsolve.wck()
    from wck import particles
    return particles


def test_kernel_charging_matches_reference() -> None:
    k = _kernel()
    rng = np.random.default_rng(3)
    n = 2000
    a = 10 ** rng.uniform(-6.5, -4.5, n)
    E = 10 ** rng.uniform(3, 6.5, n)
    n_ion = np.where(rng.random(n) < 0.1, 0.0, 10 ** rng.uniform(10, 15, n))
    q = rng.uniform(-1.5, 1.5, n) * pauthenier_saturation(a, E)
    for s in (+1, -1):
        for dt in (1e-6, 1e-3, 1.0):
            ref = field_charge_step(a, q, E, n_ion, 2e-4, s, dt)
            got = k.field_charge_step(a, q, E, n_ion, 2e-4, s, dt)
            for r_, g_ in zip(ref, got):
                np.testing.assert_allclose(g_, r_, rtol=1e-12, atol=1e-300)


def _wire_section(n_periods=1):
    # a wire-in-tube precipitator with the dimensions of Luebbert's (2012) continuous ESP: 0.1 m tube,
    # 1 mm wire; 20 kV is ~2.5x its Peek onset
    from stonelab.ehd_particles import WireTubeSection
    return WireTubeSection(R=0.05, wire_radius=0.5e-3, period=0.04, n_periods=n_periods, voltage=20e3,
                           nz=8, wire_cells=4, h_coarse=4e-3, growth=1.3)


def test_kernel_agrees_with_reference_statistically(monkeypatch) -> None:
    _kernel()
    from stonelab.ehd import solve_corona
    from stonelab.ehd_particles import flow_around_emitters
    sec = _wire_section()
    g, es = sec.build()
    flow = PipeFlow(U=2.0, R=sec.R)
    gas = flow_around_emitters(es, flow)
    sol = solve_corona(es, sec.mobility, +1, gas_velocity=gas)
    out = {}
    for mode in ("kernel", "python"):
        if mode == "python":
            monkeypatch.setenv("STONELAB_PARTICLES", "python")
        rng = np.random.default_rng(5)
        p = Parcels.uniform_inlet([2e-6, 8e-6], [1.0, 1.0], 6000, flow, rng)
        out[mode] = track_period(es, sol, p, flow, sec.mobility, +1, rng, n_classes=2, gas_velocity=gas)
    a, b = out["kernel"], out["python"]
    assert a.stalled == 0 and b.stalled == 0
    for c in range(2):
        pa, pb = a.wall_number[c], b.wall_number[c]          # fractions (number flow 1 per class)
        sig = np.sqrt(max(pa * (1 - pa), 1e-4) / 6000)
        assert abs(pa - pb) < 5 * sig, (c, pa, pb)
    qa, qb = (a.rho_particles * g.volume).sum(), (b.rho_particles * g.volume).sum()     # space charge carried
    assert qa == pytest.approx(qb, rel=0.05)


def test_section_counts_the_corona_of_periods_without_drops() -> None:
    from stonelab.ehd_particles import march_section
    sec = _wire_section(n_periods=4)
    flow = PipeFlow(U=2.0, R=sec.R)
    none = Parcels(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, int))
    res = march_section(sec, +1, flow.U, [5e-6], [1.0], coupling_iters=1, parcels=none)
    assert len(res.current_per_period) == 4 and len(res.periods) == 4
    np.testing.assert_allclose(res.current_per_period, res.current_no_mist, rtol=1e-6)
