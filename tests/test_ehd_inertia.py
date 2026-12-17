"""Inertial drops with a Langevin model of the fluid velocity they see
(track_period(inertia=...), wasm-compute-kit's track_inertial)."""
from types import SimpleNamespace

import numpy as np

from stonelab.ehd import AxiElectrostatics, AxiGrid, graded_faces
from stonelab.ehd_particles import MU_AIR, NU_AIR, Parcels, PipeFlow, track_period


def _pipe(R, L, h_wall, nz=11):
    g = AxiGrid(graded_faces(0.0, R, [R], h_wall, R / 25, 1.15), np.linspace(0, L, nz), periodic_z=True)
    z = np.zeros((g.nr, g.nz))
    return AxiElectrostatics(g, []), SimpleNamespace(E_r=z, E_z=z, rho_ion=z)


def test_near_tracers_stay_well_mixed():
    """No gravity, lift or Brownian motion: 1 um drops keep a uniform concentration
    (the Langevin drift term's job) and do not deposit."""
    R, U = 0.05, 3.0
    flow = PipeFlow(U=U, R=R)
    es, sol = _pipe(R, 0.2, 1e-4)
    rng = np.random.default_rng(1)
    n = 20000
    p = Parcels.uniform_inlet([0.5e-6], [1.0], n, flow, rng)
    for _ in range(6):
        p = track_period(es, sol, p, flow, 2e-4, 1, rng, n_classes=1, settle=False, max_steps=400000,
                         inertia=dict(lift=False, brownian=False)).exiting
    assert len(p.r) > 0.999 * n
    edges = np.linspace(0, 0.9 * R, 10)              # the core, where the 1/7 profile weights the flux right
    h, _ = np.histogram(p.r, edges)
    rm = 0.5 * (edges[1:] + edges[:-1])
    c = h / (flow.u(rm) * rm * np.diff(edges))
    assert np.all(np.abs(c / c.mean() - 1) < 0.08)


def _vd_plus(d_um, n=8000, periods=5):
    """Liu & Agarwal (1974): D = 12.7 mm, Re = 10,000, olive oil; dimensionless deposition velocity."""
    D = 0.0127
    R, U = D / 2, 10000 * NU_AIR / D
    flow = PipeFlow(U=U, R=R)
    L = 0.05
    es, sol = _pipe(R, L, 2e-5)
    a, rho_p = d_um * 1e-6 / 2, 920.0
    tau_plus = rho_p * (2 * a) ** 2 / (18 * MU_AIR) * flow.u_star ** 2 / NU_AIR
    rng = np.random.default_rng(3)
    p = Parcels.uniform_inlet([a], [1.0], n, flow, rng)
    f = []
    for _ in range(periods):
        n_in = p.w.sum()
        res = track_period(es, sol, p, flow, 2e-4, 1, rng, n_classes=1, max_steps=400000,
                           inertia=dict(rho_p=rho_p, g_z=9.81))
        f.append(res.wall_number[0] / n_in)
        p = res.exiting
    vd = -U * R * np.log(1 - np.mean(f[2:])) / (2 * L)
    return tau_plus, vd / flow.u_star


def test_liu_agarwal_inertia_moderated_regime():
    """Wood's fit to the data: V_d+ = 0.13 for 17 <= tau+ < 270. Within a factor of 2."""
    for d in (14.0, 30.0):
        tp, vd = _vd_plus(d)
        assert 17 < tp < 270
        assert 0.065 < vd < 0.26, (d, tp, vd)


def test_deposition_rises_through_the_diffusion_impaction_regime():
    """Wood: V_d+ ~ 4.5e-4 tau+^2 below tau+ ~ 17; the model rises steeply too (it is
    low below tau+ ~ 4)."""
    (_, v6), (_, v8), (_, v10) = _vd_plus(6.0), _vd_plus(8.0), _vd_plus(10.0)
    assert v6 < v8 < v10
    assert 0.5 * 4.5e-4 * 10.9 ** 2 < v10 < 2.5 * 4.5e-4 * 10.9 ** 2


def _baffle_cell(R, L, r_in, t, h_coarse=3e-3, growth=1.2):
    """One period of a baffled tube: an orifice-ring baffle from the wall in to r_in, thickness t
    (inner edge fully rounded), every L."""
    from stonelab.ehd import Conductor

    def sdf(r, z):
        return np.hypot(np.maximum(r_in + t / 2 - r, 0.0), z - L / 2) - t / 2
    hf = t / 2 / 6
    rf = graded_faces(0.0, R, [r_in, r_in + t / 2], hf, h_coarse, growth=growth)
    zf = graded_faces(0.0, L, [L / 2 - t / 2, L / 2, L / 2 + t / 2], hf, h_coarse, growth=growth)
    g = AxiGrid(rf, zf, periodic_z=True)
    return g, AxiElectrostatics(g, [Conductor("baffle", sdf, potential=0.0)])


def test_tracers_stay_well_mixed_in_a_densely_baffled_tube():
    """Little's law: flux-weighted tracers entering a steady incompressible cell spend
    V/Q in it on average (they stay well mixed). With the potential flow rebuilt on the
    MAC grid and sampled Pollock-style the tracker does, to a few percent; bilinear
    interpolation of cell-centre velocities piles tracers up in the baffles' shadow.
    The cell: a tube with an orifice-ring baffle (opening 0.6 D, 64% blockage) every 0.35 D.
    The ring has no compiled-kernel distance, so this runs the Python reference tracker; the
    inertial trackers need a conductor shape the compiled kernel knows (rod, disc)."""
    from stonelab.ehd_particles import flow_around_emitters, mac_divergence, mac_potential_flow
    R, U = 0.05, 2.0
    g, es = _baffle_cell(R, 0.035, 0.6 * R, 5e-4)
    flow = PipeFlow(U=U, R=R)
    v, u, ur, uz = mac_potential_flow(es, flow)
    assert np.abs(mac_divergence(g, v, u)).max() < 1e-12
    z = np.zeros((g.nr, g.nz))
    off = SimpleNamespace(E_r=z, E_z=z, rho_ion=z)
    area = np.pi * (g.r_faces[1:] ** 2 - g.r_faces[:-1] ** 2)
    Q = float((u[:, 0] * area).sum())
    V = float(g.volume[~es.solid].sum())
    out = {}
    for name, kw in (("mac", dict(gas_velocity=(ur, uz), gas_faces=(v, u))),
                     ("bilinear", dict(gas_velocity=flow_around_emitters(es, flow)))):
        rng = np.random.default_rng(7)
        n = 4000
        w_ = np.maximum(u[:, 0], 0) * area
        i = rng.choice(g.nr, size=n, p=w_ / w_.sum())
        r = np.sqrt(g.r_faces[i] ** 2 + rng.random(n) * (g.r_faces[i + 1] ** 2 - g.r_faces[i] ** 2))
        p = Parcels(r, np.full(n, 1e-20), np.full(n, 0.5e-6), np.full(n, 1.0 / n), np.zeros(n, int))
        res = track_period(es, off, p, flow, 1e-4, -1, rng, n_classes=1, periodic_wrap=True,
                           settle=False, max_steps=400000, **kw)
        out[name] = float((res.rho_particles * g.volume).sum() / 1e-20) / (V / Q)
    assert abs(out["mac"] - 1) < 0.06, out
    assert out["bilinear"] > 1.2, out          # the check can tell: bilinear sampling fails it
