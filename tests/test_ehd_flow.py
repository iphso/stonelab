"""Checks for the resolved periodic-cell gas flow (stonelab.ehd_flow).

  - Plain pipe: the friction factor from the mean pressure gradient is
    Blasius's, f = 0.316 Re^-1/4, to the mixing length's accuracy, from both
    solvers, and the two agree.
  - A periodically baffled tube (an orifice-ring baffle every 2 tube
    diameters, 36% blockage; the classic baffled-pipe geometry): the coupled
    Newton-Krylov solver and the SIMPLE loop find the same flow, which
    separates at the baffle edge and recirculates behind it.
  - The coupled solver's root is exact: continuity and the bulk-flow
    condition hold to round-off and the momentum residual is below tol.
  - The cell's axial momentum balance closes on the converged flow: G V =
    baffle pressure drag + baffle viscous force + tube-wall shear, and the
    baffle's drag is almost all pressure (a sharp plate normal to the flow).
  - k-omega SST (turbulence="sst"): pipe friction is Blasius's within 5%, on a
    wall-resolved grid and on a coarse wall cell (the Spalding wall function),
    and the baffled cell converges with its momentum balance closed.
  - SST's strain-aware preconditioner (sst_pc="strain"): its flow block is the
    Jacobian of the momentum rows with nu_t's strain dependence (stress limiter)
    kept, to finite-difference accuracy, where the nu_t-frozen block misses it;
    the solve with it reaches the same root.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from stonelab.ehd import AxiElectrostatics, AxiGrid, Conductor, graded_faces  # noqa: E402
from stonelab.ehd_flow import (RHO_AIR, MU_AIR, cell_momentum_balance, solve_cell_flow,  # noqa: E402
                               solve_cell_flow_coupled)



def _pipe(R=0.05, h_wall=2e-5):
    rf = graded_faces(0.0, R, [R], h_wall, 2e-3, growth=1.15)
    return AxiElectrostatics(AxiGrid(rf, np.linspace(0.0, 0.02, 9), periodic_z=True), [])


def _ring_baffle_sdf(z0, r_in, t):
    """An orifice-ring baffle at z0 reaching from the tube wall in to r_in, thickness t, its
    inner edge fully rounded (radius t/2)."""
    def sdf(r, z):
        return np.hypot(np.maximum(r_in + t / 2 - r, 0.0), z - z0) - t / 2
    return sdf


def _baffle_cell(R=0.02, L=0.04, r_in=0.016, t=1e-3):
    """One period of a baffled tube: a grounded ring baffle (opening 0.8 D, 36% blockage) every 2 D."""
    hf = t / 2 / 3
    rf = graded_faces(0.0, R, [r_in, r_in + t / 2], hf, 2e-3, growth=1.25)
    zf = graded_faces(0.0, L, [L / 2 - t / 2, L / 2, L / 2 + t / 2], hf, 2e-3, growth=1.25)
    g = AxiGrid(rf, zf, periodic_z=True)
    return AxiElectrostatics(g, [Conductor("baffle", _ring_baffle_sdf(L / 2, r_in, t), potential=0.0)])


def _friction(f, U, R):
    return 2 * f.G * 2 * R / (RHO_AIR * U ** 2)


def test_pipe_friction_blasius_both_solvers():
    R, U = 0.05, 5.0
    es = _pipe(R)
    re = U * 2 * R * RHO_AIR / MU_AIR
    blasius = 0.316 * re ** -0.25
    new = solve_cell_flow_coupled(es, U)
    old = solve_cell_flow(es, U)
    assert new.converged and old.converged
    assert abs(_friction(new, U, R) / blasius - 1) < 0.03
    assert abs(new.G / old.G - 1) < 5e-3
    assert np.abs(new.uz - old.uz).max() < 0.01 * np.abs(new.uz).max()
    # no disc: the open area is the tube's, so both bulk conditions are the same
    assert abs(new.U_bulk / U - 1) < 1e-8


def test_baffle_cell_coupled_matches_simple():
    es, U = _baffle_cell(), 1.0
    new = solve_cell_flow(es, U, method="coupled")
    assert new.converged
    old = solve_cell_flow(es, U, iters=3000)
    peak = np.abs(new.uz).max()
    assert abs(old.G / new.G - 1) < 0.01
    assert np.abs(old.uz - new.uz).max() < 0.01 * peak
    assert np.abs(old.ur - new.ur).max() < 0.01 * peak
    assert (new.uz < 0).any()                                 # the flow recirculates behind the baffle


def test_coupled_root_is_exact():
    es, U = _baffle_cell(), 1.0
    f = solve_cell_flow_coupled(es, U, tol=1e-9)
    h = f.history[-1]
    assert h["r"] < 1e-8 and h["mass"] < 1e-9
    assert abs(f.history[-1]["G"] - f.history[-2]["G"]) < 1e-6 * f.G
    g = es.g
    ring = np.pi * (g.r_faces[1:] ** 2 - g.r_faces[:-1] ** 2)
    q = (f.u_face * ring[:, None]).sum(0)                     # volume flow through every z-face
    assert np.ptp(q) < 1e-9 * q.mean()
    vol = solve_cell_flow_coupled(es, U, bulk="volume", x0=h["x"])
    assert vol.converged and abs(vol.U_bulk / U - 1) < 1e-8 and vol.G > f.G


def test_baffle_cell_momentum_balance_closes():
    es, U = _baffle_cell(), 1.0
    f = solve_cell_flow_coupled(es, U, bulk="volume")
    assert f.converged
    b = cell_momentum_balance(es, f)
    assert abs(b["closure"]) < 1e-6                           # the discrete operator's own balance
    assert abs(b["physical_closure"]) < 0.01                  # pressure drag + viscous forces + wall shear = G V
    # a sharp plate normal to the flow: its drag is almost all pressure. (pressure_fraction, the
    # pressure drag over G V, exceeds 1 here: the recirculation reverses the tube-wall shear.)
    baffle = b["disc_pressure_drag"] + b["disc_viscous_normal"] + b["disc_viscous_rim"] + b["disc_convective"]
    assert b["disc_pressure_drag"] / baffle > 0.9
    assert b["pressure_fraction"] > 0.5 and b["tube_wall_shear"] < 0
    # SIMPLE stopped well short of convergence: its pressure does not balance G
    early = solve_cell_flow(es, U, iters=150, tol=0)
    assert abs(cell_momentum_balance(es, early)["closure"]) > 10 * abs(b["closure"])


@pytest.mark.parametrize("R, U, h_wall", [(0.05, 5.0, 2e-5),     # wall-resolved, y+ ~ 0.3
                                         (0.08, 2.5, 2e-3)])    # a coarse 2 mm wall cell, y+ ~ 9
def test_sst_pipe_friction_blasius(R, U, h_wall):
    es = _pipe(R, h_wall)
    re = U * 2 * R * RHO_AIR / MU_AIR
    f = solve_cell_flow_coupled(es, U, turbulence="sst")
    assert f.converged and f.turbulence == "sst"
    assert abs(_friction(f, U, R) / (0.316 * re ** -0.25) - 1) < 0.05
    assert (f.k[~es.solid] > 0).all() and (f.omega[~es.solid] > 0).all()


def test_sst_baffle_cell_converges():
    es, U = _baffle_cell(), 1.0
    f = solve_cell_flow_coupled(es, U, bulk="volume", turbulence="sst")
    assert f.converged
    b = cell_momentum_balance(es, f)
    assert abs(b["closure"]) < 1e-6 and abs(b["physical_closure"]) < 0.01
    assert (f.uz < 0).any()


def test_sst_strain_preconditioner_is_the_limiter_jacobian():
    from stonelab import ehd_flow as ef
    es, U = _baffle_cell(), 1.0
    f = solve_cell_flow_coupled(es, U, bulk="volume", turbulence="sst")
    assert f.converged
    o = ef._cell_setup(es, U, None, RHO_AIR, MU_AIR, None, "volume")
    x = f.history[-1]["x"]
    S = ef._CoupledCell(o, "sst", 1e-6, coupling="lower", convection="linear_upwind", pc="auto")
    u, v, p, G = S.unpack(x)
    nc, z = S.nc, np.zeros((o.nr, o.nz))

    class Capture:                         # a "solver" that keeps the matrix it is given
        def factor(self, P):
            self.P = P
            return self

    P = {}
    for mode in ("frozen", "strain"):
        c = Capture()
        S._flow_preconditioner(x, S.nut(u, v, x), z, z, c, mode)
        P[mode] = c.P.tocsr()[S.iperm][:, S.iperm]
    nut_of = S._nut_strain(x)              # nu_t(u, v) with k, omega, F2 held

    def rows(dw):
        uu, vv = u + dw[:nc].reshape(u.shape), v.copy()
        vv[:o.nr] += dw[nc:].reshape(o.nr, o.nz)
        Ru, Rv, _, _ = ef._cell_momentum(o, uu, vv, p, G, nut_of(uu, vv), S.wall_fn)
        d = np.zeros((o.nr, o.nz))
        d[1:] = Rv
        return np.concatenate([Ru.ravel(), d.ravel()])

    free = np.concatenate([~S.fix_u.ravel(), ~S.fix_v.ravel()])
    free[nc:nc + o.nz] = False                                  # the axis v rows
    w = np.zeros(S.nm)
    w[:2 * nc] = np.random.default_rng(1).standard_normal(2 * nc) * free
    J = (rows(1e-7 * w[:2 * nc]) - rows(0 * w[:2 * nc])) / 1e-7
    err = {m: np.linalg.norm(((P[m] @ w)[:2 * nc] - J)[free]) / np.linalg.norm(J[free]) for m in P}
    assert err["strain"] < 1e-5 and err["frozen"] > 1e-2
    g = solve_cell_flow_coupled(es, U, bulk="volume", turbulence="sst", sst_pc="strain")
    assert g.converged and abs(g.G / f.G - 1) < 1e-8
