"""Gas flow through one periodic emitter cell, resolved: the tube wall and the
emitter as no-slip walls, and (optionally) the ion wind -- the Coulomb body
force rho_ion E the corona puts on the gas.

Why: stonelab.ehd_particles moves drops in the pipe's 1/7-power profile plus a
potential-flow correction around the emitters. That misses two things that
are first order when the emitter is a bluff body (a disc, a ring, a nozzle):
  - separation: a disc of 30-60% of the tube diameter is a bluff body; the
    flow separates at its edge and the cell between emitters recirculates;
  - the ion wind: the corona's body force can build 10-100 Pa across a
    centimetre-scale emitter-to-wall gap, enough to drive radial jets of
    several m/s against a bulk flow of a few m/s.

Equations (steady, incompressible, axisymmetric r-z, periodic in z):
  rho (u . grad) u = -grad p + div(mu_eff (grad u + grad u^T)) + f_ion + G z_hat
G is the mean axial pressure gradient that carries the prescribed bulk flow
(adjusted every iteration so the flux through the cell holds U). mu_eff =
mu + rho nu_t. Two closures for nu_t:
  - "mixing_length" (the default): nu_t = l_m^2 |S| with a mixing length
    kappa d (van Driest damped, capped at 0.14 R as in Nikuradse's profile), d
    the distance to the nearest wall -- tube or emitter, so the shear layer off
    the disc edge makes its own turbulence. The crudest closure that sees both
    walls; it over-mixes disc wakes (OpenFOAM SST comparison, 2026-10-22).
  - "sst" (solve_cell_flow_coupled only): Menter's k-omega SST, 2003 form,
    term for term OpenFOAM's kOmegaSST (see _sst_residual), solved fully coupled
    with the flow.

Numerics: staggered (MAC) finite volume on the corona's own graded grid, so
f_ion needs no interpolation between grids; first-order upwind convection
(the coupled solver can use limited linear upwind, second order: on the
2 mm cells of a dense cell upwind's numerical viscosity, ~U dx / 2, exceeds
SST's nu_t); emitter cells are solid (stair-cased: the grid is ~20 um at the disc edge).
Viscous links from a velocity node to a solid wall use the node-to-wall
distance (half a cell), not the distance to the ghost node inside the solid.
Linear systems go through stonelab.gridsolve.

Two solvers for the same discrete equations (one coefficient routine,
_momentum_coeffs, feeds both):
  - solve_cell_flow (method="simple", the default): SIMPLE with
    under-relaxation. It is a pseudo-time march with a step of about one cell
    transit time, so the slow development of a disc wake takes 10^4 iterations
    or more, and its stopping test (mass residual plus G steady over 50
    iterations) can fire early, at a turning point of G. Its pressure is then
    not the converged one either (cell_momentum_balance shows it).
  - solve_cell_flow_coupled (or method="coupled"): Newton-Krylov on u, v, p and
    G (and k, omega with turbulence="sst") together, with pseudo-transient
    continuation. Its roots are exact fixed points of the SIMPLE loop. A few
    seconds per cell.

cell_momentum_balance(es, flow) checks a converged flow: G V = emitter pressure
drag + emitter viscous force + tube-wall shear, term by term from the discrete
operator.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp

from . import gridsolve, runstore

MU_AIR = 1.81e-5
RHO_AIR = 1.15
KAPPA = 0.41

# k-omega SST (Menter, Kuntz & Langtry 2003), OpenFOAM's kOmegaSST defaults
SST = dict(alphaK1=0.85, alphaK2=1.0, alphaOmega1=0.5, alphaOmega2=0.856, beta1=0.075, beta2=0.0828,
           gamma1=5 / 9, gamma2=0.44, betaStar=0.09, a1=0.31, b1=1.0, c1=10.0)
SPALDING_E = 9.8          # OpenFOAM's wall-function E (B = ln E / kappa = 5.57)
YPLUS_LAM = 11.53         # OpenFOAM's laminar/log switch, here the centre of a smooth blend


@dataclass
class CellFlow:
    """Result: cell-centred velocities (nr, nz) as ehd_particles wants them, face
    velocities, pressure, eddy viscosity, the driving gradient and residuals."""
    ur: np.ndarray
    uz: np.ndarray
    u_face: np.ndarray        # axial velocity at z faces (nr, nz)
    v_face: np.ndarray        # radial velocity at r faces (nr + 1, nz)
    p: np.ndarray
    nut: np.ndarray
    G: float
    U_bulk: float
    residuals: list
    converged: bool
    history: list = None      # coupled solver: per Newton step {r, r_rms, mass, G, cfl, gmres, t}
    k: np.ndarray = None      # turbulence="sst": turbulent kinetic energy (m^2/s^2), cells
    omega: np.ndarray = None  # turbulence="sst": specific dissipation (1/s), cells
    turbulence: str = "mixing_length"


def _wall_distances(g, es):
    """(distance to the tube wall, distance to the nearest emitter) per cell."""
    rc, zc = np.meshgrid(g.rc, g.zc, indexing="ij")
    d_e = np.full(rc.shape, np.inf)
    for c in es.conductors:
        d_e = np.minimum(d_e, np.maximum(c.sdf(rc, zc), 0.0))
    return g.r_faces[-1] - rc, d_e


# ---------------------------------------------------------------------------
# The discretization shared by both solvers
# ---------------------------------------------------------------------------

def _cell_setup(es, U, body_force, rho, mu, u_star, bulk):
    """The flow-independent arrays."""
    g = es.g
    assert g.periodic_z, "the cell flow is periodic in z"
    nr, nz = g.nr, g.nz
    rf, rc, zf, zc = g.r_faces, g.rc, g.z_faces, g.zc
    R = rf[-1]
    dr, dz = np.diff(rf), np.diff(zf)
    solid = es.solid.copy()
    fr, fz = (np.zeros((nr, nz)), np.zeros((nr, nz))) if body_force is None else body_force
    fr = np.where(solid, 0.0, fr)
    fz = np.where(solid, 0.0, fz)
    ring = np.pi * (rf[1:] ** 2 - rf[:-1] ** 2)
    jm = (np.arange(nz) - 1) % nz
    jp = (np.arange(nz) + 1) % nz
    dzu = 0.5 * (dz[jm] + dz)
    dzc_up = 0.5 * (dz + dz[jp])
    u_solid = solid | solid[:, jm]
    v_solid = np.zeros((nr + 1, nz), bool)
    v_solid[1:nr] = solid[1:] | solid[:-1]
    v_solid[0] = v_solid[nr] = True
    y_w, y_e = _wall_distances(g, es)
    if u_star is None:
        re = U * 2 * R * rho / mu
        f = 0.316 * re ** -0.25 if re > 4000 else 64 / max(re, 1.0)
        u_star = U * np.sqrt(f / 8)
    # Nikuradse's pipe mixing length from the tube wall (reproduces Blasius friction), and near an
    # emitter kappa times the distance to it; the smaller wins; van Driest damping on each wall
    damp = lambda y: 1 - np.exp(-y * u_star * rho / mu / 26)
    sw = 1 - np.clip(y_w / R, 0, 1)
    lm_w = R * (0.14 - 0.08 * sw ** 2 - 0.06 * sw ** 4) * damp(y_w)
    lm_e = np.where(np.isfinite(y_e), KAPPA * y_e * damp(np.where(np.isfinite(y_e), y_e, 1.0)), np.inf)
    lm = np.minimum(lm_w, lm_e)
    lm[solid] = 0.0
    fluid_ring = np.array([ring[~solid[:, j]].sum() for j in range(nz)])
    I = np.arange(1, nr)
    w = ((rf[I] - rc[I - 1]) / (rc[I] - rc[I - 1]))[:, None]
    Av = np.pi * (rc[I] ** 2 - rc[I - 1] ** 2)
    if bulk == "open_area":   # solve_cell_flow's: the mean over cell rows of flux / open area
        flux_w = ring[:, None] / fluid_ring[None, :] / nz
    elif bulk == "volume":    # the volume flow itself: flux / tube area (the same through every plane)
        flux_w = np.broadcast_to(ring[:, None] / (np.pi * R ** 2) / nz, (nr, nz))
    else:
        raise ValueError(f"cell flow: bulk {bulk!r} (open_area or volume)")
    # ---- viscous links to solid walls (geometric conductance per unit viscosity, split into the
    # part of the CV face that is wall -- molecular viscosity over the node-to-wall distance -- and
    # the rest, over the node-to-node distance as in the interior)
    # u faces, radial link (i, i+1) at rf[i+1]: the u-CV face spans zc[j-1]..zc[j]
    drc = rc[1:] - rc[:-1]
    A_ul = 2 * np.pi * rf[1:-1, None] * dzu[None, :]
    fN = (0.5 * dz[jm][None, :] * solid[1:][:, jm] + 0.5 * dz[None, :] * solid[1:]) / dzu[None, :]
    fS = (0.5 * dz[jm][None, :] * solid[:-1][:, jm] + 0.5 * dz[None, :] * solid[:-1]) / dzu[None, :]
    uw_out = u_solid[1:] & ~u_solid[:-1]           # node i free, the node beyond the wall at rf[i+1] fixed
    uw_in = u_solid[:-1] & ~u_solid[1:]
    gu_rest = np.where(uw_out, 1 - fN, np.where(uw_in, 1 - fS, 1.0)) * A_ul / drc[:, None]
    gu_wall = np.where(uw_out, A_ul * fN / (rf[1:-1] - rc[:-1])[:, None],
                       np.where(uw_in, A_ul * fS / (rc[1:] - rf[1:-1])[:, None], 0.0))
    # v faces (interior r faces I), axial link (j, j+1) at zf[j+1]: the v-CV face spans rc[I-1]..rc[I]
    A1 = (np.pi * (rf[I] ** 2 - rc[I - 1] ** 2))[:, None]
    A2 = (np.pi * (rc[I] ** 2 - rf[I] ** 2))[:, None]
    fT = (A1 * solid[I - 1][:, jp] + A2 * solid[I][:, jp]) / Av[:, None]
    fB = (A1 * solid[I - 1] + A2 * solid[I]) / Av[:, None]
    vsI = v_solid[I]
    vw_top = vsI[:, jp] & ~vsI
    vw_bot = vsI & ~vsI[:, jp]
    gv_rest = np.where(vw_top, 1 - fT, np.where(vw_bot, 1 - fB, 1.0)) * Av[:, None] / dzc_up[None, :]
    gv_wall = np.where(vw_top, Av[:, None] * fT / (0.5 * dz[None, :]),
                       np.where(vw_bot, Av[:, None] * fB / (0.5 * dz[jp][None, :]), 0.0))
    if not WALL_LINK_FIX:     # the old treatment (ghost node inside the solid), for comparison
        gu_rest, gu_wall = A_ul / drc[:, None], np.zeros_like(A_ul)
        gv_rest, gv_wall = Av[:, None] / dzc_up[None, :] * np.ones((1, nz)), np.zeros((nr - 1, nz))
    open_faces = (~u_solid) | (~u_solid[:, jp]) | (~v_solid[:nr]) | (~v_solid[1:])
    return SimpleNamespace(
        nr=nr, nz=nz, rf=rf, rc=rc, zf=zf, zc=zc, R=R, dr=dr, dz=dz, solid=solid, ring=ring, jm=jm, jp=jp,
        dzu=dzu, dzc_up=dzc_up, u_solid=u_solid, v_solid=v_solid, lm=lm, u_star=u_star, rho=rho, mu=mu,
        fluid_ring=fluid_ring, flux_w=flux_w, I=I, w=w, vol_u=ring[:, None] * dzu[None, :],
        Av=Av, Ar=2 * np.pi * rf[:, None] * dz[None, :], fzu=0.5 * (fz[:, jm] + fz), frv=(1 - w) * fr[I - 1] + w * fr[I],
        U=U, gu_rest=gu_rest, gu_wall=gu_wall, gv_rest=gv_rest, gv_wall=gv_wall, closed=solid | ~open_faces)


WALL_LINK_FIX = True


def _strain2(o, u, v):
    """2 S:S on cell-centred gradients (axisymmetric: S_rr, S_zz, S_thth = v/r, S_rz)."""
    jm, jp, dz, rc = o.jm, o.jp, o.dz, o.rc
    ucell = np.where(o.solid, 0.0, 0.5 * (u + u[:, jp]))
    vcell = np.where(o.solid, 0.0, 0.5 * (v[1:] + v[:-1]))
    dudr = np.gradient(ucell, rc, axis=0)
    dvdz = (np.roll(vcell, -1, 1) - np.roll(vcell, 1, 1)) / (dz + 0.5 * (dz[jm] + dz[jp]))[None, :]
    dudz = (u[:, jp] - u) / dz[None, :]
    dvdr = (v[1:] - v[:-1]) / o.dr[:, None]
    return 2 * (dudz ** 2 + dvdr ** 2 + (vcell / rc[:, None]) ** 2) + (dudr + dvdz) ** 2


def _cell_nut(o, u, v):
    """nu_t = l_m^2 |S| on cell-centred gradients: solve_cell_flow's formula, unrelaxed."""
    return o.lm ** 2 * np.sqrt(_strain2(o, u, v))


def _spalding_uplus(re_y, iters=12):
    """u+ from Spalding's law of the wall given Re_y = |u| y / nu (= u+ y+): Newton on
    ln(u+ y+(u+)) = ln Re_y (nearly linear in u+ in the log region) from the laminar upper bound
    sqrt(Re_y), capped at the log law's value plus 5."""
    k, E = KAPPA, SPALDING_E
    up = np.minimum(np.sqrt(re_y), np.log(np.maximum(E * re_y, 1.0)) / k + 5.0)
    lr = np.log(re_y)
    for _ in range(iters):
        ku = k * up
        ex = np.exp(ku)
        yp = up + (ex - 1 - ku - ku ** 2 / 2 - ku ** 3 / 6) / E
        dyp = 1 + k * (ex - 1 - ku - ku ** 2 / 2) / E
        up = np.maximum(up - (np.log(up * yp) - lr) / (1 / up + dyp / yp), 0.5 * up)
    return up


def _wall_mu(o, u_p):
    """Effective wall viscosity on the tube wall from Spalding's law (OpenFOAM's
    nutUSpaldingWallFunction): tau_w = mu_w |u_P| / y_P. mu_w -> mu as y+ -> 0."""
    y = o.R - o.rc[-1]
    re_y = np.maximum(np.abs(u_p) * y * o.rho / o.mu, 1e-12)
    up = _spalding_uplus(re_y)
    return o.mu * re_y / up ** 2


def _momentum_coeffs(o, u, v, nut, wall_fn=False):
    """Upwind finite-volume coefficients of both momentum equations, for the given velocity and
    nu_t: a_P u_P - sum a_nb u_nb = sources. Axial (z faces, (nr, nz)) and radial (interior
    r faces, (nr - 1, nz)). wall_fn: tube-wall shear from Spalding's law instead of mu u/y."""
    rho, mu, ring, rf, rc, dz, dr, jm, jp = o.rho, o.mu, o.ring, o.rf, o.rc, o.dz, o.dr, o.jm, o.jp
    nr, nz, R, dzu = o.nr, o.nz, o.R, o.dzu
    mue = mu + rho * nut
    # ---- axial, z-face (i, j)
    Fz_t = rho * 0.5 * (u + u[:, jp]) * ring[:, None]           # through cell j's centre plane (outward up)
    Fz_b = rho * 0.5 * (u[:, jm] + u) * ring[:, None]           # through cell j-1's centre plane (inward)
    Dz_t = mue * ring[:, None] / dz[None, :]
    Dz_b = mue[:, jm] * ring[:, None] / dz[jm][None, :]
    vbar = 0.5 * (v[:, jm] + v)                                 # v at (r-face i, z-face j)
    Fr_o = rho * vbar[1:] * 2 * np.pi * rf[1:, None] * dzu[None, :]
    Fr_i = rho * vbar[:-1] * 2 * np.pi * rf[:-1, None] * dzu[None, :]
    mu_c = 0.25 * (mue[1:] + mue[:-1] + mue[1:, jm] + mue[:-1, jm])   # at (rf[1..nr-1], z-face)
    Dl = mu_c * o.gu_rest + mu * o.gu_wall
    Dr_o = np.zeros((nr, nz))
    Dr_o[:-1] = Dl
    Dr_i = np.zeros((nr, nz))
    Dr_i[1:] = Dl
    mu_w = _wall_mu(o, u[-1]) if wall_fn else mu
    Dwall = mu_w * 2 * np.pi * R * dzu / (R - rc[-1])
    aT, aB = Dz_t + np.maximum(-Fz_t, 0), Dz_b + np.maximum(Fz_b, 0)
    aN, aS = Dr_o + np.maximum(-Fr_o, 0), Dr_i + np.maximum(Fr_i, 0)
    aN[-1] = 0.0
    aS[0] = 0.0
    aP = Dz_t + np.maximum(Fz_t, 0) + Dz_b + np.maximum(-Fz_b, 0) + Dr_o + np.maximum(Fr_o, 0) + Dr_i + np.maximum(-Fr_i, 0)
    aP[-1] += Dwall - Dr_o[-1] - np.maximum(Fr_o[-1], 0)
    aP[0] -= Dr_i[0] + np.maximum(-Fr_i[0], 0)
    # ---- radial, r-face (i, j), i = 1..nr-1
    I, w, Av = o.I, o.w, o.Av
    Fo = rho * 0.5 * (v[I] + v[I + 1]) * 2 * np.pi * rc[I, None] * dz[None, :]
    Fi = rho * 0.5 * (v[I - 1] + v[I]) * 2 * np.pi * rc[I - 1, None] * dz[None, :]
    u_rf = (1 - w) * u[I - 1] + w * u[I]                          # u at (rf[i], z-face j)
    Ft = rho * u_rf[:, jp] * Av[:, None]                         # through z-face j+1 (out, up)
    Fb = rho * u_rf * Av[:, None]                                # through z-face j (in)
    Do = mue[I] * 2 * np.pi * rc[I, None] * dz[None, :] / dr[I, None]
    Di = mue[I - 1] * 2 * np.pi * rc[I - 1, None] * dz[None, :] / dr[I - 1, None]
    mu_z = 0.5 * (mue[I - 1] + mue[I])
    Dt = 0.5 * (mu_z + mu_z[:, jp]) * o.gv_rest + mu * o.gv_wall
    Db = np.roll(Dt, 1, 1)
    aNv, aSv = Do + np.maximum(-Fo, 0), Di + np.maximum(Fi, 0)
    aTv, aBv = Dt + np.maximum(-Ft, 0), Db + np.maximum(Fb, 0)
    aPv = Do + np.maximum(Fo, 0) + Di + np.maximum(-Fi, 0) + Dt + np.maximum(Ft, 0) + Db + np.maximum(-Fb, 0)
    vol_v = Av[:, None] * dz[None, :]
    aPv = aPv + 2 * mu_z * vol_v / rf[I, None] ** 2              # hoop stress
    aNv[-1] = 0.0                                                 # wall v = 0
    aSv[0] = 0.0                                                  # axis v = 0
    return SimpleNamespace(aP=aP, aT=aT, aB=aB, aN=aN, aS=aS, aPv=aPv, aNv=aNv, aSv=aSv, aTv=aTv, aBv=aBv,
                           vol_v=vol_v, Fz_t=Fz_t, Fz_b=Fz_b, Fr_o=Fr_o, Fr_i=Fr_i, Dz_t=Dz_t, Dz_b=Dz_b, Fo=Fo, Ft=Ft,
                           Dr_o=Dr_o, Dr_i=Dr_i, Dwall=Dwall)


def _vanalbada(a, b):
    """van Albada's limited mean of two slopes: smooth, ~ the mean when they agree, ~ 0 when they
    disagree in sign or size."""
    return (a * b * (a + b)) / (a * a + b * b + 1e-300)


def _lu_z(phi, free, xs, xf, F, L):
    """Linear-upwind (second-order, van Albada-limited) correction to upwind convection along z
    (periodic, axis 1): the extra net outflow F (phi_face - phi_upwind) per node. Node j and j+1
    share face j at xf[j]; F[:, j] is the flux from j to j+1. First order wherever the upwind,
    far-upwind or downwind node is fixed (a wall)."""
    n = phi.shape[1]
    jm, jp = (np.arange(n) - 1) % n, (np.arange(n) + 1) % n
    jpp = jp[jp]
    d = (xs[jp] - xs) % L                                       # node j to node j+1
    s = (phi[:, jp] - phi) / d[None, :]                         # slope across face j
    gp = _vanalbada(s[:, jm], s)                                # at node j (F > 0)
    gm = _vanalbada(s[:, jp], s)                                # at node j+1 (F < 0)
    okp = free & free[:, jm] & free[:, jp]
    okm = free & free[:, jp] & free[:, jpp]
    cp = np.where(okp, ((xf - xs) % L)[None, :] * gp, 0.0)
    cm = np.where(okm, -((xs[jp] - xf) % L)[None, :] * gm, 0.0)
    corr = np.maximum(F, 0) * cp + np.minimum(F, 0) * cm
    return corr - corr[:, jm]


def _lu_r(phi, free, xs, xf, F):
    """_lu_z along r (axis 0, not periodic): faces k = 0..n-2 between nodes k and k+1 at xf[k],
    F[k] the flux from k to k+1."""
    n = phi.shape[0]
    s = (phi[1:] - phi[:-1]) / (xs[1:] - xs[:-1])[:, None]     # (n-1)
    corr = np.zeros_like(s)
    if n >= 3:
        # F > 0 across face k (k >= 1): upwind node k, slopes s[k-1], s[k]
        okp = free[1:-1] & free[:-2] & free[2:]
        cp = np.where(okp, (xf[1:] - xs[1:-1])[:, None] * _vanalbada(s[:-1], s[1:]), 0.0)
        corr[1:] += np.maximum(F[1:], 0) * cp
        # F < 0 across face k (k <= n-3): upwind node k+1, slopes s[k+1], s[k]
        okm = free[1:-1] & free[:-2] & free[2:]
        cm = np.where(okm, -(xs[1:-1] - xf[:-1])[:, None] * _vanalbada(s[1:], s[:-1]), 0.0)
        corr[:-1] += np.minimum(F[:-1], 0) * cm
    out = np.zeros_like(phi)
    out[:-1] += corr
    out[1:] -= corr
    return out


def _cell_momentum(o, u, v, p, G, nut, wall_fn=False, ho=False):
    """Axial (z-faces) and radial (interior r-faces) momentum residuals of the discretization
    without under-relaxation, and their diagonal coefficients. ho: linear-upwind convection
    (second order) instead of upwind; the coefficients stay upwind's."""
    c = _momentum_coeffs(o, u, v, nut, wall_fn)
    jm, jp, I = o.jm, o.jp, o.I
    u_n, u_s = np.zeros_like(u), np.zeros_like(u)
    u_n[:-1], u_s[1:] = u[1:], u[:-1]
    Ru = (c.aP * u - c.aT * u[:, jp] - c.aB * u[:, jm] - c.aN * u_n - c.aS * u_s
          - (p[:, jm] - p) * o.ring[:, None] - (o.fzu + G) * o.vol_u)
    Ru = np.where(o.u_solid, 0.0, Ru)
    vI = v[I]
    Rv = (c.aPv * vI - c.aNv * v[I + 1] - c.aSv * v[I - 1] - c.aTv * vI[:, jp] - c.aBv * vI[:, jm]
          - (p[I - 1] - p[I]) * o.Ar[I] - o.frv * c.vol_v)
    if ho:
        L = o.zf[-1] - o.zf[0]
        fu = ~o.u_solid
        Ru = Ru + _lu_z(u, fu, o.zf[:-1], o.zc, c.Fz_t, L) + _lu_r(u, fu, o.rc, o.rf[1:-1], c.Fr_o[:-1])
        fv = ~o.v_solid[I]
        Rv = Rv + _lu_z(vI, fv, o.zc, o.zf[1:], c.Ft, L) + _lu_r(vI, fv, o.rf[I], o.rc[I][:-1], c.Fo[:-1])
    Ru = np.where(o.u_solid, 0.0, Ru)
    Rv = np.where(o.v_solid[I], 0.0, Rv)
    return Ru, Rv, c.aP, c.aPv


@runstore.hook("ehd_flow.solve_cell_flow")
def solve_cell_flow(es, U, body_force=None, turbulent=True, rho=RHO_AIR, mu=MU_AIR, u_star=None,
                    iters=4000, alpha_u=0.6, alpha_p=0.3, tol=1e-5, verbose=False, method="simple") -> CellFlow:
    """Steady flow through the periodic cell of `es` (stonelab.ehd.AxiElectrostatics on a
    periodic-z AxiGrid) at bulk velocity U. body_force: (f_r, f_z) cell arrays, N/m^3.
    method="coupled" hands the same problem to solve_cell_flow_coupled (iters, alpha_*, tol
    are then the SIMPLE loop's and ignored)."""
    if method == "coupled":
        return solve_cell_flow_coupled(es, U, body_force=body_force, turbulent=turbulent, rho=rho, mu=mu,
                                       u_star=u_star, verbose=verbose)
    if method != "simple":
        raise ValueError(f"solve_cell_flow: method {method!r} (simple or coupled)")
    o = _cell_setup(es, U, body_force, rho, mu, u_star, "open_area")
    nr, nz, rc, R = o.nr, o.nz, o.rc, o.R
    solid, ring, jm, jp, I = o.solid, o.ring, o.jm, o.jp, o.I
    u_solid, v_solid, fluid_ring = o.u_solid, o.v_solid, o.fluid_ring

    # initial state: the pipe's 1/7-power profile
    u = np.where(u_solid, 0.0, (U * 60 / 49) * np.clip(1 - rc / R, 0, 1)[:, None] ** (1 / 7) * np.ones((1, nz)))
    v = np.zeros((nr + 1, nz))
    p = np.zeros((nr, nz))
    nut = np.zeros((nr, nz))
    G = 4 * (rho * o.u_star ** 2) / (2 * R)                         # wall shear balance for the pipe alone
    res, res_G = [], []
    idx = np.arange(nr * nz).reshape(nr, nz)
    idv = np.arange((nr - 1) * nz).reshape(nr - 1, nz)

    def cell_vel(u, v):
        uc = 0.5 * (u + u[:, jp])
        vc = 0.5 * (v[1:] + v[:-1])
        return np.where(solid, 0.0, vc), np.where(solid, 0.0, uc)

    for it in range(iters):
        if turbulent:
            nut = 0.5 * nut + 0.5 * _cell_nut(o, u, v)
        c = _momentum_coeffs(o, u, v, nut)
        # ---------------- axial momentum, z-face (i, j)
        b = (p[:, jm] - p) * ring[:, None] + o.fzu * o.vol_u
        aPr = c.aP / alpha_u
        b = b + (1 - alpha_u) * aPr * u
        A = _assemble(aPr, [(c.aT, idx[:, jp]), (c.aB, idx[:, jm]), (c.aN, np.roll(idx, -1, 0)), (c.aS, np.roll(idx, 1, 0))],
                      idx, u_solid, keep_n=c.aN != 0, keep_s=c.aS != 0)
        b = np.where(u_solid, 0.0, b)
        # the mean gradient G as a Lagrange multiplier for the flow rate: the predictor is linear in G,
        # u = u0 + G u1 with u1 the response to a unit gradient (same matrix), so G is exact each iteration
        lu = gridsolve.grid_solver(nr, nz, periodic=True).factor(A)
        u0 = lu.solve(b.ravel()).reshape(nr, nz)
        u1 = lu.solve(np.where(u_solid, 0.0, o.vol_u).ravel()).reshape(nr, nz)
        q0 = float(np.mean((u0 * ring[:, None]).sum(0) / fluid_ring))
        q1 = float(np.mean((u1 * ring[:, None]).sum(0) / fluid_ring))
        G = (U - q0) / q1
        un = u0 + G * u1
        du = np.where(u_solid, 0.0, ring[:, None] / aPr)
        # ---------------- radial momentum, r-face (i, j), i = 1..nr-1
        bv = (p[I - 1] - p[I]) * o.Ar[I] + o.frv * c.vol_v
        aPvr = c.aPv / alpha_u
        bv = bv + (1 - alpha_u) * aPvr * v[I]
        vs = v_solid[I]
        Av_ = _assemble(aPvr, [(c.aTv, idv[:, jp]), (c.aBv, idv[:, jm]), (c.aNv, np.roll(idv, -1, 0)), (c.aSv, np.roll(idv, 1, 0))],
                        idv, vs, keep_n=c.aNv != 0, keep_s=c.aSv != 0)
        bv = np.where(vs, 0.0, bv)
        vn = np.zeros_like(v)
        vn[I] = gridsolve.solve(Av_, bv.ravel(), nr - 1, nz, periodic=True).reshape(nr - 1, nz)
        dv = np.zeros_like(v)
        dv[I] = np.where(vs, 0.0, o.Ar[I] / aPvr)
        # ---------------- pressure correction
        imb = rho * ((un[:, jp] - un) * ring[:, None] + vn[1:] * o.Ar[1:] - vn[:-1] * o.Ar[:-1])
        aTp = rho * du[:, jp] * ring[:, None]
        aBp = rho * du * ring[:, None]
        aNp = rho * dv[1:] * o.Ar[1:]
        aSp = rho * dv[:-1] * o.Ar[:-1]
        aPp = aTp + aBp + aNp + aSp
        pin = np.unravel_index(np.argmax(np.where(solid, -1, rc[:, None] * 0 + 1)), solid.shape)
        Ap = _assemble(aPp, [(aTp, idx[:, jp]), (aBp, idx[:, jm]), (aNp, np.roll(idx, -1, 0)), (aSp, np.roll(idx, 1, 0))],
                       idx, solid | (aPp <= 0), keep_n=aNp != 0, keep_s=aSp != 0, pin=pin)
        rhs = np.where(solid | (aPp <= 0), 0.0, -imb)
        rhs[pin] = 0.0
        pc = gridsolve.solve(Ap, rhs.ravel(), nr, nz, periodic=True).reshape(nr, nz)
        u = un + du * (pc[:, jm] - pc)
        v = vn.copy()
        v[1:nr] += dv[1:nr] * (pc[:-1] - pc[1:])
        u = np.where(u_solid, 0.0, u)
        v = np.where(v_solid, 0.0, v)
        p = p + alpha_p * pc
        # ---------------- hold the bulk flow: flux through the cell's bottom face
        Ub = float((u[:, 0] * ring).sum() / max(fluid_ring[0], 1e-30)) if not u_solid[:, 0].any() else \
            float(np.mean([(u[:, j] * ring).sum() / fluid_ring[j] for j in range(nz)]))
        r_mass = float(np.abs(imb).sum() / (rho * U * np.pi * R ** 2))
        res.append(r_mass)
        if verbose and it % 50 == 0:
            print(f"  cell flow it {it}: mass residual {r_mass:.2e}, U_bulk {Ub:.3f}, G {G:.3f} Pa/m")
        g_hist = res_G.append(G) or res_G
        if it > 100 and r_mass < tol and abs(g_hist[-1] - g_hist[-50]) < 1e-3 * abs(G):
            break
    vcell, ucell = cell_vel(u, v)
    return CellFlow(ur=vcell, uz=ucell, u_face=u, v_face=v, p=p, nut=nut, G=G, U_bulk=Ub, residuals=res,
                    converged=bool(res[-1] < max(tol * 10, 1e-4) and abs(Ub - U) < 1e-2 * U
                                   and len(res_G) > 50 and abs(res_G[-1] - res_G[-50]) < 1e-2 * abs(G)))


def _assemble(aP, links, index, fixed, keep_n=None, keep_s=None, pin=None):
    """Sparse matrix: aP on the diagonal, -a_nb to each neighbour. Rows in `fixed` become
    identity rows (value 0) and their columns are dropped from the other rows."""
    n = index.size
    rows, cols, vals = [index.ravel()], [index.ravel()], [np.where(fixed, 1.0, aP).ravel()]
    fixed_flat = fixed.ravel()
    for k, (a, nb) in enumerate(links):
        m = ~fixed
        if k == 2 and keep_n is not None:
            m = m & keep_n
        if k == 3 and keep_s is not None:
            m = m & keep_s
        r, c, a_ = index[m], nb[m], a[m]
        ok = ~fixed_flat[c]
        rows.append(r[ok]); cols.append(c[ok]); vals.append(-a_[ok])
    A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    if pin is not None:
        A = A.tolil()
        k = index[pin]
        A[k, :] = 0
        A[k, k] = 1.0
        A = A.tocsc()
    return A


# ---------------------------------------------------------------------------
# k-omega SST
# ---------------------------------------------------------------------------
#
# Cell-centred finite volume on the same grid: first-order upwind convection with the MAC face
# mass fluxes (so continuity holds for k and omega exactly as for the flow), central diffusion
# with the face mean of mu + rho sigma nu_t. The unknowns are ln k and ln omega, which keeps both
# positive through Newton steps of any size.
# Walls, as OpenFOAM's standard wall functions set them:
#   - k: zero gradient (kqRWallFunction);
#   - omega: fixed in every wall-adjacent cell (omegaWallFunction) at
#     sqrt(omega_vis^2 + omega_log^2), omega_vis = 6 nu / (beta1 y^2), omega_log =
#     sqrt(k) / (Cmu^1/4 kappa y), y the cell centre's distance to the wall face. On the disc the
#     grid is ~20 um (y+ < 1) and omega_vis is the whole of it, as in OpenFOAM's y+ < 1 mesh.
#   - momentum: the tube wall's shear from Spalding's law (nutUSpaldingWallFunction) on the
#     u faces of the last cell row. That row is coarse on these grids (y+ ~ 5-15 at the cell
#     centre), so it is a wall function there; on the resolved disc it reduces to mu u / y.
#   - production in the tube-wall cells: OpenFOAM's log-law value u_tau^2 Cmu^1/4 sqrt(k) /
#     (kappa y), blended smoothly with the resolved one around y+ = 11.53 (OpenFOAM switches).
# Wall distance: the exact distance to the faces of es.solid's cells and to the tube wall.

def _segment_distance(o, segs_r, segs_z):
    """Distance from every cell centre to axis-aligned wall segments, periodic in z.
    segs_r: (r, z0, z1) segments at constant r; segs_z: (z, r0, r1) at constant z."""
    L = o.zf[-1] - o.zf[0]
    rc, zc = np.meshgrid(o.rc, o.zc, indexing="ij")
    rc, zc = rc.ravel(), zc.ravel()
    d = np.full(rc.shape, np.inf)
    for segs, along_z in ((segs_r, True), (segs_z, False)):
        for a in range(0, len(segs), 64):
            s = np.asarray(segs[a:a + 64], float)
            if along_z:
                rr, z0, z1 = s[:, 0], s[:, 1], s[:, 2]
                zm, h = 0.5 * (z0 + z1), 0.5 * (z1 - z0)
                t = (zc[:, None] - zm[None, :] + L / 2) % L - L / 2
                dz_ = np.maximum(np.abs(t) - h[None, :], 0.0)
                dr_ = rc[:, None] - rr[None, :]
            else:
                zz, r0, r1 = s[:, 0], s[:, 1], s[:, 2]
                t = (zc[:, None] - zz[None, :] + L / 2) % L - L / 2
                dz_ = np.abs(t)
                dr_ = np.maximum(np.maximum(r0[None, :] - rc[:, None], rc[:, None] - r1[None, :]), 0.0)
            d = np.minimum(d, np.hypot(dr_, dz_).min(1))
    return d.reshape(o.nr, o.nz)


def _sst_setup(o):
    nr, nz, s, rf, zf, jm, jp = o.nr, o.nz, o.solid, o.rf, o.zf, o.jm, o.jp
    fix = o.closed.copy()
    ii, jj = np.nonzero(s)
    segs_r, segs_z = [], []
    for i, j in zip(ii, jj):
        if i + 1 < nr and not s[i + 1, j]:
            segs_r.append((rf[i + 1], zf[j], zf[j + 1]))
        if i > 0 and not s[i - 1, j]:
            segs_r.append((rf[i], zf[j], zf[j + 1]))
        if not s[i, jp[j]]:
            segs_z.append((zf[j + 1], rf[i], rf[i + 1]))
        if not s[i, jm[j]]:
            segs_z.append((zf[j], rf[i], rf[i + 1]))
    y = (o.R - o.rc)[:, None] * np.ones((1, nz))
    if segs_r or segs_z:
        y = np.minimum(y, _segment_distance(o, segs_r, segs_z))
    y = np.where(fix, 1.0, y)
    # wall-adjacent cells and their normal distance to the nearest adjacent wall face
    yw = np.full((nr, nz), np.inf)
    yw[-1] = o.R - o.rc[-1]
    sN = np.zeros_like(s); sN[:-1] = s[1:]
    sS = np.zeros_like(s); sS[1:] = s[:-1]
    yw = np.where(sN, np.minimum(yw, (rf[1:] - o.rc)[:, None]), yw)
    yw = np.where(sS, np.minimum(yw, (o.rc - rf[:-1])[:, None]), yw)
    yw = np.where(s[:, jp] | s[:, jm], np.minimum(yw, 0.5 * o.dz[None, :]), yw)
    wcell = np.isfinite(yw) & ~fix
    tube = np.zeros_like(s); tube[-1] = True
    tube &= ~fix
    # face conductances (geometry) between two open cells
    gz = np.where(fix | fix[:, jm], 0.0, o.ring[:, None] / (0.5 * (o.dz[jm] + o.dz))[None, :])
    gr = np.where(fix[1:] | fix[:-1], 0.0, o.Ar[1:nr] / (o.rc[1:] - o.rc[:-1])[:, None])
    # cell-centred gradient stencils: neighbours across closed cells / the axis / the wall mirror
    okN = np.zeros_like(s); okN[:-1] = ~fix[1:]
    okS = np.zeros_like(s); okS[1:] = ~fix[:-1]
    okT, okB = ~fix[:, jp], ~fix[:, jm]
    L = zf[-1] - zf[0]
    zc = o.zc
    zT = zc[jp] + np.where(jp == 0, L, 0.0)
    zB = zc[jm] - np.where(jm == nz - 1, L, 0.0)
    rN = np.where(okN, np.r_[o.rc[1:], o.rc[-1]][:, None], o.rc[:, None])
    rS = np.where(okS, np.r_[o.rc[0], o.rc[:-1]][:, None], o.rc[:, None])
    zTT = np.where(okT, zT[None, :], zc[None, :])
    zBB = np.where(okB, zB[None, :], zc[None, :])
    den_r, den_z = rN - rS, zTT - zBB
    return SimpleNamespace(fix=fix, y=y, yw=np.where(wcell, yw, 1.0), wcell=wcell, tube=tube, gz=gz, gr=gr,
                           okN=okN, okS=okS, okT=okT, okB=okB,
                           inv_r=np.where(den_r > 0, 1 / np.where(den_r > 0, den_r, 1), 0.0),
                           inv_z=np.where(den_z > 0, 1 / np.where(den_z > 0, den_z, 1), 0.0),
                           V=o.ring[:, None] * o.dz[None, :])


def _cgrad(o, T, phi):
    """Cell-centred gradient (d/dr, d/dz), zero normal gradient into closed cells and walls."""
    pN = np.empty_like(phi); pN[:-1] = phi[1:]; pN[-1] = phi[-1]
    pS = np.empty_like(phi); pS[1:] = phi[:-1]; pS[0] = phi[0]
    pN = np.where(T.okN, pN, phi)
    pS = np.where(T.okS, pS, phi)
    pT = np.where(T.okT, phi[:, o.jp], phi)
    pB = np.where(T.okB, phi[:, o.jm], phi)
    return (pN - pS) * T.inv_r, (pT - pB) * T.inv_z


def _transport(o, T, Fz, Fr, phi, Gam):
    """Net outflow (upwind convection + diffusion) of a cell quantity, and its diagonal coefficient."""
    jm, jp = o.jm, o.jp
    Gz = 0.5 * (Gam + Gam[:, jm]) * T.gz                       # bottom face of each cell
    fz = np.maximum(Fz, 0) * phi[:, jm] - np.maximum(-Fz, 0) * phi - Gz * (phi - phi[:, jm])
    Gr = 0.5 * (Gam[1:] + Gam[:-1]) * T.gr                     # r faces 1..nr-1
    Fri = Fr[1:-1]
    fr = np.maximum(Fri, 0) * phi[:-1] - np.maximum(-Fri, 0) * phi[1:] - Gr * (phi[1:] - phi[:-1])
    net = fz[:, jp] - fz
    net[:-1] += fr
    net[1:] -= fr
    aP = Gz + Gz[:, jp] + np.maximum(Fz[:, jp], 0) + np.maximum(-Fz, 0) + np.maximum(Fr[1:], 0) + np.maximum(-Fr[:-1], 0)
    aP[:-1] += Gr
    aP[1:] += Gr
    return net, aP


def _jump_sum(o, T, phi):
    """Per cell, the sum over its open faces of conductance times |phi_neighbour - phi_P|."""
    jz = T.gz * np.abs(phi - phi[:, o.jm])                      # bottom faces
    jr = T.gr * np.abs(phi[1:] - phi[:-1])                      # r faces 1..nr-1
    out = jz + jz[:, o.jp]
    out[:-1] += jr
    out[1:] += jr
    return out


def _sst_residual(o, T, u, v, k, w, frozen=None, ho=False):
    """Raw residuals of the k and omega equations (kg/s times k or omega: net outflow minus
    sources, per cell), their diagonals, the wall omega and nu_t. Term by term OpenFOAM-10's
    kOmegaSST (incompressible): F1, F2 with CDkOmegaPlus = max(CDkOmega, 1e-10) and arg1 <= 10;
    nu_t = a1 k / max(a1 omega, b1 F2 sqrt(S2)); Pk = min(nu_t S2, c1 betaStar k omega);
    omega production gamma min(S2, (c1/a1) betaStar omega max(a1 omega, b1 F2 sqrt(S2)));
    cross diffusion (1 - F1) CDkOmega. frozen: (F1, F2) to hold (the preconditioner's Jacobian)."""
    c = SST
    rho, mu = o.rho, o.mu
    nu = mu / rho
    y = T.y
    S2 = _strain2(o, u, v)
    dkr, dkz = _cgrad(o, T, k)
    dwr, dwz = _cgrad(o, T, w)
    CD = 2 * c["alphaOmega2"] * (dkr * dwr + dkz * dwz) / w
    if frozen is None:
        sk = np.sqrt(k)
        CDp = np.maximum(CD, 1e-10)
        arg1 = np.minimum(np.minimum(np.maximum(sk / (c["betaStar"] * w * y), 500 * nu / (y ** 2 * w)),
                                     4 * c["alphaOmega2"] * k / (CDp * y ** 2)), 10.0)
        F1 = np.tanh(arg1 ** 4)
        arg2 = np.minimum(np.maximum(2 * sk / (c["betaStar"] * w * y), 500 * nu / (y ** 2 * w)), 100.0)
        F2 = np.tanh(arg2 ** 2)
    else:
        F1, F2 = frozen
    sS = np.sqrt(S2)
    nut = c["a1"] * k / np.maximum(c["a1"] * w, c["b1"] * F2 * sS)
    nut = np.where(T.fix, 0.0, nut)
    blend = lambda a, b: F1 * (a - b) + b
    Gk = mu + rho * blend(c["alphaK1"], c["alphaK2"]) * nut
    Gw = mu + rho * blend(c["alphaOmega1"], c["alphaOmega2"]) * nut
    Fz = rho * u * o.ring[:, None]
    Fr = rho * v * o.Ar
    netk, aPk = _transport(o, T, Fz, Fr, k, Gk)
    netw, aPw = _transport(o, T, Fz, Fr, w, Gw)
    if ho:            # limited linear upwind (OpenFOAM's case: limitedLinear 1)
        L = o.zf[-1] - o.zf[0]
        free = ~T.fix
        for phi, net in ((k, netk), (w, netw)):
            net += _lu_z(phi, free, o.zc, o.zf[1:], Fz[:, o.jp], L) + _lu_r(phi, free, o.rc, o.rf[1:-1], Fr[1:-1])
    G = nut * S2
    cmu25 = c["betaStar"] ** 0.25
    if T.tube.any():   # tube-wall cells: the log-law production, blended in above y+ ~ 11.5
        uc = 0.5 * (u[-1] + u[-1, o.jp])
        yP = o.R - o.rc[-1]
        utau2 = _wall_mu(o, uc) / rho * np.abs(uc) / yP
        G_log = utau2 * cmu25 * np.sqrt(k[-1]) / (KAPPA * yP)
        yplus = cmu25 * yP * np.sqrt(k[-1]) / nu
        lam = 0.5 * (1 + np.tanh((yplus - YPLUS_LAM) / 2.0))
        G = G.copy()
        G[-1] = np.where(T.tube[-1], (1 - lam) * G[-1] + lam * G_log, G[-1])
    Pk = np.minimum(G, c["c1"] * c["betaStar"] * k * w)
    beta = blend(c["beta1"], c["beta2"])
    gam = blend(c["gamma1"], c["gamma2"])
    GbyNu = np.minimum(S2, (c["c1"] / c["a1"]) * c["betaStar"] * w * np.maximum(c["a1"] * w, c["b1"] * F2 * sS))
    rV = rho * T.V
    Rk = netk - rV * (Pk - c["betaStar"] * w * k)
    Rw = netw - rV * (gam * GbyNu - beta * w ** 2 + (1 - F1) * CD)
    aPk = aPk + rV * c["betaStar"] * w
    aPw = aPw + 2 * rV * beta * w
    # the pseudo-time diagonals also carry the sources' magnitude (production linearizes to a negative
    # diagonal: a cell where it beats destruction and outflow would otherwise step the wrong way)
    # and the diffusivity's own dependence (Gamma ~ nu_t ~ k / omega): a cell far below its
    # neighbours' k draws more inflow as its k rises, a negative diagonal again
    sPk = aPk + rV * Pk / k + 0.5 * rho * blend(c["alphaK1"], c["alphaK2"]) * nut / k * _jump_sum(o, T, k)
    sPw = (aPw + rV * (gam * GbyNu + np.maximum((1 - F1) * CD, 0)) / w
           + 0.5 * rho * blend(c["alphaOmega1"], c["alphaOmega2"]) * nut / w * _jump_sum(o, T, w))
    ww = np.sqrt((6 * nu / (c["beta1"] * T.yw ** 2)) ** 2 + k / (cmu25 * KAPPA * T.yw) ** 2)
    return SimpleNamespace(Rk=Rk, Rw=Rw, aPk=aPk, aPw=aPw, sPk=sPk, sPw=sPw, ww=ww, nut=nut, F1=F1, F2=F2)


def _sst_initial(o, T, u, v, nut):
    """k and omega from a mixing-length state: Bradshaw's -u'v' = a1 k, so k = nu_t |S| / a1 and
    omega = k / nu_t, with k and nu_t floored at OpenFOAM's case initialisation (5% intensity, length
    0.07 R), omega at least the sublayer's 6 nu / (beta1 y^2); omega_wall in the wall cells."""
    c = SST
    nu = o.mu / o.rho
    S = np.sqrt(_strain2(o, u, v))
    k0 = 1.5 * (0.05 * o.U) ** 2                                   # OpenFOAM's case initialisation:
    nut0 = np.sqrt(k0) * c["betaStar"] ** 0.25 * 0.07 * o.R          # 5% intensity, l = 0.07 R
    k = np.maximum(nut * S / c["a1"], k0)
    w = np.maximum(k / np.maximum(nut, nut0), 6 * nu / (c["beta1"] * T.y ** 2))   # >= the viscous sublayer's
    cmu25 = c["betaStar"] ** 0.25
    ww = np.sqrt((6 * nu / (c["beta1"] * T.yw ** 2)) ** 2 + k / (cmu25 * KAPPA * T.yw) ** 2)
    w = np.where(T.wcell, ww, w)
    k = np.where(T.fix, 1.0, k)
    w = np.where(T.fix, 1.0, w)
    return np.log(k), np.log(w)


# ---------------------------------------------------------------------------
# Coupled Newton-Krylov solver for the same discrete equations
# ---------------------------------------------------------------------------
#
# Unknowns: u at every z-face, v at every interior r-face, p in every cell, and G (and ln k, ln
# omega per cell with SST). The residual is solve_cell_flow's discretization with the
# under-relaxation taken out and nu_t of the current state (SIMPLE's relaxed nu_t has the same
# fixed point), so a root here is a fixed point of the SIMPLE loop and the other way round.
#
# Each step solves (J + a_P/CFL) dx = -F, the backward-Euler step of a local pseudo-time
# step a_P/CFL (pseudo-transient continuation), with GMRES:
#   - J times a vector: a finite difference of the full residual (the exact Jacobian, nu_t
#     dependence and the upwind switches included);
#   - the preconditioner: a sparse LU (stonelab.gridsolve, so wck's kernels natively and in the
#     browser) of the Jacobian with nu_t frozen, assembled by coloured finite differences. Its
#     stencil is one cell either way, so the grid's nested dissection stays cheap; nu_t's two-cell
#     reach would double the separators. Its continuity rows carry -eps_p on the pressure diagonal
#     so every front has a pivot (the exact matrix is a saddle point).
#   - with SST, a second LU for the k-omega block (velocity and F1, F2 frozen), applied after the
#     flow block with the flow-to-turbulence coupling (production, convection) as one
#     finite-difference product: block Gauss-Seidel. nu_t's effect on the flow is left to GMRES.
#     The k and omega rows are scaled by U / k and U / omega (frozen per step), which puts them in
#     the momentum rows' units (a change of ln k by du/U weighs as a velocity change du). Their
#     pseudo-time diagonal also carries the production's magnitude and that of the diffusivity's
#     dependence on k and omega: both linearize to negative diagonals (a cell with k far below its
#     neighbours', or production beating destruction), and without them the first steps drive
#     such a cell's k to zero.
#   - with convection="linear_upwind" the preconditioner is still the upwind Jacobian (defect
#     correction inside GMRES).
#   Where SST's stress limiter is active (nu_t = a1 k / (F2 S), ~30% of a disc cell) the shear stress
#   does not depend on the strain, which the nu_t-frozen flow block cannot see: GMRES then needs
#   60-90 iterations near the root. sst_pc="strain" keeps that dependence (nu_t with k, omega and
#   F2 held, differentiated through the strain: two cells' reach, coloured with periods 5 x 4 /
#   4 x 5, entries beyond the frozen stencil kept only where nonzero, i.e. near limited cells);
#   GridLU then cuts two-cell separators, and GMRES needs 15-30. Its LU costs 2-3x the frozen
#   one, so the default ("auto") switches to it only once the frozen block is seen to fail.
# CFL starts at ~1 (about SIMPLE's relaxation) and grows as the residual falls (switched evolution
# relaxation), so the last steps are Newton's and converge quadratically.

class _CoupledCell:
    """The coupled system's layout, residual and preconditioner. Unknowns per cell (i, j): u at
    the z-face below it, v at the r-face inside it (i = 0: the axis, fixed at 0), p; then G;
    then (SST) ln k and ln omega per cell.
    Faces next to solid cells, solid cells' p and cells with no open face are fixed rows (x = 0);
    the first open cell's p is pinned to 0, as in solve_cell_flow."""

    # the nu_t-frozen momentum stencils, (row, column) -> (di range, dj range), and the colouring
    # periods that keep two perturbed columns of one colour out of every row's stencil
    REACH = {("u", "u"): ((-1, 1), (-1, 1)), ("u", "v"): ((0, 1), (-1, 0)),
             ("v", "u"): ((-1, 0), (0, 1)), ("v", "v"): ((-1, 1), (-1, 1))}
    PERIOD = (3, 3)
    # with nu_t's strain dependence kept (SST, pc="strain"): nu_t of a cell depends on the faces one
    # cell around it and a face's row on nu_t one cell around it, so two cells' reach; colouring
    # periods per column kind
    REACH_NUT = {("u", "u"): ((-2, 2), (-1, 1)), ("u", "v"): ((-1, 2), (-2, 1)),
                 ("v", "u"): ((-2, 1), (-1, 2)), ("v", "v"): ((-1, 1), (-2, 2))}
    PERIOD_NUT = {"u": (5, 4), "v": (4, 5)}

    def __init__(self, o, turbulence, eps_p, coupling=True, convection="upwind", pc="frozen"):
        self.o, self.eps_p = o, eps_p
        if pc not in ("frozen", "strain", "auto"):
            raise ValueError(f"cell flow: preconditioner {pc!r} (frozen, strain or auto)")
        self.pc = pc if turbulence == "sst" else "frozen"
        if convection not in ("upwind", "linear_upwind"):
            raise ValueError(f"cell flow: convection {convection!r} (upwind or linear_upwind)")
        self.ho = convection == "linear_upwind"
        self.turbulence = turbulence
        self.sst = turbulence == "sst"
        self.wall_fn = self.sst
        self.coupling = coupling
        nr, nz = o.nr, o.nz
        self.nc = nc = nr * nz
        self.nm = 3 * nc + 1
        self.n = self.nm + (2 * nc if self.sst else 0)
        self.fix_u = o.u_solid.copy()
        self.fix_v = o.v_solid[:nr].copy()
        self.fix_p = o.closed.copy()
        self.pin = np.unravel_index(np.flatnonzero(~self.fix_p.ravel())[0], (nr, nz))
        self.off = {"u": 0, "v": nc, "p": 2 * nc}
        # per flow-preconditioner kind: the colour groups and the finite-difference blocks
        self.fd = {}
        for mode in ("frozen",) if self.pc == "frozen" else ("frozen", "strain") if self.pc == "auto" else ("strain",):
            if mode == "strain":
                self.reach, self.fperiod = self.REACH_NUT, self.PERIOD_NUT
            else:
                self.reach, self.fperiod = self.REACH, {"u": self.PERIOD, "v": self.PERIOD}
            self._colours()
            self._pattern()
            self.fd[mode] = (self.groups, self.fd_blocks)
        self._slots()
        if self.sst:
            self.T = _sst_setup(o)
            self._turb_pattern()

    # ---- state
    def unpack(self, x):
        o, nc = self.o, self.nc
        v = np.zeros((o.nr + 1, o.nz))
        v[:o.nr] = x[nc:2 * nc].reshape(o.nr, o.nz)
        return x[:nc].reshape(o.nr, o.nz), v, x[2 * nc:3 * nc].reshape(o.nr, o.nz), x[3 * nc]

    def unpack_t(self, x):
        o, nc, nm = self.o, self.nc, self.nm
        return x[nm:nm + nc].reshape(o.nr, o.nz), x[nm + nc:nm + 2 * nc].reshape(o.nr, o.nz)

    def pack(self, u, v, p, G, xk=None, xw=None):
        parts = [u.ravel(), v[:self.o.nr].ravel(), p.ravel(), [G]]
        if self.sst:
            parts += [xk.ravel(), xw.ravel()]
        return np.concatenate(parts)

    def nut(self, u, v, x=None):
        if self.sst:
            xk, xw = self.unpack_t(x)
            return _sst_residual(self.o, self.T, u, v, np.exp(xk), np.exp(xw)).nut
        if self.turbulence == "mixing_length":
            return _cell_nut(self.o, u, v)
        return np.zeros((self.o.nr, self.o.nz))

    def tscale(self, x):
        """The k and omega rows' scales at x (held for one Newton step)."""
        u, v, _, _ = self.unpack(x)
        xk, xw = self.unpack_t(x)
        k, w = np.exp(xk), np.exp(xw)
        tr = _sst_residual(self.o, self.T, u, v, k, w)
        return SimpleNamespace(k=k, w=w, aPw=tr.aPw)

    def _turb_rows(self, tr, xk, xw, ts):
        o, T = self.o, self.T
        Rk = tr.Rk * o.U / ts.k
        Rw = tr.Rw * o.U / ts.w
        Rw = np.where(T.wcell, (xw - np.log(tr.ww)) * ts.aPw * o.U, Rw)
        Rk = np.where(T.fix, xk, Rk)
        Rw = np.where(T.fix, xw, Rw)
        return Rk, Rw

    def residual(self, x, ts=None):
        """(F, a_P of the u rows, a_P of the v rows, a_P of the k and omega rows or None):
        F = momentum u, momentum v (row 0: the axis), continuity (kg/s), the bulk-flow
        condition, and (SST) the scaled k and omega rows."""
        o = self.o
        u, v, p, G = self.unpack(x)
        tr = None
        if self.sst:
            xk, xw = self.unpack_t(x)
            tr = _sst_residual(o, self.T, u, v, np.exp(xk), np.exp(xw), ho=self.ho)
            nut = tr.nut
        else:
            nut = self.nut(u, v)
        Ru, Rv, aP, aPv = _cell_momentum(o, u, v, p, G, nut, self.wall_fn, self.ho)
        Rvp = np.zeros((o.nr, o.nz))
        Rvp[1:] = Rv
        C = o.rho * ((u[:, o.jp] - u) * o.ring[:, None] + v[1:] * o.Ar[1:] - v[:-1] * o.Ar[:-1])
        C = np.where(self.fix_p, p, C)
        C[self.pin] = p[self.pin]
        q = float((u * o.flux_w).sum()) - o.U
        aPvp = np.ones((o.nr, o.nz))
        aPvp[1:] = aPv
        parts = [Ru.ravel(), Rvp.ravel(), C.ravel(), [q]]
        aPt = None
        if self.sst:
            if ts is None:
                ts = SimpleNamespace(k=np.exp(xk), w=np.exp(xw), aPw=tr.aPw)
            Rk, Rw = self._turb_rows(tr, xk, xw, ts)
            parts += [Rk.ravel(), Rw.ravel()]
            # the rows' own diagonals in the scaled units (for the pseudo-time step and the merit)
            aPt = (np.where(self.T.fix, 1.0, tr.sPk * o.U),
                   np.where(self.T.fix, 1.0, np.where(self.T.wcell, ts.aPw, tr.sPw) * o.U))
        return np.concatenate(parts), aP, aPvp, aPt

    def turb_residual(self, x, ts, frozen=None, ho=False):
        u, v, _, _ = self.unpack(x)
        xk, xw = self.unpack_t(x)
        tr = _sst_residual(self.o, self.T, u, v, np.exp(xk), np.exp(xw), frozen, ho)
        Rk, Rw = self._turb_rows(tr, xk, xw, ts)
        return np.concatenate([Rk.ravel(), Rw.ravel()])

    # ---- preconditioner structure
    def _colour_cells(self, fixed, period=None):
        o = self.o
        ci, cj = self.PERIOD if period is None else period
        nreg = (o.nz // cj) * cj              # periodic z: columns past the last full period get their own colours
        j = np.arange(o.nz)
        jc = np.where(j < nreg, j % cj, cj + (j - nreg))
        col = (np.arange(o.nr)[:, None] % ci) * (cj + o.nz - nreg) + jc[None, :]
        c = np.where(fixed, -1, col)
        groups = [c == k for k in np.unique(c[c >= 0])]
        colour = np.full(c.shape, -1)
        for k, m in enumerate(groups):
            colour[m] = k
        return groups, colour

    def _colours(self):
        self.groups, self.colour = {}, {}
        for kind, fixed in (("u", self.fix_u), ("v", self.fix_v)):
            self.groups[kind], self.colour[kind] = self._colour_cells(fixed, self.fperiod[kind])

    def _pattern(self):
        o, nc, off = self.o, self.nc, self.off
        nr, nz = o.nr, o.nz
        idx = np.arange(nc).reshape(nr, nz)
        fix = {"u": self.fix_u, "v": self.fix_v, "p": self.fix_p}
        ii, jj = np.meshgrid(np.arange(nr), np.arange(nz), indexing="ij")
        self.fd_blocks = []
        for (kr, kc), ((a0, a1), (b0, b1)) in self.reach.items():
            R_, C_ = [], []
            for di in range(a0, a1 + 1):
                for dj in range(b0, b1 + 1):
                    ic, jc = ii + di, (jj + dj) % nz
                    ok = ~fix[kr] & (ic >= 0) & (ic < nr)
                    icc = np.clip(ic, 0, nr - 1)
                    ok &= ~fix[kc][icc, jc]
                    R_.append(idx[ok]); C_.append(idx[icc[ok], jc[ok]])
            key = np.unique(np.concatenate(R_).astype(np.int64) * nc + np.concatenate(C_))
            r, c = key // nc, key % nc
            # (entries outside the nu_t-frozen stencil only carry nu_t's strain dependence: zero where
            # the stress limiter is off, dropped then)
            frozen_reach = self.REACH[(kr, kc)]
            di = c // nz - r // nz
            dj = (c % nz - r % nz + nz // 2) % nz - nz // 2
            extra = ~((di >= frozen_reach[0][0]) & (di <= frozen_reach[0][1])
                      & (dj >= frozen_reach[1][0]) & (dj <= frozen_reach[1][1]))
            self.fd_blocks.append((kc, 0 if kr == "u" else 1, r + off[kr], c + off[kc], self.colour[kc].ravel()[c], r,
                                   extra if extra.any() else None))
        # the state-independent entries
        R, C, V = [], [], []

        def add(rows, cols, vals, mask):
            R.append(rows[mask]); C.append(cols[mask]); V.append(np.broadcast_to(vals, mask.shape)[mask])

        ring = np.broadcast_to(o.ring[:, None], (nr, nz))
        fu, fv, fp = self.fix_u, self.fix_v, self.fix_p
        jm, jp = o.jm, o.jp
        nG = self.nm - 1
        add(idx + off["u"], idx + off["p"], ring, ~fu & ~fp)                        # -(p[j-1] - p[j]) ring
        add(idx + off["u"], idx[:, jm] + off["p"], -ring, ~fu & ~fp[:, jm])
        add(idx + off["u"], np.full_like(idx, nG), -o.vol_u, ~fu)                  # -G vol
        mv_ = ~fv.copy(); mv_[0] = False
        Ar = o.Ar[:nr]
        add(idx + off["v"], idx + off["p"], Ar, mv_ & ~fp)                          # -(p[i-1] - p[i]) A_r
        add(idx + off["v"], np.roll(idx, 1, 0) + off["p"], -Ar, mv_ & ~np.roll(fp, 1, 0))
        mc = ~fp.copy(); mc[self.pin] = False                                       # continuity
        add(idx + off["p"], idx[:, jp] + off["u"], o.rho * ring, mc & ~fu[:, jp])
        add(idx + off["p"], idx + off["u"], -o.rho * ring, mc & ~fu)
        mn = mc.copy(); mn[-1] = False
        add(idx + off["p"], np.roll(idx, -1, 0) + off["v"], o.rho * o.Ar[1:nr + 1], mn & ~np.roll(fv, -1, 0))
        add(idx + off["p"], idx + off["v"], -o.rho * Ar, mc & ~fv)
        one = np.ones((nr, nz))
        for k in ("u", "v", "p"):
            add(idx + off[k], idx + off[k], one, fix[k])
        add(idx + off["p"], idx + off["p"], one, idx == idx[self.pin])
        # pressure regularization of the open continuity rows (preconditioner only)
        add(idx + off["p"], idx + off["p"], -self.eps_p * 2 * ring, mc)
        add(np.full_like(idx, nG), idx + off["u"], o.flux_w, ~fu)                  # the bulk-flow row
        self.const = np.concatenate(R), np.concatenate(C), np.concatenate(V)
        self.diag_u = idx[~fu]
        self.diag_v = idx[~fv]

    def _turb_pattern(self):
        """The k-omega block's stencil (the cell and its four neighbours, both fields) and colours."""
        o, nc = self.o, self.nc
        nr, nz = o.nr, o.nz
        fix = self.T.fix
        self.tgroups, tcol = self._colour_cells(fix)
        idx = np.arange(nc).reshape(nr, nz)
        ii, jj = np.meshgrid(np.arange(nr), np.arange(nz), indexing="ij")
        R_, C_ = [], []
        for di, dj in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            ic, jc = ii + di, (jj + dj) % nz
            ok = ~fix & (ic >= 0) & (ic < nr)
            icc = np.clip(ic, 0, nr - 1)
            ok &= ~fix[icc, jc]
            R_.append(idx[ok]); C_.append(idx[icc[ok], jc[ok]])
        r, c = np.concatenate(R_), np.concatenate(C_)
        self.tpat = (r, c, tcol.ravel()[c])
        self.tfix = idx[fix]

    def _slots(self):
        """Unknown -> solver slot. Slots go per cell (its u, v and p slots), and a pivot for a cell's
        p must come from a face held in the same front: an open face of that cell. By default a cell
        holds its bottom u-face and inner v-face; cells whose two are both closed (just above a disc,
        on the axis) take an adjacent open face instead, by a minimum-cost matching of cells to
        faces (cost 1 for a default face, 2 for a neighbour's)."""
        from scipy.sparse.csgraph import min_weight_full_bipartite_matching
        nc, nr, nz = self.nc, self.o.nr, self.o.nz
        need = ~self.fix_p.copy()
        need[self.pin] = False
        cells = np.flatnonzero(need.ravel())
        ci, cj = cells // nz, cells % nz
        free = np.concatenate([~self.fix_u.ravel(), ~self.fix_v.ravel()])
        rows, cols, w = [], [], []
        for fi, fj, kind, cost in ((ci, cj, 0, 1.0), (ci, (cj + 1) % nz, 0, 2.0), (ci, cj, 1, 1.0), (ci + 1, cj, 1, 2.0)):
            f = kind * nc + np.clip(fi, 0, nr - 1) * nz + fj
            ok = (fi < nr) & free[f]
            rows.append(np.flatnonzero(ok)); cols.append(f[ok]); w.append(np.full(ok.sum(), cost))
        B = sp.csr_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(len(cells), 2 * nc))
        match = min_weight_full_bipartite_matching(B)[1]
        slot_face = np.full(2 * nc, -1)
        taken = np.zeros(2 * nc, bool)
        for c, f in zip(cells, match):
            slot_face[f if f % nc == c else (f // nc) * nc + c] = f
            taken[f] = True
        own = ~taken & (slot_face < 0)
        slot_face[own] = np.flatnonzero(own)
        taken |= own
        slot_face[slot_face < 0] = np.flatnonzero(~taken)     # the few displaced faces, in order
        self.perm = np.arange(self.nm)
        self.perm[:2 * nc] = slot_face
        self.iperm = np.argsort(self.perm)

    def _nut_strain(self, x):
        """nu_t(u, v) with k, omega and F2 held at x (SST): the stress limiter's strain dependence."""
        o, c = self.o, SST
        u, v, _, _ = self.unpack(x)
        xk, xw = self.unpack_t(x)
        k, w = np.exp(xk), np.exp(xw)
        F2 = _sst_residual(o, self.T, u, v, k, w).F2
        a1k, a1w, b1F2 = c["a1"] * k, c["a1"] * w, c["b1"] * F2
        return lambda u, v: np.where(self.T.fix, 0.0, a1k / np.maximum(a1w, b1F2 * np.sqrt(_strain2(o, u, v))))

    def _flow_preconditioner(self, x, nut, shift_u, shift_v, solver, mode="frozen"):
        o = self.o
        u, v, p, G = self.unpack(x)
        groups, fd_blocks = self.fd[mode]
        nut_of = self._nut_strain(x) if mode == "strain" else (lambda u, v: nut)
        Ru0, Rv0, _, _ = _cell_momentum(o, u, v, p, G, nut_of(u, v), self.wall_fn)
        h = 1e-7 * o.U
        dR = {}
        for kind in ("u", "v"):
            out = []
            for m in groups[kind]:
                up, vp = u, v
                if kind == "u":
                    up = u + h * m
                else:
                    vp = v.copy()
                    vp[:o.nr] += h * m
                Ru, Rv, _, _ = _cell_momentum(o, up, vp, p, G, nut_of(up, vp), self.wall_fn)
                dv = np.zeros((o.nr, o.nz))
                dv[1:] = Rv - Rv0
                out.append(np.stack([(Ru - Ru0).ravel(), dv.ravel()]) / h)
            dR[kind] = np.array(out)                                    # (colour, row kind, nc)
        rows, cols, vals = [self.const[0]], [self.const[1]], [self.const[2]]
        for kc, rk, r, c, col, rloc, extra in fd_blocks:
            val = dR[kc][col, rk, rloc]
            if extra is not None:
                keep = ~extra | (val != 0)
                r, c, val = r[keep], c[keep], val[keep]
            rows.append(r); cols.append(c)
            vals.append(val)
        rows += [self.diag_u + self.off["u"], self.diag_v + self.off["v"]]
        cols += [self.diag_u + self.off["u"], self.diag_v + self.off["v"]]
        vals += [shift_u.ravel()[self.diag_u], shift_v.ravel()[self.diag_v]]
        ip = self.iperm
        vals = np.concatenate(vals)
        if not np.all(np.isfinite(vals)):
            raise FloatingPointError("coupled cell flow: non-finite Jacobian")
        P = sp.csc_matrix((vals, (ip[np.concatenate(rows)], ip[np.concatenate(cols)])), shape=(self.nm, self.nm))
        if solver is None:
            import scipy.sparse.linalg as spla
            lu = spla.splu(P)
        else:
            lu = solver.factor(P)
        perm = self.perm
        return lambda b: lu.solve(b[perm])[ip]

    def _turb_preconditioner(self, x, ts, shift_t):
        o, T, nc = self.o, self.T, self.nc
        u, v, _, _ = self.unpack(x)
        xk, xw = self.unpack_t(x)
        tr = _sst_residual(o, T, u, v, np.exp(xk), np.exp(xw))
        frozen = (tr.F1, tr.F2)
        R0 = self.turb_residual(x, ts, frozen)
        h = 1e-7
        nm = self.nm
        dR = []
        for kind in (0, 1):
            out = []
            for m in self.tgroups:
                xp = x.copy()
                xp[nm + kind * nc: nm + (kind + 1) * nc] += h * m.ravel()
                out.append((self.turb_residual(xp, ts, frozen) - R0) / h)
            dR.append(np.array(out))                                     # (colour, 2 nc)
        r, c, col = self.tpat
        rows, cols, vals = [], [], []
        for rk in (0, 1):
            for ck in (0, 1):
                rows.append(r + rk * nc); cols.append(c + ck * nc)
                vals.append(dR[ck][col, r + rk * nc])
        for rk in (0, 1):
            rows.append(self.tfix + rk * nc); cols.append(self.tfix + rk * nc); vals.append(np.ones(len(self.tfix)))
        free = np.flatnonzero(~T.fix.ravel())
        for rk in (0, 1):
            rows.append(free + rk * nc); cols.append(free + rk * nc); vals.append(shift_t[rk].ravel()[free])
        vals = np.concatenate(vals)
        if not np.all(np.isfinite(vals)):
            raise FloatingPointError("coupled cell flow: non-finite k-omega Jacobian")
        P = sp.csc_matrix((vals, (np.concatenate(rows), np.concatenate(cols))), shape=(2 * nc, 2 * nc))
        solver = gridsolve.grid_solver(o.nr, o.nz, per_cell=2, periodic=True)
        if solver is None:
            import scipy.sparse.linalg as spla
            return spla.splu(P).solve
        return solver.factor(P).solve

    def preconditioner(self, x, shift_u, shift_v, solver, ts=None, shift_t=None, mode="frozen"):
        """Factor the flow Jacobian (nu_t frozen, or with mode "strain" its strain dependence kept)
        plus the pseudo-time shift, and with SST the k-omega block; returns b -> P^-1 b. (Keeping
        nu_t's derivative inside the one-cell stencil, truncated, made a worse preconditioner:
        GMRES stalled and one ring-plate cell diverged.)"""
        u, v, _, _ = self.unpack(x)
        Mf = self._flow_preconditioner(x, self.nut(u, v, x), shift_u, shift_v, solver, mode)
        if not self.sst:
            return Mf
        Mt = self._turb_preconditioner(x, ts, shift_t)
        nm, nc = self.nm, self.nc
        mode = self.coupling
        F0 = self.residual(x, ts)[0] if mode else None
        T0 = self.turb_residual(x, ts) if mode else None
        U = self.o.U

        def a_tm(zf):     # the k-omega rows' response to a flow change (finite difference, first order)
            s = 1e-7 / max(np.abs(zf[:2 * nc]).max() / U, 1e-30)
            xp = x.copy()
            xp[:nm] += s * zf
            return (self.turb_residual(xp, ts) - T0) / s

        def a_mt(zt):     # the flow rows' response to a k-omega change (through nu_t)
            s = 1e-7 / max(np.abs(zt).max(), 1e-30)
            xp = x.copy()
            xp[nm:] += s * zt
            return (self.residual(xp, ts)[0][:nm] - F0[:nm]) / s

        def apply(b):
            bm, bt = b[:nm], b[nm:]
            if mode == "upper":
                zt = Mt(bt)
                return np.concatenate([Mf(bm - a_mt(zt)), zt])
            zf = Mf(bm)
            if not mode:
                return np.concatenate([zf, Mt(bt)])
            zt = Mt(bt - a_tm(zf))        # block Gauss-Seidel, flow first
            if mode == "sym":             # and back: the k-omega correction's effect on the flow
                zf = Mf(bm - a_mt(zt))
            return np.concatenate([zf, zt])
        return apply


def _gmres(A, b, M, rtol, maxiter=40):
    """Right-preconditioned GMRES without restarts (modified Gram-Schmidt, Givens rotations):
    (x, iterations) with |A x - b| <= rtol |b| or maxiter reached."""
    beta = np.linalg.norm(b)
    if beta == 0:
        return np.zeros_like(b), 0
    V = np.zeros((maxiter + 1, len(b)))
    Z = np.zeros((maxiter, len(b)))
    H = np.zeros((maxiter + 1, maxiter))
    cs, sn = np.zeros(maxiter), np.zeros(maxiter)
    g = np.zeros(maxiter + 1)
    g[0] = beta
    V[0] = b / beta
    for k in range(maxiter):
        Z[k] = M(V[k])
        w = A(Z[k])
        for i in range(k + 1):
            H[i, k] = w @ V[i]
            w -= H[i, k] * V[i]
        H[k + 1, k] = np.linalg.norm(w)
        if H[k + 1, k] > 0:
            V[k + 1] = w / H[k + 1, k]
        for i in range(k):
            H[i, k], H[i + 1, k] = cs[i] * H[i, k] + sn[i] * H[i + 1, k], -sn[i] * H[i, k] + cs[i] * H[i + 1, k]
        d = np.hypot(H[k, k], H[k + 1, k])
        cs[k], sn[k] = H[k, k] / d, H[k + 1, k] / d
        H[k, k], H[k + 1, k] = d, 0.0
        g[k + 1], g[k] = -sn[k] * g[k], cs[k] * g[k]
        if abs(g[k + 1]) <= rtol * beta:
            break
    m = k + 1
    return np.linalg.solve(np.triu(H[:m, :m]), g[:m]) @ Z[:m], m


@runstore.hook("ehd_flow.solve_cell_flow_coupled")
def solve_cell_flow_coupled(es, U, body_force=None, turbulent=True, rho=RHO_AIR, mu=MU_AIR, u_star=None,
                            bulk="open_area", iters=None, tol=None, cfl0=1.0, cfl_max=1e12, ser=2.0,
                            gmres_tol=None, eps_p=1e-6, lag=None, x0=None, verbose=False,
                            turbulence="mixing_length", convection=None, gmres_maxiter=None, dlog_max=1.0,
                            cfl_grow=None, reuse_cfl=None, sst_coupling="lower", sst_pc=None, sst_pc_cfl=1e5, sst_pc_its=30) -> CellFlow:
    """solve_cell_flow's steady problem by Newton-Krylov with pseudo-transient continuation.

    bulk: what U fixes. "open_area" is solve_cell_flow's condition (the mean over cell rows of
    the flux divided by that row's open area), so the two solvers agree; it delivers a volume flow
    below U pi R^2 by the disc's blockage averaged over the period (6% on dense stacks). "volume"
    fixes the volume flow at U pi R^2.
    turbulence: "mixing_length" (the default) or "sst" (k-omega SST, see the module notes);
    turbulent=False is laminar whatever this says. SST starts from the converged mixing-length
    flow (or from x0) with k and omega from Bradshaw's relation, then continues in pseudo-time.
    convection: "upwind" (first order; the default with the mixing length, as solve_cell_flow) or
    "linear_upwind" (second order, van Albada-limited, on the flow and on k and omega: OpenFOAM's
    case uses linearUpwind / limitedLinear; the default with SST). The preconditioner stays upwind.
    Settings left None take the closure's defaults: mixing length iters 100, tol 1e-8, gmres_tol
    1e-4, gmres_maxiter 40, lag 8, cfl_grow 1.2 (the solver's original ones); SST iters 150, tol
    1e-6, gmres_tol 1e-5, gmres_maxiter 150, lag 20, cfl_grow 1.5, reuse_cfl 3.
    lag: keep the last preconditioner while GMRES needs at most this many iterations and CFL has
    passed 1e3 (0: refactor every step); reuse_cfl: also below CFL 1e3 while the CFL is within this
    factor of the one it was built with.
    cfl_grow: the least factor CFL grows by after a step that lowers the residual.
    tol: on max |momentum residual / a_P| / U, the velocity change one more Jacobi sweep would
    make (continuity and the flux hold to GMRES accuracy from the first step); with SST also on
    the change of ln k and ln omega a sweep would make.
    dlog_max: with SST, the largest change of ln k or ln omega one step may make (the step is
    scaled down to it).
    sst_coupling: the k-omega preconditioner's coupling to the flow block ("lower": block
    Gauss-Seidel, flow first; "upper"; "sym"; False: block Jacobi).
    sst_pc: the flow block of SST's preconditioner. "frozen": the Jacobian with nu_t held;
    "strain": with nu_t's dependence on the strain through the stress limiter (k, omega, F2
    held; two cells' reach, so a costlier LU); "auto" (the default): frozen until, past CFL
    sst_pc_cfl, GMRES needs more than sst_pc_its iterations with it, strain from then on (the
    a ring-plate cell: 80-90 iterations per Newton step near the root -> 15-30).
    x0: a starting state (u faces, v faces, p, G packed, and with SST ln k, ln omega), e.g.
    `CellFlow.history[-1]["x"]`; for SST a flow-only x0 gets k and omega from its nu_t.
    The result's residuals are that velocity residual per step; history has the details."""
    import time
    t0 = time.time()
    if not turbulent:
        turbulence = "none"
    if turbulence not in ("mixing_length", "sst", "none"):
        raise ValueError(f"cell flow: turbulence {turbulence!r} (mixing_length or sst)")
    sst = turbulence == "sst"
    # defaults: the mixing-length ones are the solver's original settings; SST's (see the module notes)
    # are the ones that converged the disc-emitter cells we tested fastest
    dflt = lambda val, ml, st: (st if sst else ml) if val is None else val
    iters, tol, gmres_tol, lag = dflt(iters, 100, 150), dflt(tol, 1e-8, 1e-6), dflt(gmres_tol, 1e-4, 1e-5), dflt(lag, 8, 20)
    convection, gmres_maxiter = dflt(convection, "upwind", "linear_upwind"), dflt(gmres_maxiter, 40, 150)
    cfl_grow, reuse_cfl = dflt(cfl_grow, 1.2, 1.5), dflt(reuse_cfl, None, 3.0)
    o = _cell_setup(es, U, body_force, rho, mu, u_star, bulk)
    S = _CoupledCell(o, turbulence, eps_p, coupling=sst_coupling, convection=convection, pc=sst_pc or "auto")
    nr, nz, nc, nm = o.nr, o.nz, S.nc, S.nm
    pre_hist = []
    if S.sst and (x0 is None or len(x0) == nm):
        if x0 is None:   # the mixing-length flow first
            ml = solve_cell_flow_coupled(es, U, body_force=body_force, rho=rho, mu=mu, u_star=u_star, bulk=bulk,
                                         tol=1e-5, cfl0=cfl0, cfl_max=cfl_max, ser=ser, eps_p=eps_p, verbose=verbose)
            xm, pre_hist = ml.history[-1]["x"], ml.history
            if verbose:
                print(f"  coupled cell flow: mixing-length start, G {ml.G:.6f} Pa/m ({time.time() - t0:.1f} s); now SST",
                      flush=True)
        else:
            xm = np.array(x0, float)
        u, v, _, _ = S.unpack(xm)
        xk, xw = _sst_initial(o, S.T, u, v, _cell_nut(o, u, v))
        x = np.concatenate([xm, xk.ravel(), xw.ravel()])
    elif x0 is None:   # solve_cell_flow's start: the 1/7-power profile and the pipe's wall-shear gradient
        u = np.where(o.u_solid, 0.0, (U * 60 / 49) * np.clip(1 - o.rc / o.R, 0, 1)[:, None] ** (1 / 7) * np.ones((1, nz)))
        x = S.pack(u, np.zeros((nr + 1, nz)), np.zeros((nr, nz)), 4 * rho * o.u_star ** 2 / (2 * o.R))
    else:
        x = np.array(x0, float)
    solver = gridsolve.grid_solver(nr, nz, per_cell=3, border=1, periodic=True)
    h = 1e-7

    def measure(x, ts=None):
        F, aP, aPv, aPt = S.residual(x, ts)
        parts = [F[:nc] / aP.ravel(), F[nc:2 * nc] / aPv.ravel()]
        if S.sst:
            parts += [F[nm:nm + nc] / aPt[0].ravel(), F[nm + nc:] / aPt[1].ravel()]
        sc = np.concatenate(parts) / U
        if verbose > 1:
            blk = ["u", "v", "k", "omega"][int(np.argmax(np.abs(sc))) // nc]
            q = int(np.argmax(np.abs(sc))) % nc
            print(f"    max residual in {blk} row at cell {divmod(q, nz)}", flush=True)
        mass = np.abs(F[2 * nc:3 * nc]).sum() / (rho * U * np.pi * o.R ** 2)
        # the merit for the step control: the velocity residual, with continuity and the flux in it
        return F, aP, aPv, aPt, float(np.abs(sc).max()), float(np.sqrt(np.mean(sc ** 2) + mass ** 2 + (F[nm - 1] / U) ** 2))

    F, aP, aPv, aPt, rmax, r2 = measure(x)
    hist = []
    cfl = cfl0
    best_r, best_it = np.inf, 0
    m, M, it_M, nf, cfl_M, mode_M = 0, None, 0, 0, cfl, None
    strain = S.pc == "strain"
    done = False
    for it in range(iters + 1):
        mass = float(np.abs(F[2 * nc:3 * nc]).sum() / (rho * U * np.pi * o.R ** 2))
        hist.append(dict(r=rmax, r_rms=r2, mass=mass, G=float(x[nm - 1]), cfl=cfl, gmres=m, factors=nf, t=time.time() - t0))
        if verbose:
            print(f"  coupled cell flow {it}: {'' if not S.sst else 'SST, '}velocity residual {rmax:.2e} (rms {r2:.1e}), "
                  f"mass {mass:.1e}, G {x[nm - 1]:.6f} Pa/m, CFL {cfl:.1e}, GMRES {m}, factorizations {nf} "
                  f"({time.time() - t0:.1f} s)", flush=True)
        done = rmax < tol and mass < 1e-8 and abs(F[nm - 1]) < 1e-9 * U
        if done or it == iters:
            break
        # the first step from a state that breaks continuity projects onto it with a short pseudo-time step
        project = it == 0 and mass > 1e-6
        c = 0.05 if project else cfl
        ts = S.tscale(x) if S.sst else None
        shift_t = (aPt[0] / c, aPt[1] / c) if S.sst else None
        low = cfl < 1e3 and not (reuse_cfl and cfl < reuse_cfl * cfl_M and cfl > cfl_M / reuse_cfl)
        # auto: the nu_t-frozen flow block until, past CFL sst_pc_cfl, GMRES needs more than
        # sst_pc_its iterations with it; nu_t's strain dependence from then on
        strain = strain or (S.pc == "auto" and c >= sst_pc_cfl and mode_M == "frozen" and m > sst_pc_its)
        mode = "strain" if strain else "frozen"
        if M is None or project or m > lag or low or it - it_M > 4 or mode != mode_M:
            M, it_M, nf, cfl_M = S.preconditioner(x, aP / c, aPv / c, solver, ts, shift_t, mode), it, nf + 1, c
            mode_M = mode
        parts = [np.where(S.fix_u, 0, aP / c).ravel(), np.where(S.fix_v, 0, aPv / c).ravel(), np.zeros(nc + 1)]
        if S.sst:
            parts += [np.where(S.T.fix, 0, shift_t[0]).ravel(), np.where(S.T.fix, 0, shift_t[1]).ravel()]
        shift = np.concatenate(parts)

        def Jv(w, x=x, F=F, shift=shift, ts=ts):
            sz = max(np.abs(w[:2 * nc]).max() / U, np.abs(w[nm:]).max() if S.sst else 0.0, 1e-30)
            s = h / sz
            return (S.residual(x + s * w, ts)[0] - F) / s + shift * w

        dx, m = _gmres(Jv, -F, M, gmres_tol, gmres_maxiter)
        lam = 1.0
        if S.sst:         # the whole step scaled so no ln k / ln omega moves by more than dlog_max
            dl = np.abs(dx[nm:]).max()
            if dl > dlog_max:
                lam = dlog_max / dl
            if verbose > 1:
                q = int(np.argmax(np.abs(dx[nm:])))
                print(f"    largest log change {dx[nm + q]:+.2f} in {'k' if q < nc else 'omega'} at cell {divmod(q % nc, nz)}"
                      f" (wall cell {bool(S.T.wcell.ravel()[q % nc])})", flush=True)
        xn = x + lam * dx
        Fn, aPn, aPvn, aPtn, rmaxn, r2n = measure(xn)
        lam0 = lam
        # in the Newton regime a step that raises the residual much (an upwind switch flipping) is cut back
        while not project and cfl >= 1e4 and not (r2n < 2 * r2) and lam > lam0 / 32:
            lam /= 2
            xn = x + lam * dx
            Fn, aPn, aPvn, aPtn, rmaxn, r2n = measure(xn)
        if not np.isfinite(r2n) or (not project and r2n > (2.0 if cfl >= 1e4 else 100.0) * r2):
            if verbose:
                print(f"    rejected step (lambda {lam:.3g}, rms {r2n:.2e}); CFL {cfl:.1e} -> {max(cfl / 10, 1.0):.1e}", flush=True)
            if cfl <= 1.0:
                break
            cfl, M = max(cfl / 10, 1.0), None                 # a bad step: a shorter pseudo-time step
            continue
        hist[-1]["lam"] = lam
        if verbose > 1:
            print(f"    step length {lam:.3g}", flush=True)
        if not project:   # switched evolution relaxation; back off when the switches chatter
            ratio = r2 / r2n
            if lam == lam0:
                cfl *= max(min(ratio, 10.0) ** ser, cfl_grow) if ratio >= 1 else max(ratio, 0.1) ** ser
            if r2n < best_r:
                best_r, best_it = r2n, it
            elif it - best_it >= 5:
                if verbose:
                    print(f"    no progress in 5 steps: CFL {cfl:.1e} -> {cfl / 100:.1e}", flush=True)
                cfl, best_it = cfl / 100, it
            cfl = min(max(cfl, 1.0), cfl_max)
        x, F, aP, aPv, aPt, rmax, r2 = xn, Fn, aPn, aPvn, aPtn, rmaxn, r2n
    u, v, p, G = S.unpack(x)
    hist[-1]["x"] = x
    ucell = np.where(o.solid, 0.0, 0.5 * (u + u[:, o.jp]))
    vcell = np.where(o.solid, 0.0, 0.5 * (v[1:] + v[:-1]))
    Ub = float((u[:, 0] * o.ring).sum() / (np.pi * o.R ** 2))       # the volume flow / tube area
    dG = abs(hist[-1]["G"] - hist[-2]["G"]) if len(hist) > 1 else 0.0
    k = om = None
    if S.sst:
        xk, xw = S.unpack_t(x)
        k = np.where(S.T.fix, 0.0, np.exp(xk))
        om = np.where(S.T.fix, 0.0, np.exp(xw))
        for e in pre_hist:
            e.pop("x", None)
        hist = [dict(e, stage="mixing_length") for e in pre_hist] + hist
    return CellFlow(ur=vcell, uz=ucell, u_face=u.copy(), v_face=v, p=p.copy(), nut=S.nut(u, v, x), G=float(G), U_bulk=Ub,
                    residuals=[e["r"] for e in hist], converged=bool(done and dG < 1e-3 * abs(G)),
                    history=hist, k=k, omega=om, turbulence=turbulence)


# ---------------------------------------------------------------------------
# Momentum balance of a converged cell
# ---------------------------------------------------------------------------

def cell_momentum_balance(es, flow, U=None, body_force=None, rho=RHO_AIR, mu=MU_AIR):
    """The axial momentum balance of one periodic cell, from the discrete operator itself:

        G V_u + F_body = D_p + D_visc + D_conv + T_wall

    G V_u: the driving gradient times the u control volumes' total (V_fluid less the half cells
    whose u face is in the solid). D_p: the disc's pressure drag, sum of (p below - p above) times
    the ring area over every cell column the disc crosses (the discrete pressure terms telescope
    to exactly this). D_visc: viscous forces on the disc from the links of free u faces to solid
    ones -- 'normal' (the disc's flat faces, a normal viscous stress) and 'rim' (the radial links:
    the shear on the rim and on the stair-case steps). D_conv: upwind momentum carried into solid
    control volumes. T_wall: the tube-wall shear. For a converged flow the closure (left minus
    right over G V) is zero to the solver's tolerance; a large value means p and u are not a
    solution of the discrete equations (e.g. SIMPLE stopped early). 'physical_closure' compares
    G V_fluid with D_p + D_visc + T_wall alone, the check a post-processor would make.
    Returns a dict of forces (N) and ratios."""
    U = flow.U_bulk if U is None else U
    o = _cell_setup(es, U, body_force, rho, mu, None, "volume")
    wall_fn = getattr(flow, "turbulence", "mixing_length") == "sst"
    u, v, p, G = flow.u_face, flow.v_face, flow.p, flow.G
    c = _momentum_coeffs(o, u, v, flow.nut, wall_fn)
    jm, jp, ring = o.jm, o.jp, o.ring
    free = ~o.u_solid
    fT, fB = o.u_solid[:, jp] & free, o.u_solid[:, jm] & free
    fN = np.zeros_like(free); fN[:-1] = o.u_solid[1:] & free[:-1]
    fS = np.zeros_like(free); fS[1:] = o.u_solid[:-1] & free[1:]
    conv = (np.where(fT, np.maximum(c.Fz_t, 0) * u, 0) + np.where(fB, np.maximum(-c.Fz_b, 0) * u, 0)
            + np.where(fN, np.maximum(c.Fr_o, 0) * u, 0) + np.where(fS, np.maximum(-c.Fr_i, 0) * u, 0)).sum()
    visc_n = (np.where(fT, c.Dz_t * u, 0) + np.where(fB, c.Dz_b * u, 0)).sum()
    visc_r = (np.where(fN, c.Dr_o * u, 0) + np.where(fS, c.Dr_i * u, 0)).sum()
    wall = float((c.Dwall * u[-1] * free[-1]).sum())
    Fp = float(np.where(free, (p[:, jm] - p) * ring[:, None], 0).sum())
    Vu = float(o.vol_u[free].sum())
    Vf = float((ring[:, None] * o.dz[None, :])[~o.solid].sum())
    body = float((o.fzu * o.vol_u)[free].sum())
    Dp_cells = 0.0                                   # the post-processor's version: cells next to the disc
    for i in np.flatnonzero(o.solid.any(1)):
        jj = np.flatnonzero(o.solid[i])
        Dp_cells += (p[i, (jj.min() - 1) % o.nz] - p[i, (jj.max() + 1) % o.nz]) * ring[i]
    Dp = -Fp
    lhs = G * Vu + body
    rhs = Dp + visc_n + visc_r + conv + wall
    GV = G * Vf
    return dict(G=float(G), V_fluid=Vf, V_u=Vu, GV_fluid=GV, GV_u=G * Vu, body=body,
                disc_pressure_drag=Dp, disc_pressure_drag_cells=float(Dp_cells),
                disc_viscous_normal=float(visc_n), disc_viscous_rim=float(visc_r), disc_convective=float(conv),
                tube_wall_shear=wall, tube_wall_tau=wall / (2 * np.pi * o.R * (o.zf[-1] - o.zf[0])),
                closure=float((lhs - rhs) / GV),
                physical_closure=float((GV + body - (Dp_cells + visc_n + visc_r + wall)) / GV),
                pressure_fraction=float(Dp / GV))
