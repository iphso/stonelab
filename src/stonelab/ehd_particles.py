"""Charged droplets in an axisymmetric corona field: charging, drift,
turbulent dispersion, deposition -- and their feedback on the corona.

Builds on stonelab.ehd. The setting is a tube carrying a turbulent gas flow
upward through a repeating stack of corona emitters (one `ehd` periodic unit
cell per emitter period). Droplets are Lagrangian parcels; each carries a
number flow (drops/s) so steady-state fields follow from residence time.

Physics per parcel (inertia-free: tau_p ~ 1e-4..5e-3 s for 1-40 um drops,
far below the transit time):

  velocity   u_gas(r) z_hat + Z q E - v_settle z_hat,   Z = C_c / (6 pi mu a)
  charging   Pauthenier field charging (bounded attractive form for a drop
             carrying charge opposite to the ions) + White diffusion charging
             (Coulomb-attraction factor y/(1 - e^-y) for opposite charge),
             integrated EXACTLY over each step for the field-charging part
  dispersion radial random walk with the pipe-flow eddy diffusivity
             D_t(y) = kappa u* y (1 - y/R) (1 - exp(-y+/26))^2 (van Driest),
             with the Ito drift dD/dr + D/r so a uniform distribution stays
             uniform (the well-mixed condition). The near-wall damping is not
             optional: a uniform D_t over-predicts turbulent deposition of
             micron drops by orders of magnitude.
  deposition r >= R (wall) or inside a conductor's signed distance (emitter
             fouling, tracked separately)

Feedback on the corona, accumulated over residence time in each cell:
  rho_particles = sum(w q dt) / V           -> Poisson source
  k_loss        = (ion capture current) / (V |rho_ion|)  -> ion sink rate
Both are what `ehd.solve_corona` takes. Their effect is corona quenching by
dense mist -- the reason this module exists: a mist of 1e9 drops/m^3 near
saturation charge carries a space charge comparable to the ions' own.

Validated in tests/test_ehd_particles.py: the well-mixed condition, the
Deutsch-Anderson limit for uniform drift with strong mixing, and the
Pauthenier saturation charge and time constant.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import gridsolve, runstore
from .ehd import E_CHARGE, EPS0, K_BOLTZMANN

MU_AIR = 1.81e-5
RHO_AIR = 1.15
NU_AIR = MU_AIR / RHO_AIR
RHO_WATER = 998.0
G = 9.81
KAPPA = 0.41
ION_MASS = 4.8e-26  # kg, ~29 amu cluster


def cunningham(a):
    lam = 0.066e-6
    kn = lam / a
    return 1 + kn * (1.257 + 0.4 * np.exp(-1.1 / kn))


def pauthenier_saturation(a, E, eps_r=80.0):
    """Field-charging saturation charge, C (sign-free)."""
    return 4 * np.pi * EPS0 * (3 * eps_r / (eps_r + 2)) * E * a ** 2


def charging_rate(a, q, E, n_ion, mobility, s, T=293.15, eps_r=80.0):
    """dq/dt for drops of radius a carrying charge q in a field of magnitude
    E with ion number density n_ion of sign s. Pauthenier for 0 <= s q < q_s;
    for s q < 0 the drop's own field also collects ions (rate q_s/tau +
    4|q|/tau, Gauss's law ion flux), continuous at q = 0. Plus White
    diffusion charging with the Coulomb-attraction factor for s q < 0."""
    q_s = pauthenier_saturation(a, E, eps_r)
    tau = 4 * EPS0 / np.maximum(n_ion * E_CHARGE * mobility, 1e-300)
    qr = s * q
    with np.errstate(divide="ignore", invalid="ignore"):
        field = np.where(qr >= q_s, 0.0,
                         np.where(qr >= 0, (q_s / tau) * (1 - qr / np.maximum(q_s, 1e-300)) ** 2,
                                  (q_s / tau) + 4 * np.abs(qr) / tau))
    c_bar = np.sqrt(8 * K_BOLTZMANN * T / (np.pi * ION_MASS))
    x = qr * E_CHARGE / (4 * np.pi * EPS0 * a * K_BOLTZMANN * T)
    y = np.clip(-x, 1e-9, 1e6)
    factor = np.where(x >= 0, np.exp(-np.clip(x, 0, 700)), y / -np.expm1(-y))
    diff = np.pi * a ** 2 * n_ion * E_CHARGE * c_bar * factor
    return s * (field + diff)


def field_charge_step(a, q, E, n_ion, mobility, s, dt, eps_r=80.0):
    """Exact Pauthenier update over dt for 0 <= s q < q_s (constant E, n):
    q(t) = q_s t'/(t' + tau), advanced from the t' that reproduces q.
    Other branches (s q < 0, diffusion) fall back to explicit rates."""
    q_s = pauthenier_saturation(a, E, eps_r)
    tau = 4 * EPS0 / np.maximum(n_ion * E_CHARGE * mobility, 1e-300)
    qr = s * q
    rate_rest = charging_rate(a, q, E, n_ion, mobility, s, eps_r=eps_r)
    in_pauth = (qr >= 0) & (qr < q_s) & (n_ion > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t0 = np.where(in_pauth, tau * qr / np.maximum(q_s - qr, 1e-300), 0.0)
        q_pauth = s * q_s * (t0 + dt) / (t0 + dt + tau)
        # add the diffusion part explicitly on top of the exact field part
        field_only = np.where(qr < q_s, (q_s / tau) * (1 - qr / np.maximum(q_s, 1e-300)) ** 2, 0.0)
        diff_rate = rate_rest - s * field_only
    q_new = np.where(in_pauth, q_pauth + diff_rate * dt, q + rate_rest * dt)
    return q_new, (q_new - q) / dt


# ---------------------------------------------------------------------------
# Turbulent pipe flow
# ---------------------------------------------------------------------------

@dataclass
class PipeFlow:
    """Fully developed turbulent pipe flow, bulk velocity U, radius R. Mean
    profile: 1/7 power law. Eddy diffusivity for (small, tracer-like) drops:
    kappa u* y (1 - y/R) with van Driest damping (Schmidt number 1)."""

    U: float
    R: float

    def __post_init__(self):
        re = self.U * 2 * self.R / NU_AIR
        f = 0.316 * re ** -0.25 if re > 4000 else 64 / max(re, 1.0)
        self.u_star = self.U * np.sqrt(f / 8)
        self.U_max = self.U * 60 / 49

    def u(self, r):
        return self.U_max * np.clip(1 - r / self.R, 0, 1) ** (1 / 7)

    def D_t(self, r):
        y = np.clip(self.R - r, 0, self.R)
        yplus = y * self.u_star / NU_AIR
        return KAPPA * self.u_star * y * (1 - y / self.R) * (1 - np.exp(-yplus / 26)) ** 2 + 1e-12

    def dD_dr(self, r, h=1e-6):
        return (self.D_t(np.minimum(r + h, self.R)) - self.D_t(np.maximum(r - h, 0))) / (2 * h)


def flow_around_emitters(es, flow: "PipeFlow"):
    """Gas velocity (u_r, u_z) on the ehd grid: the turbulent pipe profile
    plus a potential correction grad(chi) that removes its normal component
    on every conductor surface (div u = 0 is kept: both parts are
    divergence-free). Without it the flow passes straight through a bluff
    emitter (a disc, say) and ~(r_emitter/R)^2 of the mist "deposits" on it;
    real 1-40 um drops have impaction Stokes numbers ~1e-3 on a centimetre-scale
    emitter and follow the streamlines.

    chi solves Laplace with Neumann data on the conductors (d chi/dn =
    -u_pipe . n), zero flux at the wall, periodic in z. Same links as the
    Poisson operator, so the same Shortley-Weller geometry is reused."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    g, L = es.g, es.links
    n = g.n
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(L.axis == 0, 2 * np.pi * es._dz_int / np.log(es._rq / np.maximum(es._rp, 1e-300)), L.area / L.dist)
    uz_cell = flow.u(g.rc)[:, None] * np.ones((1, g.nz))
    uzf = uz_cell.ravel()
    # outward (cell -> conductor) normal derivative of chi on cut links
    dchi_dn = np.where(L.caxis == 1, -L.cdir * uzf[L.cp], 0.0)
    b = np.zeros(n)
    np.add.at(b, L.cp, -dchi_dn * L.carea)  # sum_int a (chi_n - chi_p) + sum_cut A dchi/dn = 0
    diag = np.zeros(n)
    np.add.at(diag, L.p, a)
    np.add.at(diag, L.q, a)
    solid = es.solid.ravel()
    gas_idx = np.flatnonzero(~solid)
    pin = gas_idx[0]
    diag[solid] = 1.0
    rows = np.concatenate([np.arange(n), L.p, L.q])
    cols = np.concatenate([np.arange(n), L.q, L.p])
    vals = np.concatenate([-diag, a, a])
    vals[:n][solid] = 1.0
    A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n)).tolil()
    A[pin, :] = 0
    A[pin, pin] = 1.0
    b[pin] = 0.0
    b[solid] = 0.0
    chi = gridsolve.solve(A.tocsc(), b, es.g.nr, es.g.nz, periodic=es.g.periodic_z)
    # gradient: face derivatives, averaged onto cells per axis; cut faces carry the prescribed value
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(L.axis == 0, 1.0 / (np.maximum(es._rf, 1e-300) * np.log(es._rq / np.maximum(es._rp, 1e-300))),
                     1.0 / L.dist)
    dface = c * (chi[L.q] - chi[L.p])
    out = []
    for ax in (0, 1):
        sacc, cnt = np.zeros(n), np.zeros(n)
        m = L.axis == ax
        for cells in (L.p[m], L.q[m]):
            np.add.at(sacc, cells, dface[m])
            np.add.at(cnt, cells, 1.0)
        mc = L.caxis == ax
        np.add.at(sacc, L.cp[mc], (dchi_dn * L.cdir)[mc])
        np.add.at(cnt, L.cp[mc], 1.0)
        out.append((sacc / np.maximum(cnt, 1)).reshape(g.nr, g.nz))
    ur, uz = out[0], uz_cell + out[1]
    # Potential flow is singular at a sharp edge (~U sqrt(D / r_edge): 10-20x
    # the bulk speed at a sub-millimetre edge on a centimetre-scale emitter).
    # Real flow separates there instead. Cap the speed at 2x the pipe centreline: it only touches a
    # sub-millimetre region, but stops it flinging passing parcels.
    sp_ = np.hypot(ur, uz)
    cap = 2.0 * flow.U_max
    f = np.where(sp_ > cap, cap / np.maximum(sp_, 1e-300), 1.0)
    ur, uz = ur * f, uz * f
    ur[es.solid] = 0.0
    uz[es.solid] = 0.0
    return ur, uz


def mac_potential_flow(es, flow: "PipeFlow"):
    """The potential-flow correction of flow_around_emitters on the MAC grid, so it
    is exactly conservative: the pipe profile on the z faces of open cells, every
    face touching a solid cell (or the axis, or the wall) closed, then one
    projection (div(u - grad phi) = 0). Returns (v_face (nr + 1, nz) on r faces,
    u_face (nr, nz) on z faces, face j below cell j, periodic; ur, uz cell
    averages), carrying the bulk flow U pi R^2. Blocked-cell geometry: the
    conductors are their solid cells."""
    import scipy.sparse as sp
    g = es.g
    nr, nz = g.nr, g.nz
    rf, zf, rc, zc = g.r_faces, g.z_faces, g.rc, g.zc
    solid = es.solid
    jm = (np.arange(nz) - 1) % nz
    dz = np.diff(zf)
    period = zf[-1] - zf[0]
    dzc = zc - np.roll(zc, 1)
    dzc[0] += period                                  # z-face j: zc[j-1] .. zc[j], periodic
    Az = np.pi * (rf[1:] ** 2 - rf[:-1] ** 2)         # z-face areas (nr,)
    Ar = 2 * np.pi * rf[:, None] * dz[None, :]        # r-face areas (nr + 1, nz)
    open_z = ~solid & ~solid[:, jm]
    u0 = np.where(open_z, flow.u(rc)[:, None], 0.0)
    open_r = np.zeros((nr + 1, nz), bool)
    open_r[1:nr] = ~solid[1:] & ~solid[:-1]
    drc = np.zeros(nr + 1)
    drc[1:nr] = np.diff(rc)
    idx = np.arange(nr * nz).reshape(nr, nz)
    # links: z-face j joins cells (i, j-1) and (i, j); r-face i joins (i-1, j) and (i, j)
    iz, jz = np.nonzero(open_z)
    cz = Az[iz] / dzc[jz]
    ir, jr = np.nonzero(open_r)
    cr = Ar[ir, jr] / drc[ir]
    rows = np.concatenate([idx[iz, jm[jz]], idx[iz, jm[jz]], idx[iz, jz], idx[iz, jz],
                           idx[ir - 1, jr], idx[ir - 1, jr], idx[ir, jr], idx[ir, jr]])
    cols = np.concatenate([idx[iz, jm[jz]], idx[iz, jz], idx[iz, jz], idx[iz, jm[jz]],
                           idx[ir - 1, jr], idx[ir, jr], idx[ir, jr], idx[ir - 1, jr]])
    vals = np.concatenate([-cz, cz, -cz, cz, -cr, cr, -cr, cr])
    n = nr * nz
    A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n)).tolil()
    # div u0 per cell (outflow positive): u through the top face minus the bottom
    jp = (np.arange(nz) + 1) % nz
    div = (u0[:, jp] - u0) * Az[:, None]
    b = div.ravel().copy()                            # outflow: div u0 - sum_links c (phi_q - phi_p) = 0, i.e. A phi = div u0
    gas = np.flatnonzero(~solid.ravel())
    for k in np.flatnonzero(solid.ravel()):
        A.rows[k], A.data[k] = [k], [1.0]
    b[solid.ravel()] = 0.0
    pin = gas[0]
    A.rows[pin], A.data[pin] = [pin], [1.0]
    b[pin] = 0.0
    phi = gridsolve.solve(A.tocsc(), b, nr, nz, periodic=g.periodic_z).reshape(nr, nz)
    u = np.where(open_z, u0 - (phi - phi[:, jm]) / dzc[None, :], 0.0)
    v = np.zeros((nr + 1, nz))
    v[1:nr] = np.where(open_r[1:nr], -(phi[1:] - phi[:-1]) / drc[1:nr, None], 0.0)
    # closing the faces at the conductors removes their share of the pipe profile's
    # flow: scale back to the bulk flow (the field is linear in u0)
    q = float((u[:, 0] * Az).sum())
    if q > 0:
        k = flow.U * np.pi * flow.R ** 2 / q
        u, v = u * k, v * k
    uz = np.where(solid, 0.0, 0.5 * (u + u[:, jp]))
    ur = np.where(solid, 0.0, 0.5 * (v[1:] + v[:-1]))
    return v, u, ur, uz


def mac_divergence(g, v, u):
    """Net outflow per cell of a MAC field (m^3/s), for checks."""
    rf, zf = g.r_faces, g.z_faces
    jp = (np.arange(g.nz) + 1) % g.nz
    Az = np.pi * (rf[1:] ** 2 - rf[:-1] ** 2)
    Ar = 2 * np.pi * rf[:, None] * np.diff(zf)[None, :]
    return (u[:, jp] - u) * Az[:, None] + (v[1:] * Ar[1:] - v[:-1] * Ar[:-1])


def pollock_sample(g, v, u, r, z):
    """Gas velocity at points from MAC face values: r u_r linear in r^2/2, u_z linear
    in z within each cell (exactly divergence-free per cell). As the kernel does."""
    rf, zf = g.r_faces, g.z_faces
    nr, nz = g.nr, g.nz
    z = zf[0] + np.mod(z - zf[0], zf[-1] - zf[0])
    r = np.clip(r, 0.0, rf[-1])
    i = np.clip(np.searchsorted(rf, r) - 1, 0, nr - 1)
    j = np.clip(np.searchsorted(zf, z) - 1, 0, nz - 1)
    ra, rb = rf[i], rf[i + 1]
    fa, fb = ra * v[i, j], rb * v[i + 1, j]
    fr = fa + (fb - fa) * (0.5 * r * r - 0.5 * ra * ra) / (0.5 * rb * rb - 0.5 * ra * ra)
    ur = np.where(r > 1e-12, fr / np.maximum(r, 1e-12), 0.0)
    jn = (j + 1) % nz
    tz = (z - zf[j]) / (zf[j + 1] - zf[j])
    return ur, u[i, j] + (u[i, jn] - u[i, j]) * tz


# ---------------------------------------------------------------------------
# Field sampling on the ehd grid
# ---------------------------------------------------------------------------

class FieldSampler:
    """Bilinear interpolation of cell-centered fields at arbitrary (r, z),
    z periodic over the unit cell when the grid is periodic."""

    def __init__(self, grid, fields: dict):
        self.g, self.fields = grid, fields
        self.period = grid.z_faces[-1] - grid.z_faces[0]

    def __call__(self, r, z):
        g = self.g
        if g.periodic_z:
            z = g.z_faces[0] + np.mod(z - g.z_faces[0], self.period)
            zc = np.concatenate([[g.zc[-1] - self.period], g.zc, [g.zc[0] + self.period]])
            wrap = lambda F: np.concatenate([F[:, -1:], F, F[:, :1]], axis=1)
        else:
            zc, wrap = g.zc, (lambda F: F)
        rc = g.rc
        i = np.clip(np.searchsorted(rc, r) - 1, 0, len(rc) - 2)
        j = np.clip(np.searchsorted(zc, z) - 1, 0, len(zc) - 2)
        tr = np.clip((r - rc[i]) / (rc[i + 1] - rc[i]), 0, 1)
        tz = np.clip((z - zc[j]) / (zc[j + 1] - zc[j]), 0, 1)
        out = {}
        for k, F in self.fields.items():
            W = wrap(F)
            out[k] = ((1 - tr) * (1 - tz) * W[i, j] + tr * (1 - tz) * W[i + 1, j]
                      + (1 - tr) * tz * W[i, j + 1] + tr * tz * W[i + 1, j + 1])
        return out


# ---------------------------------------------------------------------------
# Parcels
# ---------------------------------------------------------------------------

@dataclass
class Parcels:
    """A population of droplet parcels at the entrance of a period."""

    r: np.ndarray
    q: np.ndarray
    a: np.ndarray          # radius, m
    w: np.ndarray          # drops/s represented by each parcel
    cls: np.ndarray        # size-class index, for per-class statistics
    v: np.ndarray = None   # (n, 3) drop velocity in (r, theta, z), for inertial tracking (NaN row: not yet set)
    wf: np.ndarray = None  # (n, 3) normalized fluid fluctuation the drop sees (inertial tracking)

    @classmethod
    def uniform_inlet(cls, radii, number_flows, n_per_class, flow: "PipeFlow", rng, q0=None):
        """Well-mixed inlet: uniform CONCENTRATION, so the number flow each
        parcel carries crosses the inlet plane with density ~ u(r) r dr (a
        uniform-in-area sample would be a centre-starved stream)."""
        R = flow.R
        rgrid = np.linspace(0, R, 2001)
        cdf = np.concatenate([[0], np.cumsum(flow.u(rgrid[1:]) * rgrid[1:] + flow.u(rgrid[:-1]) * rgrid[:-1])])
        cdf /= cdf[-1]
        rs, qs, as_, ws, cs = [], [], [], [], []
        for k, (a, nf) in enumerate(zip(radii, number_flows)):
            rs.append(np.interp(rng.random(n_per_class), cdf, rgrid) * 0.999)
            qs.append(np.full(n_per_class, 0.0 if q0 is None else q0[k]))
            as_.append(np.full(n_per_class, a))
            ws.append(np.full(n_per_class, nf / n_per_class))
            cs.append(np.full(n_per_class, k))
        return cls(*(np.concatenate(v) for v in (rs, qs, as_, ws, cs)))

    def take(self, m):
        return Parcels(self.r[m], self.q[m], self.a[m], self.w[m], self.cls[m],
                       None if self.v is None else self.v[m], None if self.wf is None else self.wf[m])


@dataclass
class PeriodResult:
    exiting: Parcels
    wall_number: np.ndarray        # per class, drops/s deposited on the wall
    emitter_number: np.ndarray     # per class, drops/s deposited on emitters
    rho_particles: np.ndarray      # (nr, nz) C/m^3
    ion_capture: np.ndarray        # (nr, nz) A/m^3 of ion current absorbed by drops (signed like the ions)
    n_steps: int
    stalled: int = 0
    fell_back_number: np.ndarray = None   # per class, drops/s leaving back through the entrance (inertial only)


def track_period(es, sol, parcels: Parcels, flow: PipeFlow, mobility: float, polarity: int,
                 rng, n_classes: int, dt_max: float = None, max_steps: int = 20000,
                 cfl: float = 0.4, settle: bool = True, gas_velocity=None, inertia=None,
                 eddy_diffusivity=None, periodic_wrap: bool = False, gas_faces=None) -> PeriodResult:
    """Advance parcels from the entrance of a periodic unit cell to its exit
    (see track_period_reference, which states the physics).
    `inertia` (True, or a dict of track_inertial options: rho_p, lift, rho_uv,
    brownian, dt_tl, g_z, wall_pdf) tracks inertial drops instead, with a Langevin model
    of the turbulent fluid velocity they see (wck.particles.ehd_track_inertial).
    wall_pdf=True: the wall-normal fluid velocity within y+ < 60 of the tube wall
    follows the DNS PDF (skewness and flatness of Moser, Kim & Mansour 1999,
    flatness ~28 at y+ = 1) in a Thomson well-mixed model, instead of a Gaussian;
    it brings the diffusion-impaction regime (tau+ ~ 0.3-8) to within 2x of
    Liu & Agarwal / Wood. Off by default (results unchanged, bit for bit):
    turbulent deposition and impaction on the emitters, which inertia-free
    tracers cannot do. Compiled kernel only.
    `eddy_diffusivity` ((nr, nz) cell array, m^2/s; with gas_velocity): a
    resolved flow's turbulent diffusivity (e.g. ehd_flow's nu_t, Sc_t = 1) in
    place of the pipe model's. Compiled kernel only.
    `periodic_wrap`: a tracer back through the entrance moves into the previous
    (identical) period, tracked by an offset, instead of being folded onto the
    entrance plane (the default, as before). Right for recirculating gas flows;
    inertial tracking always wraps. `gas_faces` (v_face (nr + 1, nz), u_face
    (nr, nz)): a conservative MAC field the gas velocity is sampled from
    (Pollock: exactly divergence-free per cell, so tracers stay well mixed)
    instead of bilinear interpolation of gas_velocity's cell values. Runs the compiled
    kernel (wasm-compute-kit's ehd_particles.rs, natively or as wasm) when it is
    available and every conductor says how to evaluate its distance
    (`sdf.kernel`); the Python reference otherwise, or with STONELAB_PARTICLES=python.
    The two agree statistically: the kernel draws its own random numbers (one
    stream per parcel, seeded from `rng`), so individual paths differ."""
    k = _particle_kernel(es)
    if inertia:
        if k is None:
            raise RuntimeError("track_period(inertia=...) needs the compiled kernel (wasm-compute-kit)")
        opts = {} if inertia is True else dict(inertia)
        if eddy_diffusivity is not None:
            opts["D"] = eddy_diffusivity
        if gas_faces is not None:
            opts["faces"] = gas_faces
        return _track_inertial(k, es, sol, parcels, flow, mobility, polarity, rng, n_classes, dt_max, max_steps, cfl,
                               settle, gas_velocity, opts)
    if eddy_diffusivity is not None and k is None:
        raise RuntimeError("track_period(eddy_diffusivity=...) needs the compiled kernel (wasm-compute-kit)")
    if k is None:
        return track_period_reference(es, sol, parcels, flow, mobility, polarity, rng, n_classes, dt_max, max_steps,
                                      cfl, settle, gas_velocity, periodic_wrap, gas_faces)
    g = es.g
    if dt_max is None:
        dt_max = 0.25 * (g.z_faces[-1] - g.z_faces[0]) / flow.U_max
    out = k.ehd_track(g.r_faces, g.z_faces, g.rc, g.zc, g.periodic_z, sol.E_r, sol.E_z, np.hypot(sol.E_r, sol.E_z),
                      np.abs(sol.rho_ion) / E_CHARGE, gas_velocity, [c.sdf.kernel for c in es.conductors],
                      parcels.r, parcels.q, parcels.a, parcels.w, parcels.cls, mobility=mobility,
                      s=1.0 if polarity >= 0 else -1.0, dt_max=dt_max, cfl=cfl, settle=settle, U_max=flow.U_max,
                      R=flow.R, u_star=flow.u_star, max_steps=max_steps, n_classes=n_classes,
                      seed=int(rng.integers(0, 2 ** 63)), D=eddy_diffusivity, wrap=periodic_wrap, faces=gas_faces)
    vol = g.volume.ravel()
    ex = out["state"] == k.EXITED
    exiting = Parcels(out["r"][ex], out["q"][ex], parcels.a[ex], parcels.w[ex], parcels.cls[ex])
    return PeriodResult(exiting=exiting, wall_number=out["wall"], emitter_number=out["emit"],
                        rho_particles=(out["rho_acc"] / vol).reshape(g.nr, g.nz),
                        ion_capture=(out["ion_acc"] / vol).reshape(g.nr, g.nz),
                        n_steps=out["steps"], stalled=int(np.sum(out["state"] == 0)))


def _track_inertial(k, es, sol, parcels, flow, mobility, polarity, rng, n_classes, dt_max, max_steps, cfl, settle,
                    gas_velocity, opts):
    g = es.g
    if dt_max is None:
        dt_max = 0.25 * (g.z_faces[-1] - g.z_faces[0]) / flow.U_max
    n = len(parcels.r)
    v = parcels.v if parcels.v is not None else np.full((n, 3), np.nan)
    wf = parcels.wf if parcels.wf is not None else np.zeros((n, 3))
    opts.setdefault("rho_p", RHO_WATER)
    out = k.ehd_track_inertial(g.r_faces, g.z_faces, g.rc, g.zc, g.periodic_z, sol.E_r, sol.E_z,
                               np.hypot(sol.E_r, sol.E_z), np.abs(sol.rho_ion) / E_CHARGE, gas_velocity,
                               [c.sdf.kernel for c in es.conductors], parcels.r, parcels.q, v, wf, parcels.a,
                               parcels.w, parcels.cls, mobility=mobility, s=1.0 if polarity >= 0 else -1.0,
                               dt_max=dt_max, cfl=cfl, settle=settle, U_max=flow.U_max, R=flow.R, u_star=flow.u_star,
                               max_steps=max_steps, n_classes=n_classes, seed=int(rng.integers(0, 2 ** 63)), **opts)
    vol = g.volume.ravel()
    ex = out["state"] == k.EXITED
    exiting = Parcels(out["r"][ex], out["q"][ex], parcels.a[ex], parcels.w[ex], parcels.cls[ex], out["v"][ex],
                      out["wf"][ex])
    back = out["state"] == k.FELL_BACK
    fell = np.zeros(n_classes)
    np.add.at(fell, parcels.cls[back], parcels.w[back])
    return PeriodResult(exiting=exiting, wall_number=out["wall"], emitter_number=out["emit"],
                        rho_particles=(out["rho_acc"] / vol).reshape(g.nr, g.nz),
                        ion_capture=(out["ion_acc"] / vol).reshape(g.nr, g.nz),
                        n_steps=out["steps"], stalled=int(np.sum(out["state"] == 0)), fell_back_number=fell)


def _particle_kernel(es):
    """wck.particles, if it can evaluate every conductor of es."""
    import os
    if os.environ.get("STONELAB_PARTICLES") == "python":
        return None
    if not all(hasattr(c.sdf, "kernel") for c in es.conductors):
        return None
    gridsolve.wck()
    from wck import particles
    return particles


def track_period_reference(es, sol, parcels: Parcels, flow: PipeFlow, mobility: float, polarity: int,
                           rng, n_classes: int, dt_max: float = None, max_steps: int = 20000,
                           cfl: float = 0.4, settle: bool = True, gas_velocity=None,
                           periodic_wrap: bool = False, gas_faces=None) -> PeriodResult:
    """Advance parcels from the entrance (z = z_faces[0]) of a periodic unit
    cell to its exit (z = z_faces[-1]), against a converged corona solution
    `sol` (fields frozen). Each parcel uses its own time step, limited to a
    fraction `cfl` of the local cell size per step, so the 1e7 V/m region at
    an emitter edge does not need the step the bulk can afford."""
    g = es.g
    s = 1 if polarity >= 0 else -1
    z0, z1 = g.z_faces[0], g.z_faces[-1]
    Emag = np.hypot(sol.E_r, sol.E_z)
    fields = {"Er": sol.E_r, "Ez": sol.E_z, "E": Emag, "n": np.abs(sol.rho_ion) / E_CHARGE}
    if gas_velocity is not None:
        fields["ur"], fields["uz"] = gas_velocity
    sampler = FieldSampler(g, fields)
    h_r = np.diff(g.r_faces)
    h_z = np.diff(g.z_faces)
    sdfs = [c.sdf for c in es.conductors]
    if dt_max is None:
        dt_max = 0.25 * (z1 - z0) / flow.U_max

    n = len(parcels.r)
    # Cartesian cross-section for the dispersion step is not needed: the
    # radial Ito form below is exact for an axisymmetric eddy diffusivity.
    r = parcels.r.copy()
    z = np.full(n, z0)
    q = parcels.q.copy()
    a, w, cls = parcels.a, parcels.w, parcels.cls
    alive = np.ones(n, bool)
    exited = np.zeros(n, bool)
    below = np.zeros(n, int)     # periodic_wrap: periods below the one being tracked
    wall = np.zeros(n_classes)
    emit = np.zeros(n_classes)
    rho_acc = np.zeros(g.n)
    ion_acc = np.zeros(g.n)
    Zm = cunningham(a) / (6 * np.pi * MU_AIR * a)
    v_settle = (2 * RHO_WATER * G * a ** 2 / (9 * MU_AIR)) * cunningham(a) if settle else np.zeros(n)
    steps = 0
    while alive.any() and steps < max_steps:
        idx = np.flatnonzero(alive)
        ri, zi, qi = r[idx], z[idx], q[idx]
        f = sampler(ri, zi)
        u_r = f["ur"] if gas_velocity is not None else 0.0
        u_z = f["uz"] if gas_velocity is not None else flow.u(ri)
        if gas_faces is not None:
            u_r, u_z = pollock_sample(g, gas_faces[0], gas_faces[1], ri, zi)
        vr = u_r + Zm[idx] * qi * f["Er"]
        vz = u_z + Zm[idx] * qi * f["Ez"] - v_settle[idx]
        # Eddy diffusivity, van Driest-damped near the tube wall AND near the
        # emitters. The random walk needs the full Ito drift grad(D) (+ D/r):
        # without the z-part near the emitters, parcels drift spuriously into the
        # low-D layer, i.e. onto the emitters (measured on a disc emitter: ~0.5% of
        # neutral mist per emitter, ~500x a turbulent deposition-velocity estimate).
        zz_ = z0 + np.mod(zi - z0, z1 - z0)

        def D_eff(rr, zq):
            d = flow.D_t(rr)
            if sdfs:
                y_e = np.min([np.maximum(sdf(rr, zq), 0.0) for sdf in sdfs], axis=0)
                d = d * (1 - np.exp(-y_e * flow.u_star / NU_AIR / 26)) ** 2
            return d + 1e-12

        hd = 1e-5
        D = D_eff(ri, zz_)
        dD_dr = (D_eff(ri + hd, zz_) - D_eff(np.maximum(ri - hd, 0.0), zz_)) / (ri + hd - np.maximum(ri - hd, 0.0))
        dD_dz = (D_eff(ri, zz_ + hd) - D_eff(ri, zz_ - hd)) / (2 * hd) if sdfs else 0.0
        # local cell size for the step limit
        ci = np.clip(np.searchsorted(g.r_faces, ri) - 1, 0, g.nr - 1)
        zz = z0 + np.mod(zi - z0, z1 - z0)
        cj = np.clip(np.searchsorted(g.z_faces, zz) - 1, 0, g.nz - 1)
        h = np.minimum(h_r[ci], h_z[cj])
        speed = np.hypot(vr, vz) + np.sqrt(2 * D / dt_max)
        dt = np.minimum(dt_max, cfl * h / np.maximum(speed, 1e-12))
        # charging (exact Pauthenier part)
        q_new, dq_dt = field_charge_step(a[idx], qi, f["E"], f["n"], mobility, s, dt)
        # accumulate residence-weighted fields in the containing cell
        cell = ci * g.nz + cj
        np.add.at(rho_acc, cell, w[idx] * 0.5 * (qi + q_new) * dt)
        np.add.at(ion_acc, cell, w[idx] * dq_dt * dt)
        # move: drift + Ito-corrected radial random walk + axial diffusion
        drift_r = dD_dr + D / np.maximum(ri, 1e-9)
        r_new = ri + (vr + drift_r) * dt + np.sqrt(2 * D * dt) * rng.standard_normal(len(idx))
        z_new = zi + (vz + dD_dz) * dt + np.sqrt(2 * D * dt) * rng.standard_normal(len(idx))
        r_new = np.abs(r_new)  # reflect through the axis
        q[idx], r[idx], z[idx] = q_new, r_new, z_new
        # fates
        hit_wall = r_new >= g.r_faces[-1]
        zw = z0 + np.mod(z_new - z0, z1 - z0)
        hit_emit = np.zeros(len(idx), bool)
        for sdf in sdfs:
            hit_emit |= sdf(r_new, zw) < 0
        hit_emit &= ~hit_wall
        out = (z_new >= z1) & ~hit_wall & ~hit_emit
        if periodic_wrap:
            # up out of a previous period it had wrapped into: back in this one
            up = out & (below[idx] > 0)
            below[idx[up]] -= 1
            z[idx[up]] -= z1 - z0
            out &= ~up
            back = (z[idx] < z0) & ~hit_wall & ~hit_emit
            below[idx[back]] += 1
            z[idx[back]] += z1 - z0
        else:
            back = (z_new < z0) & ~hit_wall & ~hit_emit
            z[idx[back]] = z0  # re-entering upstream is folded back to the entrance plane
        np.add.at(wall, cls[idx[hit_wall]], w[idx[hit_wall]])
        np.add.at(emit, cls[idx[hit_emit]], w[idx[hit_emit]])
        alive[idx[hit_wall | hit_emit | out]] = False
        exited[idx[out]] = True
        steps += 1
    vol = g.volume.ravel()
    ex = Parcels(r[exited], q[exited], a[exited], w[exited], cls[exited])
    return PeriodResult(exiting=ex, wall_number=wall, emitter_number=emit,
                        rho_particles=(rho_acc / vol).reshape(g.nr, g.nz),
                        ion_capture=(ion_acc / vol).reshape(g.nr, g.nz),
                        n_steps=steps, stalled=int(alive.sum()))


def ion_loss_rate(ion_capture, rho_ion, floor=1e-12):
    """k_loss (1/s) for ehd.solve_corona from a captured ion current density
    and the ion density it was captured from."""
    return np.where(np.abs(rho_ion) > floor, np.abs(ion_capture) / np.maximum(np.abs(rho_ion), floor), 0.0)


# ---------------------------------------------------------------------------
# A full collection section: march emitter periods, two-way coupled
# ---------------------------------------------------------------------------

@dataclass
class WireTubeSection:
    """Coaxial wire-in-tube electrostatic precipitator, the canonical tubular ESP
    (White 1963, Industrial Electrostatic Precipitation; Luebbert 2012; tests/test_ehd.py's exact Kaptsov
    solution): a corona wire of radius `wire_radius` on the axis of a grounded
    tube of radius R. One period is a length `period` of uniform wire, resolved
    with `nz` axial cells (the corona is uniform in z without particles; the
    particle space charge builds up along the period). `n_periods` periods make
    the section.

    The section interface march_section needs: R, mobility, n_periods and
    build() -> (AxiGrid, AxiElectrostatics) of one z-periodic cell."""

    R: float
    wire_radius: float
    period: float
    n_periods: int
    voltage: float
    mobility: float = 2.1e-4
    rel_air_density: float = 1.0
    nz: int = 8                   # axial cells per period
    wire_cells: int = 10          # cells per wire radius at the wire surface
    h_coarse: float = None        # default R / 50
    growth: float = 1.12
    onset_scale: float = 1.0      # multiplies the onset field (calibration / uncertainty studies)
    # "peek" (default): Peek's law on the wire radius. "ionization": the self-sustaining-discharge
    # criterion (stonelab.corona_onset) on this grid's own Laplace field along the wire's field line,
    # in moist air of `abs_humidity` g/m^3 at `rel_air_density`.
    onset_model: str = "peek"
    abs_humidity: float = 0.0
    onset_kw: dict = None         # extra corona_onset.onset options (model, humidity, K, gamma)

    def build(self):
        from .ehd import AxiElectrostatics, AxiGrid, Conductor, graded_faces, peek_onset_field, rod_sdf

        r0 = self.wire_radius
        rf = graded_faces(0.0, self.R, [r0], r0 / self.wire_cells, self.h_coarse or self.R / 50, growth=self.growth)
        zf = np.linspace(0.0, self.period, self.nz + 1)
        g = AxiGrid(rf, zf, periodic_z=True)
        wire = Conductor("wire", rod_sdf(r0), potential=self.voltage, emits=True,
                         onset_field=self.onset_scale * peek_onset_field(r0, self.rel_air_density))
        es = AxiElectrostatics(g, [wire])
        _apply_onset_model(self, es, wire)
        return g, es


def _apply_onset_model(sec, es, emitter):
    """Peek (already set on `emitter`) or the ionization-integral onset on es's own Laplace field."""
    if sec.onset_model == "ionization":
        from . import corona_onset
        gas = corona_onset.GasState.from_delta(sec.rel_air_density, sec.abs_humidity)
        k = next(i for i, c in enumerate(es.conductors) if c is emitter)
        res = corona_onset.conductor_onset_field(es, k, gas, **(sec.onset_kw or {}))
        emitter.onset_field = sec.onset_scale * res.surface_field
        sec.onset_result = res
    elif sec.onset_model != "peek":
        raise ValueError(f"unknown onset_model {sec.onset_model!r}")


@dataclass
class NeedlePlaneCell:
    """One corona needle on the axis, its tip `gap` from a grounded plane (point-to-plane, the classic
    needle corona; the axisymmetric unit of a needle-array precipitator, whose collector is unrolled
    into the plane). The needle (ehd.needle_sdf: a round cone of shank radius `needle_radius`, tip
    radius `tip_radius`, length `needle_length`) grows out of a support at its potential: a plane
    (`support_radius` = inf) or a sphere of `support_radius` (the axisymmetric stand-in for a curved
    carrier; a sphere of radius 2 a has the mean curvature of a rod of radius a). The lateral boundary
    is a grounded cylinder of radius `R_cell`, far away by default: an isolated needle.
    Not a march section (no flow-through period): build() -> (grid, electrostatics) for
    ehd.solve_corona; onset_voltage() is its Laplace onset."""

    gap: float
    tip_radius: float
    needle_length: float
    needle_radius: float
    voltage: float
    support_radius: float = np.inf
    R_cell: float = None          # default 2.5 * (gap + needle_length)
    rel_air_density: float = 1.0
    tip_cells: int = 8            # cells per tip radius at the tip
    h_coarse: float = None        # default gap / 20
    growth: float = 1.2
    onset_scale: float = 1.0
    onset_model: str = "peek"     # or "ionization" (see WireTubeSection)
    abs_humidity: float = 0.0
    onset_kw: dict = None
    z_support: float = 2e-3       # gas below the support sphere / the support plane's height

    def build(self):
        from .ehd import AxiElectrostatics, AxiGrid, Conductor, graded_faces, needle_sdf, peek_onset_field

        rt, L, rs, z0 = self.tip_radius, self.needle_length, self.support_radius, self.z_support
        R = self.R_cell or 2.5 * (self.gap + L)
        hc = self.h_coarse or self.gap / 20
        hf = rt / self.tip_cells
        if np.isinf(rs):
            z_base, z_end = z0, -np.inf
            support = Conductor("support", lambda r, z: z - z0, potential=self.voltage)
        else:
            zc = z0 + rs
            z_base, z_end = zc + rs, zc          # the shank ends inside the sphere
            support = Conductor("support", lambda r, z: np.hypot(r, z - zc) - rs, potential=self.voltage)
        z_tip = z_base + L
        z_plane = z_tip + self.gap
        rf = graded_faces(0.0, R, [0.0, rt, self.needle_radius], hf, hc, growth=self.growth)
        # the apex on a face: the tip field (and so the onset) is then a smooth function of the grid
        # instead of jumping +-7 % with where the graded faces happen to fall around it; the support
        # surface resolved (a coarse cell straddling it loses the support)
        zf = graded_faces(0.0, z_plane + 1e-3, [z0, z_base, z_tip - rt, z_tip + rt, z_plane], hf, hc,
                          growth=self.growth, pins=[z_tip])
        g = AxiGrid(rf, zf)
        needle = Conductor("needle", needle_sdf(z_tip, rt, self.needle_radius, L, z_end=z_end), potential=self.voltage,
                           emits=True, onset_field=self.onset_scale * peek_onset_field(rt, self.rel_air_density))
        plane = Conductor("plane", lambda r, z: z_plane - z, potential=0.0)
        es = AxiElectrostatics(g, [needle, support, plane])
        _apply_onset_model(self, es, needle)
        return g, es

    def onset_voltage(self) -> float:
        """|V| of corona onset: the Laplace tip field reaches the needle's onset field."""
        from .ehd import laplace_onset_voltage
        return laplace_onset_voltage(self.build()[1])


@dataclass
class SpikedRodSection:
    """A rod of radius `rod_radius` on the axis of a grounded tube of radius R, carrying radial spikes
    (needles, barbs) whose tips stand at `tip_radius_from_axis` with tip curvature radius `tip_radius`,
    one row every `period`, `n_periods` rows. Axisymmetric reduction: each row is smeared azimuthally
    into a thin fin on the rod (a disc of thickness 2 tip_radius with a fully rounded edge,
    ehd.disc_sdf), so it emits from a ring instead of from points. The ring has the spikes' gap, ion
    path and mutual space-charge shielding, but a ring of curvature tip_radius concentrates the field far
    less than a point of that curvature: with the same onset field it starts much later and carries less
    current than the spikes it stands for. `onset_scale` is the knob to give it the spike row's current
    (e.g. NeedlePlaneCell x spikes per row); that closure is the caller's, and model-to-model.
    The march_section interface (R, mobility, n_periods, build()); the rod and the fin are compiled
    kernel shapes ("rod", "disc"), so particles track in wck."""

    R: float
    rod_radius: float
    tip_radius_from_axis: float
    tip_radius: float
    period: float
    n_periods: int
    voltage: float
    mobility: float = 2.1e-4
    rel_air_density: float = 1.0
    edge_cells: int = 12          # cells per tip radius at the fin edge (onset -1.5 % vs 32)
    h_coarse: float = None        # default R / 25
    growth: float = 1.2
    onset_scale: float = 1.0
    onset_model: str = "peek"     # or "ionization" (see WireTubeSection)
    abs_humidity: float = 0.0
    onset_kw: dict = None

    def build(self):
        from .ehd import AxiElectrostatics, AxiGrid, Conductor, disc_sdf, graded_faces, peek_onset_field, rod_sdf

        a, rd, p = self.tip_radius, self.tip_radius_from_axis, self.period
        if not (0 <= self.rod_radius < rd - 2 * a and rd < self.R and 2 * a < p):
            raise ValueError("SpikedRodSection: need rod_radius < tip_radius_from_axis - 2 tip_radius, "
                             "tip_radius_from_axis < R, 2 tip_radius < period")
        hf = a / self.edge_cells
        hc = self.h_coarse or self.R / 25
        # the edge apex (rd, p/2) on faces: see NeedlePlaneCell
        rf = graded_faces(0.0, self.R, [self.rod_radius, rd - a, rd + a], hf, hc, growth=self.growth, pins=[rd])
        zf = graded_faces(0.0, p, [p / 2 - a, p / 2 + a], hf, hc, growth=self.growth, pins=[p / 2])
        g = AxiGrid(rf, zf, periodic_z=True)
        fin = Conductor("spike_row", disc_sdf(p / 2, rd, 2 * a), potential=self.voltage, emits=True,
                        onset_field=self.onset_scale * peek_onset_field(a, self.rel_air_density))
        conds = [fin]
        if self.rod_radius > 0:
            conds.append(Conductor("rod", rod_sdf(self.rod_radius), potential=self.voltage))
        es = AxiElectrostatics(g, conds)
        _apply_onset_model(self, es, fin)
        return g, es


@dataclass
class SectionResult:
    collected_frac: np.ndarray       # per class, of the inlet number flow
    emitter_frac: np.ndarray         # per class, deposited on the emitters (fouling)
    escaped_frac: np.ndarray         # per class, leaving the top
    current_per_period: list         # A, wall current in each period
    current_no_mist: float           # A per period, same corona without particles
    exit_charge: np.ndarray          # per class, mean charge of escaping drops
    wall_field_kV_cm: list           # mean wall field per period
    periods: list = field(default_factory=list)
    no_mist: object = None           # the CoronaSolution without particles (fields for plots)
    fell_back_frac: np.ndarray = None  # per class, fell back out of the section's entrance (inertial drops)
    cell_G: float = None             # Pa/m, resolved cell flow's mean pressure gradient (emitters + tube wall)


@runstore.hook("ehd_particles.march_section")
def march_section(sec, polarity: int, U: float, radii, number_conc, q_in=None,
                  n_per_class: int = 1500, coupling_iters: int = 3, relax: float = 0.6, seed: int = 0,
                  verbose: bool = False, parcels: Parcels = None, inertia=None, resize=None,
                  adaptive_iters: int = 0, adaptive_tol: float = 0.02, cell_flow: str = "potential",
                  periodic_wrap: bool = None, conservative_flow: bool = False, crn: bool = False,
                  scan_lam=None, crn_coupling: str = "ramp") -> SectionResult:
    """Two-way coupled corona + droplets through every period of a section.
    `sec` is any section with R, mobility, n_periods and build() -> (grid,
    electrostatics) of one z-periodic emitter cell (WireTubeSection, or a
    caller's own emitter geometry). `number_conc` is drops/m^3 per class at the inlet (mixing-cup), `q_in` an
    optional per-class inlet charge (e.g. electrospray carryover, signed).
    `parcels` replaces the well-mixed inlet with given inlet parcels (e.g.
    the radial profile a resolved spray stage hands over); `radii` and
    `number_conc` must still name the classes (number_conc = class number
    flow / Q, used for the per-class fractions).
    Within a period: corona -> track -> (rho_p, k_loss) -> corona ...,
    under-relaxed; the period's exiting parcels feed the next. The locally
    periodic assumption is the standard one for precipitator sections: the
    particle state changes slowly over one emitter period.
    `inertia`: see track_period. `resize(p, parcels)`, if given, returns the
    parcels' radii for period p (e.g. condensation growth that a resolved gas
    solution computes along the section); the classes keep their identity.
    `adaptive_iters` > 0 couples up to that many iterations per period, halving
    the relaxation whenever the current oscillates, until it changes by less
    than `adaptive_tol` of the clean-air current (default 0: the fixed
    `coupling_iters`, as before). `cell_flow`: "potential" (the pipe profile
    with a potential correction around the emitters, as before) or "resolved"
    (stonelab.ehd_flow's converged RANS flow through the emitter cell: wakes and
    recirculation; Newton-Krylov, the true volume flow, mixing-length closure)
    or "resolved_sst" (the same with k-omega SST, which matches OpenFOAM's
    kOmegaSST to ~5% on G). `periodic_wrap`: see track_period; by default on
    with a resolved flow, off otherwise.
    `conservative_flow`: sample the gas velocity from conservative MAC face
    values (the potential flow rebuilt on the MAC grid, or the resolved flow's
    own faces), so tracers stay well mixed (default False: bilinear cell values,
    as before).
    `crn`: common random numbers within each period -- every tracking of period
    p draws the same stream (seeded by (seed, p)), so the coupling's
    evaluations differ only through the field, not through tracer noise; with
    `adaptive_iters` the self-consistent quench state is then always solved
    for (Illinois regula falsi on lam, bracket extended above 1 when the drops
    hold more charge than assumed) instead of only when the relaxed iterate
    fails a noisy consistency check, so the result is a continuous function of
    the inlet load and independent of how many trackings the solve took.
    periods[p]["lam"] reports the state found. `scan_lam` (a sequence of lam)
    additionally records, per period, the charge mismatch f(lam) from a warm
    started and from a cold (continuation) corona solve: a diagnostic for
    multiple self-consistent states (periods[p]["scan"]).
    `crn_coupling="ramp"` (with crn and adaptive_iters) solves the full field
    fixed point instead of the one-parameter lam family: the period starts
    from the clean corona and the mist load is ramped up to its value (the
    start-up history: the corona runs before the mist arrives), relaxed
    Picard on (rho_p, k_loss) at every step, then iterated at full load with
    the relaxation halved whenever the current reverses; periods[p]["ramp"]
    reports the final current change."""
    from .ehd import solve_corona

    rng = np.random.default_rng(seed)
    g, es = sec.build()
    flow = PipeFlow(U=U, R=sec.R)
    Q = U * np.pi * sec.R ** 2
    radii = np.asarray(radii, float)
    nf = np.asarray(number_conc, float) * Q
    if parcels is None:
        parcels = Parcels.uniform_inlet(radii, nf, n_per_class, flow, rng, q0=q_in)
    ur, uz = flow_around_emitters(es, flow)
    D_gas = faces = cell_G = None
    if conservative_flow and cell_flow == "potential":
        v_f, u_f, ur, uz = mac_potential_flow(es, flow)
        faces = (v_f, u_f)
    if cell_flow in ("resolved", "resolved_sst"):
        from .ehd_flow import solve_cell_flow_coupled
        turb = "sst" if cell_flow == "resolved_sst" else "mixing_length"
        cf = solve_cell_flow_coupled(es, U, bulk="volume", turbulence=turb)
        if cf.converged:
            ur, uz = cf.ur, cf.uz
            cell_G = float(cf.G)
            D_gas = np.maximum(cf.nut, 0.0)
            if conservative_flow:
                faces = (cf.v_face, cf.u_face)
        elif verbose:
            print("  resolved cell flow did not converge: potential flow kept")
    elif cell_flow != "potential":
        raise ValueError(f"march_section: cell_flow {cell_flow!r}")
    if periodic_wrap is None:
        periodic_wrap = cell_flow != "potential"
    base = solve_corona(es, sec.mobility, polarity, gas_velocity=(ur, uz))
    I0 = base.current_wall
    if verbose:
        print(f"  corona without mist: {I0 * 1e6:.2f} uA/period, converged={base.converged}")
    k = len(radii)
    wall, emit, fell = np.zeros(k), np.zeros(k), np.zeros(k)
    currents, fields, periods = [], [], []
    prev = base
    for p in range(sec.n_periods):
        if resize is not None and len(parcels.r):
            parcels.a = np.asarray(resize(p, parcels), float)
        rho_p = np.zeros((g.nr, g.nz))
        k_loss = np.zeros((g.nr, g.nz))
        sol = prev
        rho_ref = kl_ref = None
        lam_p, scan = None, None
        if crn:
            # one stream per period, restarted for every tracking in it
            prng = lambda: np.random.default_rng([seed, p])   # noqa: E731
            if adaptive_iters:
                # reference charge: the drops tracked in the clean corona (the most charge they can
                # take up), so the self-consistent state lies in lam in [0, 1]: lam = 0 is the clean
                # corona, lam = 1 the corona quenched by the clean-corona charge. A reference tracked
                # in the previous period's (quenched, possibly extinguished) field carries next to no
                # charge, and scaling that up says nothing about the charge the drops take in a live
                # corona (measured: periods behind an extinguished one reported the clean current)
                sol = base
        else:
            prng = lambda: rng                                 # noqa: E731
        for it in range(1 if (crn and adaptive_iters) else coupling_iters):
            res = track_period(es, sol, parcels, flow, sec.mobility, polarity, prng(), n_classes=k,
                               gas_velocity=(ur, uz), inertia=inertia, eddy_diffusivity=D_gas,
                               periodic_wrap=periodic_wrap, gas_faces=faces)
            rho_p = (1 - relax) * rho_p + relax * res.rho_particles if it else res.rho_particles
            k_loss = (1 - relax) * k_loss + relax * ion_loss_rate(res.ion_capture, sol.rho_ion) if it \
                else ion_loss_rate(res.ion_capture, sol.rho_ion)
            if it == 0:
                rho_ref, kl_ref, sol_ref = rho_p.copy(), k_loss.copy(), sol
            sol = solve_corona(es, sec.mobility, polarity, rho_particles=rho_p, k_loss=k_loss,
                               gas_velocity=(ur, uz), initial=sol)
        ramp_ok = False
        if crn and adaptive_iters and crn_coupling == "ramp":
            w0 = parcels.w.copy()
            # `sol` is now the corona against the clean-corona drop charge (the first tracking above):
            # if that barely quenches it, the fixed point is close and needs no ramp
            light = abs(sol.current_emitted) > 0.9 * abs(base.current_emitted)
            if light:
                rho_p, k_loss, a_rel, steps = rho_ref.copy(), kl_ref.copy(), 0.5, ()
            else:
                sol, rho_p, k_loss, a_rel = base, np.zeros((g.nr, g.nz)), np.zeros((g.nr, g.nz)), 0.5
                steps = (0.1, 0.25, 0.5, 0.75, 1.0)
            I_hist = []
            try:
                for s_ in steps:
                    parcels.w = w0 * s_
                    for _ in range(2):
                        r_s = track_period(es, sol, parcels, flow, sec.mobility, polarity, prng(), n_classes=k,
                                           gas_velocity=(ur, uz), inertia=inertia, eddy_diffusivity=D_gas,
                                           periodic_wrap=periodic_wrap, gas_faces=faces)
                        rho_p = (1 - a_rel) * rho_p + a_rel * r_s.rho_particles
                        k_loss = (1 - a_rel) * k_loss + a_rel * ion_loss_rate(r_s.ion_capture, sol.rho_ion)
                        sol = solve_corona(es, sec.mobility, polarity, rho_particles=rho_p, k_loss=k_loss,
                                           gas_velocity=(ur, uz), initial=sol)
                Qc = lambda rho: float(np.sum(np.abs(rho) * g.volume))   # noqa: E731
                d_prev, e = 0.0, np.inf
                for _ in range(4 * adaptive_iters):
                    r_s = track_period(es, sol, parcels, flow, sec.mobility, polarity, prng(), n_classes=k,
                                       gas_velocity=(ur, uz), inertia=inertia, eddy_diffusivity=D_gas,
                                       periodic_wrap=periodic_wrap, gas_faces=faces)
                    # self-consistency: the charge the drops take up in this corona vs the charge it assumed
                    q_new, q_old = Qc(r_s.rho_particles), Qc(rho_p)
                    d = q_new - q_old
                    e = abs(d) / max(q_new, q_old, 1e-300)
                    I_hist.append((float(sol.current_emitted), float(e)))
                    if e < adaptive_tol:
                        break
                    if d * d_prev < 0:
                        a_rel = max(a_rel * 0.5, 1 / 64)
                    d_prev = d
                    rho_p = (1 - a_rel) * rho_p + a_rel * r_s.rho_particles
                    k_loss = (1 - a_rel) * k_loss + a_rel * ion_loss_rate(r_s.ion_capture, sol.rho_ion)
                    sol = solve_corona(es, sec.mobility, polarity, rho_particles=rho_p, k_loss=k_loss,
                                       gas_velocity=(ur, uz), initial=sol)
            finally:
                parcels.w = w0
            ramp_ok = bool(e < adaptive_tol)
            scan = dict(ramp=I_hist, relax=a_rel, consistency=float(e), ok=ramp_ok)
            if verbose:
                print(f"  period {p}: ramped to I={sol.current_emitted * 1e6:.2f} uA in {len(I_hist)} full-load its"
                      f" (consistency {e:.3g}{'' if ramp_ok else ': not reached, lam fallback'})")
        if crn and adaptive_iters and rho_ref is not None and not ramp_ok:
            vol = g.volume
            Qc = lambda rho: float(np.sum(np.abs(rho) * vol))   # noqa: E731
            q_ref = Qc(rho_ref)

            def corona_at(lam, initial=sol_ref):
                return solve_corona(es, sec.mobility, polarity, rho_particles=lam * rho_ref, k_loss=lam * kl_ref,
                                    gas_velocity=(ur, uz), initial=initial)

            def mismatch(lam, initial=sol_ref):
                s_l = corona_at(lam, initial)
                r_l = track_period(es, s_l, parcels, flow, sec.mobility, polarity, prng(), n_classes=k,
                                   gas_velocity=(ur, uz), inertia=inertia, eddy_diffusivity=D_gas,
                                   periodic_wrap=periodic_wrap, gas_faces=faces)
                return (Qc(r_l.rho_particles) - lam * q_ref) / max(q_ref, 1e-300), s_l

            if scan_lam is not None and q_ref > 0:
                scan = [dict(lam=float(l_), f_warm=float(mismatch(l_)[0]), f_cold=float(mismatch(l_, None)[0]),
                             I_warm=float(corona_at(l_).current_wall), I_cold=float(corona_at(l_, None).current_wall))
                        for l_ in scan_lam]
            if q_ref > 0:
                # f(lam) = (charge the drops take up in the corona quenched by lam * rho_ref) / q_ref - lam:
                # f(0) > 0; more space charge -> less current -> less drop charge, so f falls through one root
                lo, flo = 0.0, mismatch(0.0)[0]
                hi, (fhi, s_hi) = 1.0, mismatch(1.0)
                while fhi > 0 and hi < 8.0:
                    lo, flo = hi, fhi
                    hi *= 2.0
                    fhi, s_hi = mismatch(hi)
                lam, s_best, side = hi, s_hi, 0
                if fhi <= 0 < flo:
                    for _ in range(adaptive_iters):
                        lam = hi - fhi * (hi - lo) / (fhi - flo)
                        f, s_l = mismatch(lam)
                        if abs(f) < adaptive_tol * max(1.0, lam) or hi - lo < 1e-4:
                            s_best = s_l
                            break
                        if f > 0:
                            lo, flo = lam, f
                            if side == -1:
                                fhi *= 0.5
                            side = -1
                        else:
                            hi, fhi = lam, f
                            if side == 1:
                                flo *= 0.5
                            side = 1
                        s_best = s_l
                sol, lam_p = s_best, float(lam)
                if verbose:
                    print(f"  period {p}: self-consistent lam={lam_p:.4f} (crn)")
        elif adaptive_iters and rho_ref is not None and not crn:
            # Dense charged mist can quench the corona, and the relaxed iteration then swings
            # between full current and none. Check self-consistency; if the drops' charge
            # against the coupled field is not the charge assumed, find the consistent
            # (partly quenched) state on the scalar lam: corona with lam * (charge the drops
            # take up in the field they entered), drops tracked in that corona carry lam * Q_ref.
            vol = g.volume
            Q = lambda rho: float(np.sum(np.abs(rho) * vol))
            q_ref = Q(rho_ref)
            chk = track_period(es, sol, parcels, flow, sec.mobility, polarity, rng, n_classes=k,
                               gas_velocity=(ur, uz), inertia=inertia, eddy_diffusivity=D_gas,
                               periodic_wrap=periodic_wrap, gas_faces=faces)
            if q_ref > 0 and abs(Q(chk.rho_particles) - Q(rho_p)) > adaptive_tol * 10 * max(Q(rho_p), q_ref * 1e-3):
                def corona_at(lam):
                    return solve_corona(es, sec.mobility, polarity, rho_particles=lam * rho_ref, k_loss=lam * kl_ref,
                                        gas_velocity=(ur, uz), initial=sol_ref)
                lo, hi, s_hi = 0.0, 1.0, None
                for _ in range(adaptive_iters):
                    lam = 0.5 * (lo + hi)
                    s_l = corona_at(lam)
                    r_l = track_period(es, s_l, parcels, flow, sec.mobility, polarity, rng, n_classes=k,
                                       gas_velocity=(ur, uz), inertia=inertia, eddy_diffusivity=D_gas,
                               periodic_wrap=periodic_wrap, gas_faces=faces)
                    f = Q(r_l.rho_particles) - lam * q_ref
                    if f > 0:
                        lo = lam
                    else:
                        hi, s_hi = lam, s_l
                    if abs(f) < adaptive_tol * q_ref or hi - lo < 1e-3:
                        break
                sol = corona_at(0.5 * (lo + hi))
                if verbose:
                    print(f"  period {p}: corona-mist coupling settled at lam={0.5 * (lo + hi):.3f} "
                          f"(drop charge x{q_ref and Q(rho_p) / q_ref:.2f} before)")
        # final transport of this period against the coupled field
        res = track_period(es, sol, parcels, flow, sec.mobility, polarity, prng(), n_classes=k,
                           gas_velocity=(ur, uz), inertia=inertia, eddy_diffusivity=D_gas,
                               periodic_wrap=periodic_wrap, gas_faces=faces)
        wall += res.wall_number
        emit += res.emitter_number
        if res.fell_back_number is not None:
            fell += res.fell_back_number
        currents.append(sol.current_wall)
        fields.append(float(np.mean(sol.E_r[-1, :])) / 1e5)
        periods.append({"current": sol.current_wall, "to_particles": sol.current_to_particles,
                        "emitted": sol.current_emitted,
                        "converged": sol.converged, "wall": res.wall_number.copy(), "lam": lam_p, "scan": scan})
        if verbose:
            print(f"  period {p}: I={sol.current_wall * 1e6:.2f} uA (to drops {sol.current_to_particles * 1e6:.2f}), "
                  f"collected so far {wall.sum() / nf.sum():.3f}, conv={sol.converged}")
        parcels = res.exiting
        prev = sol
        if len(parcels.r) == 0:
            break
    # Periods the drops never reach still run their corona: clean air, i.e. the
    # no-mist solution (same periodic cell). Without them the section's current
    # and power counted only the periods up to the last surviving parcel.
    for p in range(len(currents), sec.n_periods):
        currents.append(I0)
        fields.append(float(np.mean(base.E_r[-1, :])) / 1e5)
        periods.append({"current": I0, "to_particles": 0.0, "emitted": base.current_emitted,
                        "converged": base.converged, "wall": np.zeros(k)})
    esc = np.zeros(k)
    np.add.at(esc, parcels.cls, parcels.w)
    exit_q = np.array([parcels.q[parcels.cls == c].mean() if np.any(parcels.cls == c) else 0.0 for c in range(k)])
    return SectionResult(collected_frac=wall / nf, emitter_frac=emit / nf, escaped_frac=esc / nf,
                         current_per_period=currents, current_no_mist=I0, exit_charge=exit_q,
                         wall_field_kV_cm=fields, periods=periods, no_mist=base, fell_back_frac=fell / nf,
                         cell_G=cell_G)
