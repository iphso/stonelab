"""Two-fluid multi-scale immiscible flow, 2D reference (Wretborn, Stomakhin & Batty,
"A unified multi-scale method for simulating two-phase immiscible flows", ToG 45(6) 247,
SIGGRAPH Asia 2026).

One shared MAC grid carries a SUBMERGED phase (rasterized from massful FLIP particles) and
an AMBIENT phase (an Eulerian velocity on the same faces; its fraction is the complement).
The phases exchange a closure force f^{a->s} = D (u^a - u^s) that blends a near-no-slip
linear drag in resolved (stratified) regions [Strubelj & Tiselj 2011] with a Stokes +
quadratic sub-grid drag for dispersed particles [Wretborn et al. 2022], plus a virtual-mass
term. Each face's two momentum equations are solved together inside the pressure
projection, so the coupling is implicit and stays stable at 1:1000 density ratios.

What is here, by paper section:
  5.2  GIMP rasterization with the clamped box basis (Lambda~0) and the zeroth-order grid
       interpolant N0: a particle is a box of side max(sqrt(V), h) with density
       min(1, V/h^2), so its volume is exact whatever its size relative to the grid.
       Cell weights fold at the walls (the paper's reflected particles, for fraction only).
  6.1  fraction (Eq. 13) and mass-averaged face velocity (Eq. 15). The submerged density is
       one constant per run here (Eq. 14 is not needed).
  6.2  fraction correction (Eqs. 18-20): saturated regions are closed and smoothed so that
       numerical gaps do not drive spurious flow.
  6.3  dispersed classification (Eqs. 25-27), effective radius (Eq. 28), linear drag
       (Eq. 29), quadratic drag (Eq. 30), virtual mass (Eqs. 32-34).
  6.4  the coupled two-field projection (Eqs. 35-42), derived here per face: the 2x2 system
       for (u^s, u^a) is eliminated in closed form, leaving one SPD variable-coefficient
       Poisson problem for the shared pressure.
  6.6  FLIP update (Eq. 45); 6.7 semi-Lagrangian ambient advection, RK2 particle advection.

Deviations, each deliberate:
  * Virtual mass explicit part (Eq. 34): the backward-Euler split of
    phi^s phi^a rho^a psi (du^a/dt - du^s/dt) is D^VM (du_{n+1}) - D^VM (du_n), so the
    explicit force on the submerged phase is  -D^VM (u^a_n - u^s_n). Eq. 43 as printed
    adds +f^VM/phi^s, which with Eq. 34 would turn the term into an extra drag on a steady
    slip. test_twofluid checks that VM leaves terminal velocities unchanged. With this sign
    it does (to <0.1 %); with the sign as we read Eqs. 34 and 43, 0.5-1 mm air bubbles in
    water rise at 40-50 % of their terminal speed.
  * `drag="schiller_naumann"` replaces Eq. 30's quadratic term (C_d = 1, i.e. Stokes +
    0.5 rho A u^2) by Stokes x (1 + 0.15 Re^0.687). Against Gunn & Kinzer's measured
    terminal speeds of water drops in air, the paper's closure is within 15 % for
    d <= 0.6 mm and 17-30 % slow from 0.8 to 5 mm; Schiller-Naumann is within 8 % from
    0.1 to 2 mm and too fast above 2 mm, where real drops flatten.
  * No surface tension, no particle splitting, uniform grid, 2D. In 2D a particle's V is
    an area (it sets the fraction); its drag radius r is a separate per-particle attribute
    (the 3D droplet the particle stands for), so the drag law is the 3D one.
Boundaries: each side is a wall or open (`Params.open_sides`). An open side holds the
ambient hydrostatic pressure one cell outside it (the paper's ambient border condition, with
p = 0 above the top); submerged particles that cross it are removed. A wall face can carry
an inflow velocity (`nozzle`), the paper's fluxed boundary in its simplest form.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy import ndimage

from . import gridsolve

G = 9.81
EPS_M = 1e-9  # kg/m^3: floor on a phase's fractional mass (Sec. 6.4 removable singularities)


@dataclass
class Params:
    rho_s: float = 1000.0      # submerged density (water; 1.2 for bubbles)
    rho_a: float = 1.2         # ambient density
    mu_a: float = 1.81e-5      # ambient dynamic viscosity (enters the drag)
    gravity: float = G
    phi_R: float = 0.5         # fraction-correction threshold (Sec. 6.2)
    phi_UR: float = 0.3        # dispersed threshold (Eq. 25)
    gamma_dt: float = 1e-4     # relaxation time gamma = gamma_dt * dt (Eq. 22)
    psi_r: float = 1.0         # effective-radius scale (Eq. 28)
    psi_NL: float = 1.0        # quadratic drag scale (Eq. 30)
    psi_VM: float = 0.5        # virtual mass coefficient (sphere)
    flip: float = 0.95         # FLIP blend nu (Eq. 45)
    cfl: float = 1.0
    dt_max: float = 5e-3
    drag: str = "paper"        # "paper" (Eq. 30) or "schiller_naumann"
    correct_fraction: bool = True
    open_sides: str = "t"      # which of l, r, b, t are open (hydrostatic ambient pressure)


def drag_per_volume(r, du, rho, mu, psi_NL=1.0, law="paper"):
    """Drag force per unit submerged volume / slip speed [kg/m^3/s] for a sphere of radius r:
    F/(V du). 'paper' is Eqs. 29-30 in the fully dispersed limit."""
    r = np.asarray(r, float)
    stokes = 9.0 * mu / (2.0 * r * r)
    if law == "paper":
        return stokes + psi_NL * 3.0 * rho * np.abs(du) / (8.0 * r)
    Re = 2.0 * r * rho * np.abs(du) / mu
    return stokes * (1.0 + 0.15 * Re ** 0.687)


def terminal_velocity(r, rho_p, rho_f, mu, psi_NL=1.0, law="paper"):
    """Slip speed at which drag_per_volume * u = |rho_p - rho_f| g (bisection)."""
    target = abs(rho_p - rho_f) * G
    lo, hi = 0.0, 100.0
    for _ in range(200):
        m = 0.5 * (lo + hi)
        if drag_per_volume(r, m, rho_f, mu, psi_NL, law) * m < target:
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


# Gunn & Kinzer (1949), "The terminal velocity of fall for water droplets in stagnant air",
# J. Meteorology 6:243-248, Table 2 (1013 hPa, 20 C): diameter [mm], speed [m/s].
GUNN_KINZER = np.array([
    (0.1, 0.27), (0.2, 0.72), (0.3, 1.17), (0.4, 1.62), (0.5, 2.06), (0.6, 2.47),
    (0.8, 3.27), (1.0, 4.03), (1.2, 4.64), (1.4, 5.17), (1.6, 5.65), (1.8, 6.09),
    (2.0, 6.49), (2.4, 7.18), (3.0, 8.06), (4.0, 8.83), (5.0, 9.09),
])


# ---------------------------------------------------------------- particle <-> grid weights

def _axis_overlap(x, half, h, n, off, M, fold):
    """Per particle, the M grid nodes along one axis (node k at (k+off)h, control volume
    [k+off-1/2, k+off+1/2]h) and the overlap length of [x-half, x+half] with each."""
    k0 = np.floor((x - half) / h - off + 0.5).astype(np.int64)
    ks = k0[:, None] + np.arange(M)[None, :]
    lo = (ks + off - 0.5) * h
    ov = np.clip(np.minimum((x + half)[:, None], lo + h) - np.maximum((x - half)[:, None], lo), 0.0, None)
    if fold:  # mirror across the walls: the reflected particles of Eqs. 16-17
        ks = np.where(ks < 0, -1 - ks, ks)
        ks = np.where(ks >= n, 2 * n - 1 - ks, ks)
    else:
        ov = np.where((ks < 0) | (ks >= n), 0.0, ov)
    return np.clip(ks, 0, n - 1), ov


def weights(x, V, h, shape, off, fold):
    """GIMP weights w_qi (Eq. 6) of Lambda~0 (Eq. 10) against N0 (Eq. 11): flat indices and
    weights, (N, M*M). For an unclipped particle the weights sum to 1."""
    L = np.maximum(np.sqrt(V), h)
    c = np.minimum(1.0, V / (h * h))
    M = int(np.ceil(L.max() / h)) + 1 if len(L) else 1
    ix, ox = _axis_overlap(x[:, 0], L / 2, h, shape[0], off[0], M, fold)
    iy, oy = _axis_overlap(x[:, 1], L / 2, h, shape[1], off[1], M, fold)
    idx = (ix[:, :, None] * shape[1] + iy[:, None, :]).reshape(len(x), -1)
    w = ((c / V)[:, None, None] * ox[:, :, None] * oy[:, None, :]).reshape(len(x), -1)
    return idx, w


def splat(idx, w, val, size):
    return np.bincount(idx.ravel(), weights=(w * val[:, None]).ravel(), minlength=size)


def gather(idx, w, grid):
    return (grid.ravel()[idx] * w).sum(axis=1)


# ---------------------------------------------------------------- grid helpers

def bilinear(f, x, y, h, off):
    """Sample a grid field (node (i, j) at ((i+off0)h, (j+off1)h)) at points, clamped."""
    gx = np.clip(x / h - off[0], 0, f.shape[0] - 1)
    gy = np.clip(y / h - off[1], 0, f.shape[1] - 1)
    i0 = np.minimum(gx.astype(int), f.shape[0] - 2) if f.shape[0] > 1 else np.zeros_like(gx, int)
    j0 = np.minimum(gy.astype(int), f.shape[1] - 2) if f.shape[1] > 1 else np.zeros_like(gy, int)
    fx, fy = gx - i0, gy - j0
    i1 = np.minimum(i0 + 1, f.shape[0] - 1)
    j1 = np.minimum(j0 + 1, f.shape[1] - 1)
    return ((1 - fx) * (1 - fy) * f[i0, j0] + fx * (1 - fy) * f[i1, j0]
            + (1 - fx) * fy * f[i0, j1] + fx * fy * f[i1, j1])


def cell_to_u(c):
    f = np.empty((c.shape[0] + 1, c.shape[1]))
    f[1:-1] = 0.5 * (c[:-1] + c[1:])
    f[0], f[-1] = c[0], c[-1]
    return f


def cell_to_v(c):
    f = np.empty((c.shape[0], c.shape[1] + 1))
    f[:, 1:-1] = 0.5 * (c[:, :-1] + c[:, 1:])
    f[:, 0], f[:, -1] = c[:, 0], c[:, -1]
    return f


def cell_to_u_weighted(c, w):
    """Cell -> u-face average weighted by w (the submerged fraction), so a face between a
    submerged cell and an empty one takes the submerged cell's value."""
    W = cell_to_u(w)
    return np.where(W > 0, cell_to_u(c * w) / np.maximum(W, 1e-300), cell_to_u(c))


def cell_to_v_weighted(c, w):
    W = cell_to_v(w)
    return np.where(W > 0, cell_to_v(c * w) / np.maximum(W, 1e-300), cell_to_v(c))


def extrapolate(f, valid, passes):
    """Fill invalid entries from the mean of valid 4-neighbours, `passes` layers deep."""
    f, valid = f.copy(), valid.copy()
    for _ in range(passes):
        s = np.zeros_like(f)
        n = np.zeros_like(f)
        for sl_dst, sl_src in (((slice(1, None),), (slice(None, -1),)), ((slice(None, -1),), (slice(1, None),)),
                               ((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
                               ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))):
            s[sl_dst] += np.where(valid[sl_src], f[sl_src], 0.0)
            n[sl_dst] += valid[sl_src]
        grow = (~valid) & (n > 0)
        if not grow.any():
            break
        f[grow] = s[grow] / n[grow]
        valid = valid | grow
    return f, valid


def face_solve(ms, ma, phs, pha, K, uts, uta):
    """Eliminate a face's coupled momentum equations (Eq. 35 rows 1-2, per face):
        (ms+K) us - K ua = ms uts - dt phs Gp
        -K us + (ma+K) ua = ma uta - dt pha Gp
    Returns the Gp-free parts (As, Aa), the Gp sensitivities (Bs, Ba), and beta, the
    coefficient of the mixture flux phs us + pha ua = F* - dt beta Gp."""
    det = ms * ma + K * (ms + ma)
    As = ((ma + K) * ms * uts + K * ma * uta) / det
    Aa = (K * ms * uts + (ms + K) * ma * uta) / det
    Bs = ((ma + K) * phs + K * pha) / det
    Ba = (K * phs + (ms + K) * pha) / det
    beta = phs * Bs + pha * Ba
    return As, Aa, Bs, Ba, beta


# ---------------------------------------------------------------- the simulator

@dataclass
class Particles:
    x: np.ndarray              # (N, 2) position [m]
    v: np.ndarray              # (N, 2) velocity [m/s]
    V: np.ndarray              # (N,) volume (2D: area) [m^2]
    r: np.ndarray              # (N,) drag radius of the droplet it stands for [m]

    @staticmethod
    def empty():
        return Particles(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0), np.zeros(0))

    def append(self, x, v, V, r):
        n = len(x)
        self.x = np.vstack([self.x, x])
        self.v = np.vstack([self.v, v])
        self.V = np.concatenate([self.V, np.broadcast_to(V, (n,))])
        self.r = np.concatenate([self.r, np.broadcast_to(r, (n,))])

    def keep(self, m):
        self.x, self.v, self.V, self.r = self.x[m], self.v[m], self.V[m], self.r[m]


@dataclass
class TwoFluid2D:
    nx: int
    ny: int
    h: float
    p: Params = field(default_factory=Params)

    def __post_init__(self):
        nx, ny = self.nx, self.ny
        self.P = Particles.empty()
        self.ua = np.zeros((nx + 1, ny))       # ambient velocity, u faces
        self.va = np.zeros((nx, ny + 1))       # ambient velocity, v faces
        self.t = 0.0
        self.pressure = np.zeros((nx, ny))
        self.emitters = []                     # callables (sim, dt) -> None
        self.wall_u = np.zeros((2, ny))        # normal velocity of the left/right walls (inflow)
        # diagnostics of the last step (cell / face fields)
        self.phi_raw = np.zeros((nx, ny))
        self.phi = np.zeros((nx, ny))
        self.us = np.zeros((nx + 1, ny))
        self.vs = np.zeros((nx, ny + 1))
        self.dispersed = np.zeros(0, bool)
        self.phi_at_p = np.zeros(0)

    # ---- seeding
    def fill_box(self, x0, x1, y0, y1, per_cell=2, r=None, v=(0.0, 0.0), jitter=0.0, rng=None):
        h, k = self.h, per_cell
        d = h / k
        xs = np.arange(x0 + d / 2, x1, d)
        ys = np.arange(y0 + d / 2, y1, d)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        pts = np.stack([X.ravel(), Y.ravel()], 1)
        if jitter:
            rng = rng or np.random.default_rng(0)
            pts = pts + rng.uniform(-jitter, jitter, pts.shape) * d
        V = d * d
        self.P.append(pts, np.broadcast_to(np.asarray(v, float), pts.shape), V,
                      np.sqrt(V / np.pi) if r is None else r)

    # ---- one step
    def ambient_speed(self):
        return max(np.abs(self.ua).max(), np.abs(self.va).max())

    def step(self, dt=None):
        p, h, nx, ny = self.p, self.h, self.nx, self.ny
        if dt is None:
            vmax = max(np.abs(self.P.v).max() if len(self.P.V) else 0.0, self.ambient_speed(), 1e-6)
            dt = min(p.dt_max, p.cfl * h / vmax)
        for e in self.emitters:
            e(self, dt)
        self._advect(dt)
        P = self.P
        if len(P.V) == 0:
            self.t += dt
            return dt

        # rasterize (Sec. 6.1)
        ci, cw = weights(P.x, P.V, h, (nx, ny), (0.5, 0.5), fold=True)
        ui, uw = weights(P.x, P.V, h, (nx + 1, ny), (0.0, 0.5), fold=False)
        vi, vw = weights(P.x, P.V, h, (nx, ny + 1), (0.5, 0.0), fold=False)
        phi_raw = (splat(ci, cw, P.V, nx * ny) / (h * h)).reshape(nx, ny)
        mu_ = splat(ui, uw, P.V, (nx + 1) * ny).reshape(nx + 1, ny)
        mv_ = splat(vi, vw, P.V, nx * (ny + 1)).reshape(nx, ny + 1)
        us = splat(ui, uw, P.V * P.v[:, 0], (nx + 1) * ny).reshape(nx + 1, ny) / np.maximum(mu_, 1e-300)
        vs = splat(vi, vw, P.V * P.v[:, 1], nx * (ny + 1)).reshape(nx, ny + 1) / np.maximum(mv_, 1e-300)

        phi = self._correct(phi_raw) if p.correct_fraction else np.minimum(phi_raw, 1.0)
        phs_u, phs_v = cell_to_u(phi), cell_to_v(phi)
        # extrapolate u^s into faces that have fraction but no particle weight (Sec. 6.2)
        us, ok = extrapolate(us, mu_ > 0, 3)
        us = np.where(ok, us, self.ua)
        vs, ok = extrapolate(vs, mv_ > 0, 3)
        vs = np.where(ok, vs, self.va)

        # dispersed classification and effective radius (Eqs. 25-28)
        phq = gather(ci, cw, phi)
        disp = phq < p.phi_UR
        num = splat(ci[disp], cw[disp], P.r[disp], nx * ny).reshape(nx, ny)
        den = splat(ci[disp], cw[disp], np.ones(disp.sum()), nx * ny).reshape(nx, ny)
        rUR = num / np.maximum(den, 1e-300)
        is_disp = den > 0
        alpha = np.where(is_disp, np.minimum(phi / p.phi_UR, 1.0), 1.0)
        rho_mix = phi * p.rho_s + (1 - phi) * p.rho_a
        rR = np.sqrt(9 * p.gamma_dt * dt * p.mu_a / (2 * rho_mix))
        r_cell = alpha * rR + (1 - alpha) * p.psi_r * rUR

        # closure on faces (Eqs. 29, 30, 33)
        def closure(phs, r_f, a_f, rho_f, slip):
            pha = 1 - phs
            DL = phs * pha * 9 * p.mu_a / (2 * r_f * r_f)
            if p.drag == "paper":
                DNL = p.psi_NL * (1 - a_f) * phs * pha * 3 * rho_f * slip / (8 * r_f)
            else:  # Schiller-Naumann on the dispersed part, Stokes in the resolved part
                Re = 2 * r_f * p.rho_a * slip / p.mu_a
                DNL = (1 - a_f) * phs * pha * 9 * p.mu_a / (2 * r_f * r_f) * 0.15 * Re ** 0.687
            DVM = phs * pha * p.rho_a * p.psi_VM / dt
            return DL + DNL, DVM

        # slip speeds at faces from the pre-force velocities
        dux = self.ua - us
        dvy = self.va - vs
        dvx_c = 0.5 * (dvy[:, :-1] + dvy[:, 1:])           # cell-centred y slip
        dux_c = 0.5 * (dux[:-1] + dux[1:])                  # cell-centred x slip
        slip_u = np.sqrt(dux ** 2 + cell_to_u(dvx_c) ** 2)
        slip_v = np.sqrt(dvy ** 2 + cell_to_v(dux_c) ** 2)
        # r and alpha go to faces weighted by the fraction: a plain average with an empty
        # neighbour (alpha = 1, r = r^R ~ nm) would halve a lone droplet's radius on the
        # faces at the edge of its support and inflate its drag (~10 % slow terminal speed)
        Du, DVMu = closure(phs_u, cell_to_u_weighted(r_cell, phi), cell_to_u_weighted(alpha, phi),
                           cell_to_u(rho_mix), slip_u)
        Dv, DVMv = closure(phs_v, cell_to_v_weighted(r_cell, phi), cell_to_v_weighted(alpha, phi),
                           cell_to_v(rho_mix), slip_v)

        # explicit forces (Eqs. 43-44): gravity and the explicit half of virtual mass
        # The explicit VM force density is -DVM du_n on s and +DVM du_n on a; divided by the
        # fractional masses phi rho (DVM = phi^s phi^a rho^a psi / dt) that is finite as phi -> 0.
        pha_u, pha_v = 1 - phs_u, 1 - phs_v
        uts = us - pha_u * p.rho_a * p.psi_VM / p.rho_s * dux
        uta = self.ua + phs_u * p.psi_VM * dux
        vts = vs - pha_v * p.rho_a * p.psi_VM / p.rho_s * dvy - dt * p.gravity
        vta = self.va + phs_v * p.psi_VM * dvy - dt * p.gravity

        us_new, ua_new, vs_new, va_new = self._project(
            dt, phs_u, phs_v, Du + DVMu, Dv + DVMv, uts, uta, vts, vta)

        # FLIP (Eq. 45)
        du_p = gather(ui, uw, us_new - us)
        dv_p = gather(vi, vw, vs_new - vs)
        pic_u = gather(ui, uw, us_new)
        pic_v = gather(vi, vw, vs_new)
        P.v[:, 0] = p.flip * (P.v[:, 0] + du_p) + (1 - p.flip) * pic_u
        P.v[:, 1] = p.flip * (P.v[:, 1] + dv_p) + (1 - p.flip) * pic_v

        # ambient velocity where there is no ambient: the submerged one (Sec. 6.4)
        self.ua = np.where(pha_u > 1e-9, ua_new, us_new)
        self.va = np.where(pha_v > 1e-9, va_new, vs_new)
        self.us, self.vs = us_new, vs_new
        self.phi_raw, self.phi = phi_raw, phi
        self.dispersed, self.phi_at_p = disp, phq
        self.t += dt
        return dt

    # ---- pieces
    def _advect(self, dt):
        h = self.h
        W, H = self.nx * h, self.ny * h
        # ambient: semi-Lagrangian on its own velocity
        def vel(x, y):
            return bilinear(self.ua, x, y, h, (0.0, 0.5)), bilinear(self.va, x, y, h, (0.5, 0.0))
        X, Y = np.meshgrid(np.arange(self.nx + 1) * h, (np.arange(self.ny) + 0.5) * h, indexing="ij")
        ux, uy = vel(X, Y)
        ua = bilinear(self.ua, X - dt * ux, Y - dt * uy, h, (0.0, 0.5))
        X, Y = np.meshgrid((np.arange(self.nx) + 0.5) * h, np.arange(self.ny + 1) * h, indexing="ij")
        vx, vy = vel(X, Y)
        va = bilinear(self.va, X - dt * vx, Y - dt * vy, h, (0.5, 0.0))
        self.ua, self.va = ua, va
        o = self.p.open_sides
        if "l" not in o:
            self.ua[0] = self.wall_u[0]
        if "r" not in o:
            self.ua[-1] = self.wall_u[1]
        if "b" not in o:
            self.va[:, 0] = 0.0
        if "t" not in o:
            self.va[:, -1] = 0.0
        # particles: RK2 on the last submerged grid velocity (where it exists), else their own
        P = self.P
        if len(P.V) == 0:
            return
        def pvel(x):
            return np.stack([bilinear(self.us, x[:, 0], x[:, 1], h, (0.0, 0.5)),
                             bilinear(self.vs, x[:, 0], x[:, 1], h, (0.5, 0.0))], 1)
        if np.any(self.us) or np.any(self.vs):
            k1 = pvel(P.x)
            k2 = pvel(P.x + dt * k1)
            vgrid = 0.5 * (k1 + k2)
            # new particles (emitted this step, not yet on the grid) move with their own v
            fresh = getattr(self, "_fresh", None)
            if fresh is not None and fresh.any():
                vgrid[fresh] = P.v[fresh]
            P.x = P.x + dt * vgrid
        else:
            P.x = P.x + dt * P.v
        self._fresh = None
        out = np.zeros(len(P.V), bool)
        o = self.p.open_sides
        if "l" in o:
            out |= P.x[:, 0] < 0
        if "r" in o:
            out |= P.x[:, 0] > W
        if "b" in o:
            out |= P.x[:, 1] < 0
        if "t" in o:
            out |= P.x[:, 1] > H
        if out.any():
            P.keep(~out)
        eps = 1e-6 * h
        P.x[:, 0] = np.clip(P.x[:, 0], eps, W - eps)
        P.x[:, 1] = np.clip(P.x[:, 1], eps, H - eps)
        # a particle pushed out of a wall loses its normal velocity into the wall
        P.v[:, 0] = np.where((P.x[:, 0] <= eps) & (P.v[:, 0] < 0), 0.0, P.v[:, 0])
        # (the walls' own velocity only matters at an inflow, where particles move inward)
        P.v[:, 0] = np.where((P.x[:, 0] >= W - eps) & (P.v[:, 0] > 0), 0.0, P.v[:, 0])
        P.v[:, 1] = np.where((P.x[:, 1] <= eps) & (P.v[:, 1] < 0), 0.0, P.v[:, 1])

    def _correct(self, phi_raw):
        """Fraction correction, Sec. 6.2 (Eqs. 18-20) on the cell grid."""
        p, h = self.p, self.h
        inside = phi_raw > p.phi_R
        if not inside.any():
            return phi_raw
        # (2) extend one cell into the walls, (3) morphological closing of radius h
        pad = np.pad(inside, 1, mode="edge")
        for side, sl in (("l", (0, slice(None))), ("r", (-1, slice(None))),
                         ("b", (slice(None), 0)), ("t", (slice(None), -1))):
            if side in p.open_sides:
                pad[sl] = False
        closed = ndimage.binary_closing(pad, structure=ndimage.generate_binary_structure(2, 1),
                                        border_value=0)[1:-1, 1:-1] | inside
        # signed distance in cells: deep cells by EDT, the boundary layer from the raw fraction
        d_in = ndimage.distance_transform_edt(np.pad(closed, 1, mode="edge"))[1:-1, 1:-1]
        Phi = -(d_in - 0.5) * h
        edge = closed & (d_in <= 1.0)
        Phi = np.where(edge, np.clip((p.phi_R - phi_raw) * h, -0.5 * h, 0.0), Phi)
        y = np.clip(p.phi_R - 0.5 - Phi / (0.5 * h), -1.0, 1.0)
        smooth = 0.5 * (1 + y + np.sin(np.pi * y) / np.pi)
        return np.where(closed, smooth, phi_raw)

    def _project(self, dt, phs_u, phs_v, Du, Dv, uts, uta, vts, vta):
        p, h, nx, ny = self.p, self.h, self.nx, self.ny
        rs, ra = p.rho_s, p.rho_a
        su = face_solve(np.maximum(phs_u * rs, EPS_M), np.maximum((1 - phs_u) * ra, EPS_M),
                        phs_u, 1 - phs_u, dt * Du, uts, uta)
        sv = face_solve(np.maximum(phs_v * rs, EPS_M), np.maximum((1 - phs_v) * ra, EPS_M),
                        phs_v, 1 - phs_v, dt * Dv, vts, vta)
        Fu = phs_u * su[0] + (1 - phs_u) * su[1]
        Fv = phs_v * sv[0] + (1 - phs_v) * sv[1]
        bu = su[4].copy()
        bv = sv[4].copy()
        o = p.open_sides
        H = ny * h
        yc = (np.arange(ny) + 0.5) * h
        hydro = lambda y: ra * p.gravity * (H + 0.5 * h - y)      # ambient p at a ghost centre
        ghost = {"l": hydro(yc), "r": hydro(yc), "b": np.full(nx, hydro(-0.5 * h)), "t": np.zeros(nx)}
        # walls: their own normal velocity (zero, or an inflow) for both phases, no pressure
        walls = {"l": (Fu, bu, (0,), self.wall_u[0]), "r": (Fu, bu, (-1,), self.wall_u[1]),
                 "b": (Fv, bv, (slice(None), 0), 0.0), "t": (Fv, bv, (slice(None), -1), 0.0)}
        for side, (F, B, sl, val) in walls.items():
            if side not in o:
                F[sl] = val
                B[sl] = 0.0
        div = (Fu[1:] - Fu[:-1] + Fv[:, 1:] - Fv[:, :-1]) / h
        cu = dt * bu / (h * h)
        cv = dt * bv / (h * h)
        idx = np.arange(nx * ny).reshape(nx, ny)
        diag = cu[1:] + cu[:-1] + cv[:, 1:] + cv[:, :-1]
        rhs = -div
        # open sides: known ghost pressure moves to the right-hand side
        if "l" in o:
            rhs[0] += cu[0] * ghost["l"]
        if "r" in o:
            rhs[-1] += cu[-1] * ghost["r"]
        if "b" in o:
            rhs[:, 0] += cv[:, 0] * ghost["b"]
        if "t" in o:
            rhs[:, -1] += cv[:, -1] * ghost["t"]
        rows = [idx.ravel()]
        cols = [idx.ravel()]
        vals = [diag.ravel()]
        for (a_, b_, c) in ((idx[:-1], idx[1:], cu[1:-1]), (idx[:, :-1], idx[:, 1:], cv[:, 1:-1])):
            rows += [a_.ravel(), b_.ravel()]
            cols += [b_.ravel(), a_.ravel()]
            vals += [-c.ravel(), -c.ravel()]
        A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(nx * ny, nx * ny))
        if not o:
            A = A + sp.csr_matrix(([1e-12 * diag.max()], ([0], [0])), shape=A.shape)
        pr = gridsolve.solve(A, rhs.ravel(), nx, ny).reshape(nx, ny)
        self.pressure = pr
        Gu = np.zeros((nx + 1, ny))
        Gu[1:-1] = (pr[1:] - pr[:-1]) / h
        Gv = np.zeros((nx, ny + 1))
        Gv[:, 1:-1] = (pr[:, 1:] - pr[:, :-1]) / h
        if "l" in o:
            Gu[0] = (pr[0] - ghost["l"]) / h
        if "r" in o:
            Gu[-1] = (ghost["r"] - pr[-1]) / h
        if "b" in o:
            Gv[:, 0] = (pr[:, 0] - ghost["b"]) / h
        if "t" in o:
            Gv[:, -1] = (ghost["t"] - pr[:, -1]) / h
        us = su[0] - dt * su[2] * Gu
        ua = su[1] - dt * su[3] * Gu
        vs = sv[0] - dt * sv[2] * Gv
        va = sv[1] - dt * sv[3] * Gv
        for side, (_, _, sl, val) in walls.items():
            if side not in o:
                for f in ((us, ua) if side in "lr" else (vs, va)):
                    f[sl] = val
        return us, ua, vs, va

    # ---- diagnostics
    def divergence(self):
        """Max |div(phi^s u^s + phi^a u^a)| over cells after the last step [1/s]."""
        phs_u, phs_v = cell_to_u(self.phi), cell_to_v(self.phi)
        Fu = phs_u * self.us + (1 - phs_u) * self.ua
        Fv = phs_v * self.vs + (1 - phs_v) * self.va
        return np.abs((Fu[1:] - Fu[:-1] + Fv[:, 1:] - Fv[:, :-1]) / self.h).max()

    def slip_at_particles(self):
        h, P = self.h, self.P
        uaq = bilinear(self.ua, P.x[:, 0], P.x[:, 1], h, (0.0, 0.5))
        vaq = bilinear(self.va, P.x[:, 0], P.x[:, 1], h, (0.5, 0.0))
        return np.stack([P.v[:, 0] - uaq, P.v[:, 1] - vaq], 1)


def nozzle(y0, width, speed, per_cell=2, r=None, t_on=(0.0, np.inf), seed=0):
    """An inflow through the left wall over [y0 - width/2, y0 + width/2]: the wall's faces
    there move at `speed` (both phases, so the mixture flux in is speed * width) and new
    submerged particles fill the volume that came in, at spacing h/per_cell. `speed` may be
    a function of time (a pulsing nozzle)."""
    rng = np.random.default_rng(seed)
    state = {"carry": 0.0}

    def emit(sim, dt):
        h = sim.h
        rows = ((np.arange(sim.ny) + 0.5) * h > y0 - width / 2) & ((np.arange(sim.ny) + 0.5) * h < y0 + width / 2)
        on = t_on[0] <= sim.t < t_on[1]
        U = speed(sim.t) if callable(speed) else speed
        sim.wall_u[0, rows] = U if on else 0.0
        if not on:
            return
        d = h / per_cell
        state["carry"] += U * dt
        cols = int(state["carry"] / d)
        if cols == 0:
            return
        state["carry"] -= cols * d
        lo = np.flatnonzero(rows)[0] * h
        ys = np.arange(lo + d / 2, lo + rows.sum() * h, d)
        xs = (np.arange(cols)[::-1] + 0.5) * d + state["carry"]
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        pts = np.stack([X.ravel(), Y.ravel()], 1) + rng.uniform(-0.05, 0.05, (X.size, 2)) * d
        V = d * d
        n0 = len(sim.P.V)
        sim.P.append(pts, np.broadcast_to(np.array([U, 0.0]), pts.shape), V,
                     np.sqrt(V / np.pi) if r is None else r)
        fresh = np.zeros(len(sim.P.V), bool)
        fresh[n0:] = True
        prev = getattr(sim, "_fresh", None)
        if prev is not None:
            fresh[:len(prev)] |= prev
        sim._fresh = fresh

    return emit
