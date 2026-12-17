"""Two-fluid multi-scale immiscible flow in 3D on the GPU (Wretborn, Stomakhin & Batty,
"A unified multi-scale method for simulating two-phase immiscible flows", ToG 45(6) 247,
SIGGRAPH Asia 2026), in PyTorch (CUDA when available, else CPU).

This is the 3D port of `stonelab.twofluid` (the 2D reference); see that module's docstring
for the method by paper section and for the deliberate deviations (virtual-mass sign,
optional Schiller-Naumann drag, fraction-weighted face radii). Differences here:

  * 3D: a particle's V is a volume and its default drag radius is its equivalent sphere,
    (3V / 4 pi)^(1/3); the GIMP box has side max(V^(1/3), h) and density min(1, V/h^3).
  * The pressure solve is PCG preconditioned by a geometric multigrid V-cycle (Galerkin
    coarsening with piecewise-constant transfers, symmetric red-black Gauss-Seidel), so
    it runs on the GPU; the 2D reference uses a direct sparse solve.
  * Fraction correction (Eqs. 18-20) uses the fact that, for any phi_R in [0, 1], a closed
    cell whose distance to the outside exceeds one cell (EDT >= sqrt 2) saturates to 1, so
    only the face-adjacent boundary layer needs the raw fraction; no EDT is computed.

Axes: x = 0, y = 1 (up, gravity along -y), z = 2. Faces of axis a live in an array with one
extra entry along a. Sides are named "x-", "x+", "y-", "y+", "z-", "z+"; `Params3D.open_sides`
lists the open ones (hydrostatic ambient ghost pressure, p = 0 above the top; particles that
cross them are removed); the rest are walls, whose normal face velocity is `wall[side]`
(zero, or an inflow through `nozzle`).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .twofluid import G, EPS_M, Params, drag_per_volume, face_solve, terminal_velocity  # noqa: F401

SIDES = ("x-", "x+", "y-", "y+", "z-", "z+")


@dataclass
class Params3D(Params):
    open_sides: str = "y+"     # tokens from SIDES, e.g. "y+x+" or "x-x+y-y+z-z+"
    rtol: float = 1e-6         # PCG relative residual
    max_iter: int = 200


def _sides(s):
    toks = re.findall(r"[xyz][+-]", s)
    return {t for t in toks}


def default_device():
    """$STONELAB_DEVICE if set (e.g. "cpu", "cuda:1"), else CUDA when available."""
    import os
    dev = os.environ.get("STONELAB_DEVICE")
    return torch.device(dev or ("cuda" if torch.cuda.is_available() else "cpu"))


# ---------------------------------------------------------------- particle <-> grid weights

def _axis_overlap(x, half, h, n, off, M, fold):
    k0 = torch.floor((x - half) / h - off + 0.5).long()
    ks = k0[:, None] + torch.arange(M, device=x.device)[None, :]
    lo = (ks.to(x.dtype) + off - 0.5) * h   # (int + python float would be float32)
    ov = (torch.minimum((x + half)[:, None], lo + h) - torch.maximum((x - half)[:, None], lo)).clamp_min(0.0)
    if fold:  # mirror across the walls: the reflected particles of Eqs. 16-17
        ks = torch.where(ks < 0, -1 - ks, ks)
        ks = torch.where(ks >= n, 2 * n - 1 - ks, ks)
    else:
        ov = torch.where((ks < 0) | (ks >= n), torch.zeros_like(ov), ov)
    return ks.clamp(0, n - 1), ov


def weights(x, V, h, shape, off, fold):
    """GIMP weights of the clamped box (Eq. 10) against N0 (Eq. 11): flat indices and
    weights, (N, M^3); they sum to 1 for an unclipped particle, and sum_i w V = V."""
    L = torch.clamp_min(V ** (1.0 / 3.0), h)
    c = torch.clamp_max(V / h ** 3, 1.0)
    M = int(math.ceil(float(L.max()) / h * (1 - 1e-9))) + 1 if len(L) else 1
    o = [_axis_overlap(x[:, a], L / 2, h, shape[a], off[a], M, fold) for a in range(3)]
    (ix, ox), (iy, oy), (iz, oz) = o
    n = len(x)
    idx = ((ix[:, :, None, None] * shape[1] + iy[:, None, :, None]) * shape[2]
           + iz[:, None, None, :]).reshape(n, -1)
    w = ((c / V)[:, None, None, None] * ox[:, :, None, None] * oy[:, None, :, None]
         * oz[:, None, None, :]).reshape(n, -1)
    return idx, w


def splat(idx, w, val, size):
    out = torch.zeros(size, dtype=w.dtype, device=w.device)
    return out.index_add_(0, idx.reshape(-1), (w * val[:, None]).reshape(-1))


def gather(idx, w, grid):
    return (grid.reshape(-1)[idx] * w).sum(1)


# ---------------------------------------------------------------- grid helpers

def c2f(c, a):
    """Cell -> faces of axis a (interior average; boundary faces copy their cell)."""
    n = c.shape[a]
    shp = list(c.shape)
    shp[a] = n + 1
    f = c.new_empty(shp)
    f.narrow(a, 1, n - 1).copy_(0.5 * (c.narrow(a, 0, n - 1) + c.narrow(a, 1, n - 1)))
    f.narrow(a, 0, 1).copy_(c.narrow(a, 0, 1))
    f.narrow(a, n, 1).copy_(c.narrow(a, n - 1, 1))
    return f


def f2c(f, a):
    n = f.shape[a] - 1
    return 0.5 * (f.narrow(a, 0, n) + f.narrow(a, 1, n))


def c2f_w(c, w, a):
    """Cell -> face average weighted by w (the submerged fraction): a face between a
    submerged cell and an empty one takes the submerged cell's value."""
    W = c2f(w, a)
    tiny = torch.finfo(c.dtype).tiny
    return torch.where(W > 0, c2f(c * w, a) / W.clamp_min(tiny), c2f(c, a))


def sample(f, X, h, off):
    """Trilinear sample of a grid field (node (i,j,k) at ((i,j,k)+off) h) at points (..., 3),
    clamped to the grid (grid_sample, border padding)."""
    lead = X.shape[:-1]
    g = []
    for a in (2, 1, 0):   # grid_sample's last coordinate is (W, H, D) = our (2, 1, 0)
        n = f.shape[a]
        g.append(((X[..., a].reshape(-1) / h - off[a]) / max(n - 1, 1)) * 2 - 1)
    grid = torch.stack(g, -1).reshape(1, 1, 1, -1, 3)
    out = F.grid_sample(f[None, None], grid, mode="bilinear", padding_mode="border", align_corners=True)
    return out.reshape(lead)


def sample_gather(f, X, h, off):
    """Reference trilinear sample (explicit gathers), kept to test `sample` against."""
    shape = f.shape
    i0, fr, i1 = [], [], []
    for a in range(3):
        n = shape[a]
        g = (X[:, a] / h - off[a]).clamp(0, n - 1)
        lo = torch.clamp(g.floor().long(), max=max(n - 2, 0))
        i0.append(lo)
        fr.append(g - lo)
        i1.append(torch.clamp(lo + 1, max=n - 1))
    ff = f.reshape(-1)
    out = 0.0
    for cx in (0, 1):
        ix, wx = (i1[0], fr[0]) if cx else (i0[0], 1 - fr[0])
        for cy in (0, 1):
            iy, wy = (i1[1], fr[1]) if cy else (i0[1], 1 - fr[1])
            for cz in (0, 1):
                iz, wz = (i1[2], fr[2]) if cz else (i0[2], 1 - fr[2])
                out = out + wx * wy * wz * ff[(ix * shape[1] + iy) * shape[2] + iz]
    return out


def face_points(shape_cells, a, h, device, dtype):
    """Positions (N, 3) of the faces of axis a, in array order."""
    n = list(shape_cells)
    n[a] += 1
    axes = []
    for b in range(3):
        off = 0.0 if b == a else 0.5
        axes.append((torch.arange(n[b], device=device, dtype=dtype) + off) * h)
    X, Y, Z = torch.meshgrid(*axes, indexing="ij")
    return torch.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], 1), tuple(n)


def face_off(a):
    return tuple(0.0 if b == a else 0.5 for b in range(3))


def extrapolate(f, valid, passes):
    """Fill invalid entries from the mean of valid 6-neighbours, `passes` layers deep."""
    f, valid = f.clone(), valid.clone()
    for _ in range(passes):
        s = torch.zeros_like(f)
        n = torch.zeros_like(f)
        vf = torch.where(valid, f, torch.zeros_like(f))
        vv = valid.to(f.dtype)
        for a in range(3):
            m = f.shape[a] - 1
            if m <= 0:
                continue
            s.narrow(a, 1, m).add_(vf.narrow(a, 0, m))
            n.narrow(a, 1, m).add_(vv.narrow(a, 0, m))
            s.narrow(a, 0, m).add_(vf.narrow(a, 1, m))
            n.narrow(a, 0, m).add_(vv.narrow(a, 1, m))
        grow = (~valid) & (n > 0)
        if not bool(grow.any()):
            break
        f = torch.where(grow, s / n.clamp_min(1.0), f)
        valid = valid | grow
    return f, valid


def _shift(t, a, d, fill):
    """out[i] = t[i + d] along axis a (d = +-1), `fill` outside."""
    out = torch.full_like(t, fill)
    n = t.shape[a]
    if d > 0:
        out.narrow(a, 0, n - 1).copy_(t.narrow(a, 1, n - 1))
    else:
        out.narrow(a, 1, n - 1).copy_(t.narrow(a, 0, n - 1))
    return out


# ---------------------------------------------------------------- pressure: MG-preconditioned CG

class Poisson:
    """SPD 7-point operator  (A p)_i = sum_faces c_f (p_i - p_j), with c on every face of
    the cell grid (boundary faces: 0 for a wall, c for a Dirichlet ghost at value 0 -- the
    ghost values go on the right-hand side). Solved by PCG with a multigrid V-cycle."""

    DENSE_MAX = 1500

    def __init__(self, c, reg=0.0):
        self.levels = []
        self.reg = reg
        lv = self._level(c, reg)
        self.levels.append(lv)
        while True:
            s = lv["shape"]
            if any(n % 2 for n in s) or min(s) < 2 or s[0] * s[1] * s[2] <= self.DENSE_MAX:
                break
            c = [self._coarsen(lv["c"][a], a) for a in range(3)]
            reg = reg * 8
            lv = self._level(c, reg)
            self.levels.append(lv)
        self._dense(self.levels[-1])

    @staticmethod
    def _level(c, reg):
        shape = tuple(c[0].shape[0] - 1 for _ in range(1)) + tuple(c[0].shape[1:])
        D = torch.full(shape, reg, dtype=c[0].dtype, device=c[0].device)
        for a in range(3):
            n = shape[a]
            D = D + c[a].narrow(a, 0, n) + c[a].narrow(a, 1, n)
        I, J, K = torch.meshgrid(*[torch.arange(n, device=D.device) for n in shape], indexing="ij")
        red = ((I + J + K) % 2) == 0
        return {"c": c, "D": D, "shape": shape, "red": red,
                "Dinv": torch.where(D > 0, 1.0 / D.clamp_min(torch.finfo(D.dtype).tiny), torch.zeros_like(D))}

    @staticmethod
    def _coarsen(c, a):
        sl = [slice(None)] * 3
        sl[a] = slice(None, None, 2)
        c = c[tuple(sl)]
        for b in range(3):
            if b != a:
                c = c.unflatten(b, (c.shape[b] // 2, 2)).sum(b + 1)
        return c

    @staticmethod
    def _nb(lv, p):
        out = torch.zeros_like(p)
        for a in range(3):
            d = a - 3
            n = p.shape[d]
            if n < 2:
                continue
            ci = lv["c"][a].narrow(a, 1, n - 1)
            out.narrow(d, 0, n - 1).add_(ci * p.narrow(d, 1, n - 1))
            out.narrow(d, 1, n - 1).add_(ci * p.narrow(d, 0, n - 1))
        return out

    def apply(self, p, lv=None):
        lv = lv or self.levels[0]
        return lv["D"] * p - self._nb(lv, p)

    def _dense(self, lv):
        s = lv["shape"]
        n = s[0] * s[1] * s[2]
        if n > self.DENSE_MAX:
            lv["chol"] = None
            return
        E = torch.eye(n, dtype=torch.float64, device=lv["D"].device).reshape(n, *s)
        lv64 = {"c": [c.double() for c in lv["c"]], "D": lv["D"].double()}
        A = (lv64["D"] * E - self._nb(lv64, E)).reshape(n, n)
        jitter = 0.0
        scale = float(A.diagonal().abs().max()) or 1.0
        for _ in range(8):
            L, info = torch.linalg.cholesky_ex(A + jitter * torch.eye(n, dtype=A.dtype, device=A.device))
            if int(info) == 0:
                break
            jitter = max(jitter * 100, 1e-12 * scale)
        lv["chol"] = L

    def _smooth(self, lv, p, b, sweeps, order):
        for _ in range(sweeps):
            for col in order:
                m = lv["red"] if col == 0 else ~lv["red"]
                upd = (b + self._nb(lv, p)) * lv["Dinv"]
                p = torch.where(m, upd, p)
        return p

    def _vcycle(self, k, b):
        lv = self.levels[k]
        if k == len(self.levels) - 1:
            if lv["chol"] is not None:
                x = torch.cholesky_solve(b.reshape(-1, 1).double(), lv["chol"])
                return x.reshape(b.shape).to(b.dtype)
            return self._smooth(lv, torch.zeros_like(b), b, 40, (0, 1))
        p = self._smooth(lv, torch.zeros_like(b), b, 2, (0, 1))
        r = b - self.apply(p, lv)
        rc = r
        for a in range(3):
            rc = rc.unflatten(a, (rc.shape[a] // 2, 2)).sum(a + 1)
        ec = self._vcycle(k + 1, rc)
        for a in range(3):
            ec = ec.repeat_interleave(2, dim=a)
        p = p + ec
        return self._smooth(lv, p, b, 2, (1, 0))

    def solve(self, b, x0=None, rtol=1e-6, maxit=200):
        x = torch.zeros_like(b) if x0 is None else x0.clone()
        r = b - self.apply(x)
        bn = float(torch.linalg.vector_norm(b))
        self.iters = 0
        if bn == 0.0:
            return x
        z = self._vcycle(0, r)
        d = z.clone()
        rz = torch.sum(r * z)
        for k in range(maxit):
            if float(torch.linalg.vector_norm(r)) <= rtol * bn:
                break
            Ad = self.apply(d)
            alpha = rz / torch.sum(d * Ad)
            x = x + alpha * d
            r = r - alpha * Ad
            z = self._vcycle(0, r)
            rz_new = torch.sum(r * z)
            d = z + (rz_new / rz) * d
            rz = rz_new
            self.iters = k + 1
        return x


# ---------------------------------------------------------------- the simulator

@dataclass
class Particles3D:
    x: torch.Tensor   # (N, 3) position [m]
    v: torch.Tensor   # (N, 3) velocity [m/s]
    V: torch.Tensor   # (N,) volume [m^3]
    r: torch.Tensor   # (N,) drag radius of the droplet it stands for [m]

    @staticmethod
    def empty(device, dtype):
        z = lambda *s: torch.zeros(*s, device=device, dtype=dtype)
        return Particles3D(z(0, 3), z(0, 3), z(0), z(0))

    def append(self, x, v, V, r):
        n = len(x)
        dev, dt = self.x.device, self.x.dtype
        t = lambda a, s: torch.as_tensor(a, device=dev, dtype=dt).expand(s)
        self.x = torch.cat([self.x, t(x, (n, 3))])
        self.v = torch.cat([self.v, t(v, (n, 3))])
        self.V = torch.cat([self.V, t(V, (n,))])
        self.r = torch.cat([self.r, t(r, (n,))])

    def keep(self, m):
        self.x, self.v, self.V, self.r = self.x[m], self.v[m], self.V[m], self.r[m]

    def __len__(self):
        return len(self.V)


def sphere_radius(V):
    return (3.0 * V / (4.0 * math.pi)) ** (1.0 / 3.0)


@dataclass
class TwoFluid3D:
    nx: int
    ny: int
    nz: int
    h: float
    p: Params3D = field(default_factory=Params3D)
    device: torch.device = None
    dtype: torch.dtype = torch.float32

    def __post_init__(self):
        self.device = torch.device(self.device) if self.device is not None else default_device()
        self.shape = (self.nx, self.ny, self.nz)
        self.open = _sides(self.p.open_sides)
        z = lambda s: torch.zeros(s, device=self.device, dtype=self.dtype)
        self.P = Particles3D.empty(self.device, self.dtype)
        self.ua = [z(self._fshape(a)) for a in range(3)]   # ambient face velocity
        self.us = [z(self._fshape(a)) for a in range(3)]   # last submerged face velocity
        self.wall = {s: 0.0 for s in SIDES}                # wall normal velocity (scalar or plane)
        self.pressure = z(self.shape)
        self.phi = z(self.shape)
        self.phi_raw = z(self.shape)
        self.t = 0.0
        self.emitters = []
        self._fresh = None
        self.dispersed = torch.zeros(0, dtype=torch.bool, device=self.device)
        self.phi_at_p = z(0)
        self.iters = 0

    def _fshape(self, a):
        s = list(self.shape)
        s[a] += 1
        return tuple(s)

    def _t(self, a):
        return torch.as_tensor(a, device=self.device, dtype=self.dtype)

    # ---- seeding
    def fill_box(self, lo, hi, per_cell=2, r=None, v=(0.0, 0.0, 0.0), jitter=0.0, seed=0):
        d = self.h / per_cell
        axes = [torch.arange(lo[a] + d / 2, hi[a] - 1e-12, d, device=self.device, dtype=self.dtype) for a in range(3)]
        X, Y, Z = torch.meshgrid(*axes, indexing="ij")
        pts = torch.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], 1)
        if jitter:
            g = torch.Generator(device=self.device).manual_seed(seed)
            pts = pts + (torch.rand(pts.shape, generator=g, device=self.device, dtype=self.dtype) * 2 - 1) * jitter * d
        V = d ** 3
        self.P.append(pts, self._t(v), V, sphere_radius(V) if r is None else r)

    # ---- diagnostics
    def ambient_speed(self):
        return max(float(u.abs().max()) for u in self.ua)

    def divergence(self):
        """Max |div(phi^s u^s + phi^a u^a)| over cells after the last step [1/s]."""
        div = 0.0
        for a in range(3):
            phs = c2f(self.phi, a)
            Fa = phs * self.us[a] + (1 - phs) * self.ua[a]
            div = div + (Fa.narrow(a, 1, self.shape[a]) - Fa.narrow(a, 0, self.shape[a])) / self.h
        return float(div.abs().max())

    def slip_at_particles(self):
        P = self.P
        ua = torch.stack([sample(self.ua[a], P.x, self.h, face_off(a)) for a in range(3)], 1)
        return P.v - ua

    # ---- one step
    def step(self, dt=None):
        p, h, S = self.p, self.h, self.shape
        if dt is None:
            vmax = max(float(self.P.v.abs().max()) if len(self.P) else 0.0, self.ambient_speed(), 1e-6)
            dt = min(p.dt_max, p.cfl * h / vmax)
        for e in self.emitters:
            e(self, dt)
        self._advect(dt)
        P = self.P
        if len(P) == 0:
            self.t += dt
            return dt
        ncell = S[0] * S[1] * S[2]
        h3 = h ** 3

        # rasterize (Sec. 6.1)
        ci, cw = weights(P.x, P.V, h, S, (0.5, 0.5, 0.5), fold=True)
        phi_raw = (splat(ci, cw, P.V, ncell) / h3).reshape(S)
        fw, mass, us = [], [], []
        for a in range(3):
            fs = self._fshape(a)
            idx, w = weights(P.x, P.V, h, fs, face_off(a), fold=False)
            nf = fs[0] * fs[1] * fs[2]
            m = splat(idx, w, P.V, nf).reshape(fs)
            u = splat(idx, w, P.V * P.v[:, a], nf).reshape(fs) / m.clamp_min(torch.finfo(self.dtype).tiny)
            fw.append((idx, w))
            mass.append(m)
            us.append(u)

        phi = self._correct(phi_raw) if p.correct_fraction else phi_raw.clamp_max(1.0)
        phs = [c2f(phi, a) for a in range(3)]
        pha = [1 - f for f in phs]
        for a in range(3):  # extrapolate u^s into faces with fraction but no particle weight
            u, ok = extrapolate(us[a], mass[a] > 0, 3)
            us[a] = torch.where(ok, u, self.ua[a])

        # dispersed classification and effective radius (Eqs. 25-28)
        phq = gather(ci, cw, phi)
        disp = phq < p.phi_UR
        num = splat(ci[disp], cw[disp], P.r[disp], ncell).reshape(S)
        den = splat(ci[disp], cw[disp], torch.ones_like(P.r[disp]), ncell).reshape(S)
        rUR = num / den.clamp_min(torch.finfo(self.dtype).tiny)
        alpha = torch.where(den > 0, (phi / p.phi_UR).clamp_max(1.0), torch.ones_like(phi))
        rho_mix = phi * p.rho_s + (1 - phi) * p.rho_a
        rR = torch.sqrt(9 * p.gamma_dt * dt * p.mu_a / (2 * rho_mix))
        r_cell = alpha * rR + (1 - alpha) * p.psi_r * rUR

        # slip at faces from the pre-force velocities, and the closure (Eqs. 29, 30, 33)
        du = [self.ua[a] - us[a] for a in range(3)]
        duc = [f2c(du[a], a) for a in range(3)]
        Dtot = []
        for a in range(3):
            slip2 = du[a] ** 2
            for b in range(3):
                if b != a:
                    slip2 = slip2 + c2f(duc[b], a) ** 2
            slip = torch.sqrt(slip2)
            r_f = c2f_w(r_cell, phi, a)
            a_f = c2f_w(alpha, phi, a)
            rho_f = c2f(rho_mix, a)
            pp = phs[a] * pha[a]
            DL = pp * 9 * p.mu_a / (2 * r_f * r_f)
            if p.drag == "paper":
                DNL = p.psi_NL * (1 - a_f) * pp * 3 * rho_f * slip / (8 * r_f)
            else:
                Re = 2 * r_f * p.rho_a * slip / p.mu_a
                DNL = (1 - a_f) * pp * 9 * p.mu_a / (2 * r_f * r_f) * 0.15 * Re ** 0.687
            DVM = pp * p.rho_a * p.psi_VM / dt
            Dtot.append(DL + DNL + DVM)

        # explicit forces (Eqs. 43-44): gravity and the explicit half of virtual mass
        uts, uta = [], []
        for a in range(3):
            ts = us[a] - pha[a] * p.rho_a * p.psi_VM / p.rho_s * du[a]
            ta = self.ua[a] + phs[a] * p.psi_VM * du[a]
            if a == 1:
                ts = ts - dt * p.gravity
                ta = ta - dt * p.gravity
            uts.append(ts)
            uta.append(ta)

        us_new, ua_new = self._project(dt, phs, Dtot, uts, uta)

        # FLIP (Eq. 45)
        for a in range(3):
            idx, w = fw[a]
            dvp = gather(idx, w, us_new[a] - us[a])
            pic = gather(idx, w, us_new[a])
            P.v[:, a] = p.flip * (P.v[:, a] + dvp) + (1 - p.flip) * pic

        # ambient velocity where there is no ambient: the submerged one (Sec. 6.4)
        self.ua = [torch.where(pha[a] > 1e-9, ua_new[a], us_new[a]) for a in range(3)]
        self.us = us_new
        self.phi_raw, self.phi = phi_raw, phi
        self.dispersed, self.phi_at_p = disp, phq
        self.t += dt
        return dt

    # ---- pieces
    def _wall_faces(self, f, a, val):
        for hi in (0, 1):
            s = "xyz"[a] + ("+" if hi else "-")
            if s not in self.open:
                v = self.wall[s] if val is None else val
                f.narrow(a, self.shape[a] if hi else 0, 1).copy_(
                    torch.as_tensor(v, device=self.device, dtype=self.dtype).expand_as(f.narrow(a, 0, 1)))
        return f

    def _advect(self, dt):
        h, S = self.h, self.shape
        new = []
        for a in range(3):  # ambient: semi-Lagrangian on its own velocity
            X, fs = face_points(S, a, h, self.device, self.dtype)
            # velocity at the faces of a: own component, the others averaged from their 4
            # surrounding faces (what trilinear sampling gives there, without the gathers)
            vel = torch.stack([self.ua[b] if b == a else c2f(f2c(self.ua[b], b), a) for b in range(3)], -1)
            new.append(sample(self.ua[a], X - dt * vel.reshape(-1, 3), h, face_off(a)).reshape(fs))
        self.ua = [self._wall_faces(new[a], a, None) for a in range(3)]

        P = self.P
        if len(P) == 0:
            return
        def pvel(x):
            return torch.stack([sample(self.us[a], x, h, face_off(a)) for a in range(3)], 1)
        if any(bool(u.any()) for u in self.us):
            k1 = pvel(P.x)
            k2 = pvel(P.x + dt * k1)
            vg = 0.5 * (k1 + k2)
            if self._fresh is not None and bool(self._fresh.any()):
                vg[self._fresh] = P.v[self._fresh]
            P.x = P.x + dt * vg
        else:
            P.x = P.x + dt * P.v
        self._fresh = None
        ext = [n * h for n in S]
        out = torch.zeros(len(P), dtype=torch.bool, device=self.device)
        for a in range(3):
            if "xyz"[a] + "-" in self.open:
                out |= P.x[:, a] < 0
            if "xyz"[a] + "+" in self.open:
                out |= P.x[:, a] > ext[a]
        if bool(out.any()):
            P.keep(~out)
        eps = 1e-6 * h
        for a in range(3):
            P.x[:, a] = P.x[:, a].clamp(eps, ext[a] - eps)
            at_lo = (P.x[:, a] <= eps) & (P.v[:, a] < 0)
            at_hi = (P.x[:, a] >= ext[a] - eps) & (P.v[:, a] > 0)
            P.v[:, a] = torch.where(at_lo | at_hi, torch.zeros_like(P.v[:, a]), P.v[:, a])

    def _correct(self, phi_raw):
        """Fraction correction, Sec. 6.2 (Eqs. 18-20) on the cell grid."""
        p, h = self.p, self.h
        inside = phi_raw > p.phi_R
        if not bool(inside.any()):
            return phi_raw
        pad = F.pad(inside[None, None].to(self.dtype), (1, 1, 1, 1, 1, 1), mode="replicate")[0, 0] > 0.5
        for s in self.open:  # (2) extend into the walls, not through open sides
            a = "xyz".index(s[0])
            pad.narrow(a, pad.shape[a] - 1 if s[1] == "+" else 0, 1).fill_(False)
        dil = pad.clone()
        for a in range(3):
            dil |= _shift(pad, a, 1, False) | _shift(pad, a, -1, False)
        ero = dil.clone()
        for a in range(3):
            ero &= _shift(dil, a, 1, False) & _shift(dil, a, -1, False)
        closed = ero[1:-1, 1:-1, 1:-1] | inside
        cp = F.pad(closed[None, None].to(self.dtype), (1, 1, 1, 1, 1, 1), mode="replicate")[0, 0] > 0.5
        deep = cp.clone()
        for a in range(3):
            deep &= _shift(cp, a, 1, False) & _shift(cp, a, -1, False)
        edge = closed & ~deep[1:-1, 1:-1, 1:-1]
        Phi = ((p.phi_R - phi_raw) * h).clamp(-0.5 * h, 0.0)
        y = (p.phi_R - 0.5 - Phi / (0.5 * h)).clamp(-1.0, 1.0)
        smooth = 0.5 * (1 + y + torch.sin(math.pi * y) / math.pi)
        return torch.where(closed, torch.where(edge, smooth, torch.ones_like(phi_raw)), phi_raw)

    def _ghost(self, s):
        """Ambient hydrostatic pressure one cell outside side s, broadcastable to that side's
        cell plane (p = 0 above the top)."""
        p, h = self.p, self.h
        H = self.ny * h
        if s == "y+":
            return 0.0
        if s == "y-":
            return p.rho_a * p.gravity * (H + h)
        yc = (torch.arange(self.ny, device=self.device, dtype=self.dtype) + 0.5) * h
        return (p.rho_a * p.gravity * (H + 0.5 * h - yc))[None, :, None]

    def _project(self, dt, phs, Dtot, uts, uta):
        p, h, S = self.p, self.h, self.shape
        rs, ra = p.rho_s, p.rho_a
        sol, Fl, beta = [], [], []
        for a in range(3):
            ph = phs[a]
            s = face_solve((ph * rs).clamp_min(EPS_M), ((1 - ph) * ra).clamp_min(EPS_M),
                           ph, 1 - ph, dt * Dtot[a], uts[a], uta[a])
            sol.append(s)
            Fl.append(ph * s[0] + (1 - ph) * s[1])
            beta.append(s[4].clone())
        for a in range(3):  # walls: their own normal velocity, no pressure coupling
            self._wall_faces(Fl[a], a, None)
            self._wall_faces(beta[a], a, 0.0)
        div = 0.0
        for a in range(3):
            div = div + (Fl[a].narrow(a, 1, S[a]) - Fl[a].narrow(a, 0, S[a])) / h
        c = [dt * b / (h * h) for b in beta]
        rhs = -div
        for s in self.open:
            a = "xyz".index(s[0])
            hi = s[1] == "+"
            rhs.narrow(a, S[a] - 1 if hi else 0, 1).add_(c[a].narrow(a, S[a] if hi else 0, 1) * self._ghost(s))
        reg = 0.0 if self.open else 1e-10 * float(max(float(cc.max()) for cc in c))
        solver = Poisson(c, reg)
        pr = solver.solve(rhs, self.pressure, p.rtol, p.max_iter)
        self.iters = solver.iters
        self.pressure = pr
        us, ua = [], []
        for a in range(3):
            n = S[a]
            Gp = torch.zeros(self._fshape(a), device=self.device, dtype=self.dtype)
            Gp.narrow(a, 1, n - 1).copy_((pr.narrow(a, 1, n - 1) - pr.narrow(a, 0, n - 1)) / h)
            ax = "xyz"[a]
            if ax + "-" in self.open:
                Gp.narrow(a, 0, 1).copy_(((pr.narrow(a, 0, 1) - self._ghost(ax + "-")) / h).expand_as(Gp.narrow(a, 0, 1)))
            if ax + "+" in self.open:
                Gp.narrow(a, n, 1).copy_(((self._ghost(ax + "+") - pr.narrow(a, n - 1, 1)) / h).expand_as(Gp.narrow(a, 0, 1)))
            s = sol[a]
            us.append(self._wall_faces(s[0] - dt * s[2] * Gp, a, None))
            ua.append(self._wall_faces(s[1] - dt * s[3] * Gp, a, None))
        return us, ua


def nozzle(center, radius, speed, per_cell=2, r=None, t_on=(0.0, math.inf), seed=0):
    """A round inflow through the x- wall, centred at (y, z) = center: the wall faces whose
    centres lie inside the disc move at `speed` (both phases) and new submerged particles
    fill the volume that came in, at spacing h/per_cell. `speed` may be a function of t."""
    state = {"carry": 0.0, "gen": None}

    def emit(sim, dt):
        h, dev, dty = sim.h, sim.device, sim.dtype
        yc = (torch.arange(sim.ny, device=dev, dtype=dty) + 0.5) * h
        zc = (torch.arange(sim.nz, device=dev, dtype=dty) + 0.5) * h
        Y, Z = torch.meshgrid(yc, zc, indexing="ij")
        disc = (Y - center[0]) ** 2 + (Z - center[1]) ** 2 < radius ** 2
        on = t_on[0] <= sim.t < t_on[1]
        U = float(speed(sim.t)) if callable(speed) else float(speed)
        w = torch.zeros((1, sim.ny, sim.nz), device=dev, dtype=dty)
        if on:
            w[0][disc] = U
        sim.wall["x-"] = w
        if not on or U <= 0:
            return
        if state["gen"] is None:
            state["gen"] = torch.Generator(device=dev).manual_seed(seed)
        d = h / per_cell
        state["carry"] += U * dt
        cols = int(state["carry"] / d)
        if cols == 0:
            return
        state["carry"] -= cols * d
        sub = (torch.arange(per_cell, device=dev, dtype=dty) + 0.5) * d - 0.5 * h
        jj, kk = torch.nonzero(disc, as_tuple=True)
        cy = (yc[jj][:, None, None] + sub[None, :, None] + 0 * sub[None, None, :]).reshape(-1)
        cz = (zc[kk][:, None, None] + 0 * sub[None, :, None] + sub[None, None, :]).reshape(-1)
        xs = (torch.arange(cols, device=dev, dtype=dty).flip(0) + 0.5) * d + state["carry"]
        n = len(cy)
        pts = torch.stack([xs[:, None].expand(cols, n).reshape(-1),
                           cy[None].expand(cols, n).reshape(-1),
                           cz[None].expand(cols, n).reshape(-1)], 1)
        pts = pts + (torch.rand(pts.shape, generator=state["gen"], device=dev, dtype=dty) - 0.5) * 0.1 * d
        V = d ** 3
        n0 = len(sim.P)
        sim.P.append(pts, torch.tensor([U, 0.0, 0.0], device=dev, dtype=dty), V,
                     sphere_radius(V) if r is None else r)
        fresh = torch.zeros(len(sim.P), dtype=torch.bool, device=dev)
        fresh[n0:] = True
        if sim._fresh is not None:
            fresh[:len(sim._fresh)] |= sim._fresh
        sim._fresh = fresh

    return emit
