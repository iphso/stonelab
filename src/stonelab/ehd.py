"""Axisymmetric electrohydrodynamics: electrostatics with space charge,
unipolar corona ion transport, and (see `ChargedParcels`) charged droplets.

Scope: the r-z plane of a body of revolution -- coaxial wires, disc
emitters on a tube axis, nozzles on axis. Exactly the geometry of a corona
mist collector or an electrostatic precipitator tube, and nothing in it is
specific to water.

Equations (SI, steady state):

  Poisson      -div(eps0 grad phi) = rho_ion + rho_particles
  Ion drift    div(rho_ion * w) = -k_loss * rho_ion,   w = s * mu * E + u_gas
               (s = sign of the ion charge; ions move AWAY from an emitter of
               either polarity. k_loss is the ion sink from particle charging.)
  Kaptsov      on every emitting surface element where the space-charge-free
               field exceeds the onset field E_on, the injected ion density is
               whatever holds the surface field at exactly E_on. E_on is Peek's
               law for the emitter's real curvature radius.

Numerics: cell-centered finite volume on a tensor-product, geometrically
graded grid (fine where the field is singular, coarse elsewhere -- the
emitter edge radius can be 1e-3 of the tube radius). Conductors are
signed-distance shapes, imposed by Shortley-Weller boundary fractions: a
cell next to a conductor sees the conductor's potential at the TRUE
boundary crossing (fraction theta of the link length), not at the
neighbouring cell center. That gives a second-order Dirichlet boundary on a
curved electrode without a body-fitted mesh, so the rounded edge of a disc
-- which is what sets corona onset -- is resolved instead of stair-cased.
Ion transport is first-order upwind (the drift velocity, ~100 m/s, beats
gas velocity and diffusion by orders of magnitude); its error is first
order in the COARSE spacing where density falls off as 1/r (coaxial
current +1.7% at 2 mm cells, +0.1% at 0.5 mm), not in the emitter spacing.
The Poisson matrix never changes and is LU-factored once; ion transport is re-assembled and
solved each Picard iteration.

Validated against two exact solutions (tests/test_ehd.py): Laplace in a
coaxial geometry, and the full Kaptsov space-charge coaxial corona (field
profile and I-V). Requires scipy (the optional `ehd` extra) -- the one module
in this package that does, because both linear systems are badly
conditioned (graded grid) and the ion system is non-symmetric.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from . import gridsolve, runstore

EPS0 = 8.8541878128e-12
E_CHARGE = 1.602176634e-19
K_BOLTZMANN = 1.380649e-23


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------

def graded_faces(lo: float, hi: float, fine_points, h_fine: float, h_coarse: float,
                 growth: float = 1.15, pins=()) -> np.ndarray:
    """1D face coordinates on [lo, hi] with spacing h_fine at each of
    `fine_points`, growing geometrically (ratio `growth`) away from them up
    to h_coarse. Built by marching with the local target spacing.
    `pins`: points that must be faces exactly (e.g. an emitter's apex, so its
    surface field does not jump with where the faces happen to fall); the
    interval is graded piecewise between them, with every pin also a fine point."""
    pins = sorted(p for p in np.atleast_1d(pins) if lo < p < hi)
    if pins:
        fine = list(np.atleast_1d(fine_points)) + pins
        cuts = [lo, *pins, hi]
        parts = [graded_faces(a, b, [p for p in fine if a <= p <= b], h_fine, h_coarse, growth)
                 for a, b in zip(cuts[:-1], cuts[1:])]
        return np.concatenate([parts[0]] + [q[1:] for q in parts[1:]])
    pts = np.asarray(sorted(p for p in np.atleast_1d(fine_points) if lo <= p <= hi), dtype=float)

    def target(x):
        if len(pts) == 0:
            return h_coarse
        d = np.min(np.abs(pts - x))
        # spacing after n geometric steps covers h_fine * (g^n - 1)/(g - 1) of distance
        h = h_fine + (growth - 1.0) * d
        return min(h, h_coarse)

    faces = [lo]
    x = lo
    while x < hi:
        h = target(x)
        # look ahead so a fine point is not stepped over
        h = min(h, target(x + h))
        x = min(x + h, hi)
        faces.append(x)
    faces = np.array(faces)
    if len(faces) > 2 and faces[-1] - faces[-2] < 0.3 * (faces[-2] - faces[-3]):
        faces = np.delete(faces, -2)
    return faces


@dataclass
class AxiGrid:
    """Cell-centered axisymmetric grid. Arrays are (nr, nz)-indexed."""

    r_faces: np.ndarray
    z_faces: np.ndarray
    periodic_z: bool = False   # one period of a repeating stack (e.g. one disc per spacing)

    def __post_init__(self):
        self.r_faces = np.asarray(self.r_faces, float)
        self.z_faces = np.asarray(self.z_faces, float)
        self.rc = 0.5 * (self.r_faces[1:] + self.r_faces[:-1])
        self.zc = 0.5 * (self.z_faces[1:] + self.z_faces[:-1])
        self.dr = np.diff(self.r_faces)
        self.dz = np.diff(self.z_faces)
        self.nr, self.nz = len(self.rc), len(self.zc)
        self.R, self.Z = np.meshgrid(self.rc, self.zc, indexing="ij")
        # 2*pi*integral r dr over each ring, times dz
        ring = np.pi * (self.r_faces[1:] ** 2 - self.r_faces[:-1] ** 2)
        self.volume = ring[:, None] * self.dz[None, :]
        self.ring_area = ring  # area of an axial (constant-z) face, per radial index
        self.n = self.nr * self.nz

    def idx(self, i, j):
        return i * self.nz + j


# ---------------------------------------------------------------------------
# Conductors (signed distance: < 0 inside)
# ---------------------------------------------------------------------------

@dataclass
class Conductor:
    """A body of revolution held at `potential`. `sdf(r, z)` is a signed
    distance (negative inside). `emits` marks a corona emitter, with
    `onset_field` its Peek onset field (V/m) for its real curvature."""

    name: str
    sdf: Callable[[np.ndarray, np.ndarray], np.ndarray]
    potential: float
    emits: bool = False
    onset_field: float = np.inf


def rod_sdf(radius: float):
    def sdf(r, z):
        return r - radius

    sdf.kernel = ("rod", radius)      # how compiled kernels (wck) evaluate it
    return sdf


def disc_sdf(z0: float, radius: float, thickness: float):
    """A thin disc on the axis with a fully rounded (semicircular) edge: in
    the r-z half-plane, a capsule around the segment r in [0, radius - t/2]
    at z = z0, of radius t/2. Its edge curvature radius is t/2."""
    a = thickness / 2.0
    r_end = radius - a

    def sdf(r, z):
        rr = np.clip(r, 0.0, r_end)
        return np.hypot(r - rr, z - z0) - a

    sdf.kernel = ("disc", z0, r_end, a)
    return sdf


def needle_sdf(z_tip: float, tip_radius: float, base_radius: float, length: float, z_end: float = -np.inf):
    """A needle on the axis pointing in +z: a cone of base radius `base_radius`
    at z = z_tip - length, tangent-blended into a spherical tip of radius
    `tip_radius` whose apex is at z_tip (a round cone, exact signed distance in
    the r-z half-plane), continued below its base as a cylinder of radius
    `base_radius` (the shank) down to `z_end` (default unbounded: merged into
    whatever carries it). The tip curvature radius is `tip_radius`."""
    r1, r2 = base_radius, tip_radius
    if not 0 < r2 <= r1 or length <= r1 + r2:
        raise ValueError("needle_sdf: need 0 < tip_radius <= base_radius and length > base_radius + tip_radius")
    c1 = z_tip - length                  # base circle center (radius r1)
    h = (z_tip - r2) - c1                # base center to tip sphere center
    b = (r1 - r2) / h
    a = np.sqrt(1.0 - b * b)

    def sdf(r, z):
        r = np.abs(r)
        y = z - c1
        k = -r * b + y * a               # q = (r, y); dot(q, (-b, a))
        d = np.where(k < 0, np.hypot(r, y) - r1,
                     np.where(k > a * h, np.hypot(r, y - h) - r2, r * a + y * b - r1))
        d = np.where(y < 0, r - r1, d)   # the shank
        return np.where(z < z_end, np.inf, d)

    return sdf


def laplace_onset_voltage(es: "AxiElectrostatics") -> float:
    """|V| at which the space-charge-free field first reaches an emitter's onset
    field anywhere on its surface, in the solver's own cut-link discretization
    (the field the Kaptsov closure pins). The conductor potentials of `es` set
    the field pattern, scaled linearly; every emitter must share one nonzero
    potential and the other conductors must be at 0 or at that potential."""
    em = np.array([c.emits for c in es.conductors])
    if not em.any():
        raise ValueError("laplace_onset_voltage: no emitting conductor")
    V = es.cond_V[em][0]
    if V == 0 or not np.all(np.isclose(es.cond_V, V) | (es.cond_V == 0)):
        raise ValueError("laplace_onset_voltage: emitters must share one nonzero potential, the rest 0 or that")
    _, Ec, _ = es.link_fields(es.solve())
    on_em = em[es.links.ccond]
    E_on = np.array([c.onset_field for c in es.conductors])[es.links.ccond][on_em]
    return float(abs(V) / np.max(np.abs(Ec[on_em]) / E_on))


# Peek's relative air density delta = 1 is 25 C and 76 cm Hg (delta = 3.92 b / (273 + t), b in cm Hg;
# Peek 1920, Ch. III, and the "corrected to 25 deg. C, 76 cm" headings of his data tables).
# StoneLab's `rel_air_density` is the gas density relative to 20 C, 101325 Pa (the reference of
# corona_air, corona_onset and every caller's 293.15 / T). peek_onset_field converts:
# delta_Peek = rel_air_density * PEEK_T_REF_K / STONELAB_T_REF_K.
PEEK_T_REF_K = 298.15
STONELAB_T_REF_K = 293.15


def peek_delta(rel_air_density: float = 1.0) -> float:
    """Peek's delta (1 at 25 C, 1 atm) from StoneLab's relative density (1 at 20 C, 1 atm)."""
    return rel_air_density * PEEK_T_REF_K / STONELAB_T_REF_K


def peek_onset_field(curvature_radius: float, rel_air_density: float = 1.0) -> float:
    """Peek's law for a cylindrical conductor (V/m),
        E_on = 31 delta (1 + 0.308 / sqrt(delta r[cm])) kV/cm,
    with Peek's delta = 1 at 25 C, 76 cm Hg. `rel_air_density` is StoneLab's density relative
    to 20 C, 1 atm and is converted (`peek_delta`); before 2026-10-24 it was used as delta
    directly, i.e. Peek's law was evaluated at a gas 1.7 % too thin (onset 1.0-1.5 % low,
    38 um - 11 mm).
    Used for disc edges by their edge curvature radius -- the standard engineering
    approximation."""
    d = peek_delta(rel_air_density)
    return 3.1e6 * d * (1.0 + 0.0308 / np.sqrt(d * curvature_radius))


# ---------------------------------------------------------------------------
# Discretization: links between cells, with Shortley-Weller cuts
# ---------------------------------------------------------------------------

@dataclass
class _Links:
    """Every finite-volume link, flattened. Interior links join two gas cells.
    Cut links join a gas cell to a conductor boundary at fraction theta.
    Wall links join a gas cell to the grounded outer wall r = r_faces[-1]."""

    # interior
    p: np.ndarray
    q: np.ndarray
    area: np.ndarray
    dist: np.ndarray
    axis: np.ndarray        # 0 = radial (q is at larger r), 1 = axial (q is at larger z)
    # conductor cuts
    cp: np.ndarray
    carea: np.ndarray
    cdist: np.ndarray       # theta * full link length
    cdir: np.ndarray        # +1 if the conductor lies toward +r/+z from the cell, -1 otherwise
    caxis: np.ndarray
    ccond: np.ndarray       # index into the conductor list
    cp2: np.ndarray         # next gas cell along the link, away from the conductor (-1 if none)
    ch2: np.ndarray         # center spacing from cp to cp2
    # wall
    wp: np.ndarray
    warea: np.ndarray
    wdist: np.ndarray


def _build_links(g: AxiGrid, conductors) -> tuple[_Links, np.ndarray, np.ndarray]:
    sd = np.full((g.nr, g.nz), np.inf)
    owner = np.full((g.nr, g.nz), -1)
    for k, c in enumerate(conductors):
        v = c.sdf(g.R, g.Z)
        better = v < sd
        sd = np.where(better, v, sd)
        owner = np.where(better, k, owner)
    solid = sd < 0.0

    P, Q, A, D, AX = [], [], [], [], []
    CP, CA, CD, CDIR, CAX, CC, CP2, CH2 = [], [], [], [], [], [], [], []
    I, J = np.meshgrid(np.arange(g.nr), np.arange(g.nz), indexing="ij")

    def add(ip, jp, iq, jq, area, dist, axis, sgn):
        gp, gq = ~solid[ip, jp], ~solid[iq, jq]
        both = gp & gq
        P.append(g.idx(ip[both], jp[both]))
        Q.append(g.idx(iq[both], jq[both]))
        A.append(area[both])
        D.append(dist[both])
        AX.append(np.full(both.sum(), axis))
        # gas p -> solid q, and gas q -> solid p
        for (ia, ja, ib, jb, direction, mask) in ((ip, jp, iq, jq, +1, gp & ~gq), (iq, jq, ip, jp, -1, gq & ~gp)):
            sa, sb = sd[ia[mask], ja[mask]], sd[ib[mask], jb[mask]]
            theta = np.clip(sa / (sa - sb), 0.05, 1.0)  # sdf is linear across the crossing for these shapes
            CP.append(g.idx(ia[mask], ja[mask]))
            CA.append(area[mask])
            CD.append(theta * dist[mask])
            CDIR.append(np.full(mask.sum(), direction))
            CAX.append(np.full(mask.sum(), axis))
            CC.append(owner[ib[mask], jb[mask]])
            # second gas cell on the far side of cp, for a 2nd-order surface gradient
            i2 = ia[mask] - (direction if axis == 0 else 0)
            j2 = ja[mask] - (direction if axis == 1 else 0)
            ok = (i2 >= 0) & (i2 < g.nr) & (j2 >= 0) & (j2 < g.nz)
            i2c, j2c = np.clip(i2, 0, g.nr - 1), np.clip(j2, 0, g.nz - 1)
            ok &= ~solid[i2c, j2c]
            centers = g.rc if axis == 0 else g.zc
            pos_a = centers[ia[mask]] if axis == 0 else centers[ja[mask]]
            pos_2 = centers[i2c] if axis == 0 else centers[j2c]
            CP2.append(np.where(ok, g.idx(i2c, j2c), -1))
            CH2.append(np.abs(pos_a - pos_2))

    # radial links: (i, j) -- (i+1, j) through face r_faces[i+1]
    ip, jp = I[:-1, :], J[:-1, :]
    area_r = 2 * np.pi * g.r_faces[1:-1][:, None] * g.dz[None, :] * np.ones_like(ip, float)
    dist_r = (g.rc[1:] - g.rc[:-1])[:, None] * np.ones_like(ip, float)
    add(ip.ravel(), jp.ravel(), (ip + 1).ravel(), jp.ravel(), area_r.ravel(), dist_r.ravel(), 0, +1)
    # axial links: (i, j) -- (i, j+1)
    ip, jp = I[:, :-1], J[:, :-1]
    area_z = g.ring_area[:, None] * np.ones_like(ip, float)
    dist_z = (g.zc[1:] - g.zc[:-1])[None, :] * np.ones_like(ip, float)
    add(ip.ravel(), jp.ravel(), ip.ravel(), (jp + 1).ravel(), area_z.ravel(), dist_z.ravel(), 1, +1)
    if g.periodic_z:
        # wrap link: last z cell -> first z cell, treated as the same +z link
        ii = np.arange(g.nr)
        add(ii, np.full(g.nr, g.nz - 1), ii, np.zeros(g.nr, int), g.ring_area.copy(),
            np.full(g.nr, 0.5 * (g.dz[-1] + g.dz[0])), 1, +1)

    # grounded wall at r = R, seen by the outermost cell row
    jw = np.arange(g.nz)
    gas_w = ~solid[-1, jw]
    wp = g.idx(np.full(gas_w.sum(), g.nr - 1), jw[gas_w])
    warea = 2 * np.pi * g.r_faces[-1] * g.dz[gas_w]
    wdist = np.full(gas_w.sum(), g.r_faces[-1] - g.rc[-1])

    cat = lambda xs, dt=float: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)
    links = _Links(p=cat(P, int), q=cat(Q, int), area=cat(A), dist=cat(D), axis=cat(AX, int),
                   cp=cat(CP, int), carea=cat(CA), cdist=cat(CD), cdir=cat(CDIR, int), caxis=cat(CAX, int),
                   ccond=cat(CC, int), cp2=cat(CP2, int), ch2=cat(CH2), wp=wp, warea=warea, wdist=wdist)
    return links, solid, owner


# ---------------------------------------------------------------------------
# Electrostatics
# ---------------------------------------------------------------------------

class AxiElectrostatics:
    """Poisson solver for a fixed grid + conductor set. The matrix depends
    only on geometry, so it is factored once; `solve(rho)` is then one
    back-substitution. z-ends are zero-normal-field (the tube continues)."""

    def __init__(self, grid: AxiGrid, conductors, wall_potential: float = 0.0):
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla

        self.g, self.conductors = grid, list(conductors)
        self.links, self.solid, self.owner = _build_links(grid, self.conductors)
        L = self.links
        n = grid.n
        self.cond_V = np.array([c.potential for c in self.conductors], float)
        # Radial conductances use the exact cylindrical (log-mean) form,
        # 2*pi*eps0*dz / ln(r_out/r_in): a midpoint difference on a graded
        # grid is only first-order for the ~ln(r) profile next to a thin
        # emitter, and that error does not refine away -- it left a +2.6%
        # floor in the coaxial corona current. Axial links stay planar.
        self._geom()
        with np.errstate(divide="ignore", invalid="ignore"):  # np.where evaluates the unused axial branch too
            a = np.where(L.axis == 0, EPS0 * 2 * np.pi * self._dz_int / np.log(self._rq / np.maximum(self._rp, 1e-300)),
                         EPS0 * L.area / L.dist)
            ac = np.where(L.caxis == 0, EPS0 * 2 * np.pi * self._dz_cut / np.abs(np.log(self._rcp / self._rb)),
                          EPS0 * L.carea / L.cdist)
        aw = EPS0 * 2 * np.pi * self._dz_wall / np.log(grid.r_faces[-1] / self._rw)
        diag = np.zeros(n)
        np.add.at(diag, L.p, a)
        np.add.at(diag, L.q, a)
        np.add.at(diag, L.cp, ac)
        np.add.at(diag, L.wp, aw)
        solid_flat = self.solid.ravel()
        diag[solid_flat] = 1.0  # solid cells: identity rows, value pinned (they are not used)
        rows = np.concatenate([np.arange(n), L.p, L.q])
        cols = np.concatenate([np.arange(n), L.q, L.p])
        vals = np.concatenate([diag, -a, -a])
        self.A = sp.csc_matrix((vals, (rows, cols)), shape=(n, n))
        self._lu = gridsolve.factorized(self.A, grid.nr, grid.nz, periodic=grid.periodic_z)
        self._bc = np.zeros(n)
        np.add.at(self._bc, L.cp, ac * self.cond_V[L.ccond])
        np.add.at(self._bc, L.wp, aw * wall_potential)
        Vpad = np.append(self.cond_V, 0.0)  # index -1 (no owner) maps to the pad
        self._solid_V = np.where(self.owner.ravel() >= 0, Vpad[self.owner.ravel()], 0.0)
        self.wall_potential = wall_potential
        self._build_field_maps()
        self._base = (self.cond_V.copy(), self._bc.copy(), self._solid_V.copy(), self.e_cut0.copy(),
                      self.e_wall0.copy(), wall_potential)
        self.potential_scale = 1.0

    def set_potential_scale(self, f: float):
        """Scale every electrode (and wall) potential by f without touching
        the factored matrix -- potentials only enter boundary terms. Used for
        voltage continuation from onset up to the operating point."""
        V, bc, sV, ec, ew, wp = self._base
        self.cond_V, self._bc, self._solid_V = f * V, f * bc, f * sV
        self.e_cut0, self.e_wall0, self.wall_potential = f * ec, f * ew, f * wp
        self.potential_scale = f

    def _geom(self):
        g, L = self.g, self.links
        r_of = lambda idx: g.rc[idx // g.nz]
        dz_of = lambda idx: g.dz[idx % g.nz]
        self._rp, self._rq, self._dz_int = r_of(L.p), r_of(L.q), dz_of(L.p)
        self._rf = np.where(L.axis == 0, g.r_faces[np.minimum(L.p // g.nz + 1, g.nr)], 0.0)
        self._rcp, self._dz_cut = r_of(L.cp), dz_of(L.cp)
        self._rb = np.maximum(self._rcp + L.cdir * L.cdist, 1e-300)  # boundary crossing radius (radial cuts)
        self._rcp2 = np.where(L.cp2 >= 0, r_of(np.maximum(L.cp2, 0)), self._rcp)
        self._rw, self._dz_wall = r_of(L.wp), dz_of(L.wp)

    def solve(self, rho: Optional[np.ndarray] = None) -> np.ndarray:
        b = self._bc.copy()
        if rho is not None:
            b += (rho * self.g.volume).ravel()
        b[self.solid.ravel()] = self._solid_V[self.solid.ravel()]
        return self._lu.solve(b).reshape(self.g.nr, self.g.nz)

    # -- fields -----------------------------------------------------------
    def _build_field_maps(self):
        """Every link field is affine in phi: E = G @ phi + e0. Built once, so
        field evaluation is a sparse mat-vec and the Newton Jacobian of
        anything that depends on E is exact.

        Interior radial links: the field AT the face from log interpolation,
        consistent with the log-mean conductance, so ion fluxes and Gauss's
        law agree. Cut links: field pointing from the conductor into the gas,
        -dphi/dx at the boundary from a quadratic through (0, V), (x1, phi_1),
        (x2, phi_2) (one-sided linear where no second gas cell exists); radial
        cuts do the fit in u = ln(r), exact for a Laplace solution around an
        axial conductor, then dphi/dr = (dphi/du)/r_b. The Kaptsov closure pins
        exactly this number, and corona current goes like (V - V_on), so its
        accuracy is first-order in the I-V."""
        import scipy.sparse as sp

        g, L, n = self.g, self.links, self.g.n
        with np.errstate(divide="ignore", invalid="ignore"):
            c = np.where(L.axis == 0, 1.0 / (np.maximum(self._rf, 1e-300) * np.log(self._rq / np.maximum(self._rp, 1e-300))),
                         1.0 / L.dist)
        m = len(L.p)
        self.G_int = sp.csr_matrix((np.concatenate([c, -c]), (np.tile(np.arange(m), 2), np.concatenate([L.p, L.q]))),
                                   shape=(m, n))
        radial = L.caxis == 0
        x1 = np.where(radial, np.abs(np.log(self._rcp / self._rb)), L.cdist)
        x2 = np.where(radial, np.abs(np.log(self._rcp2 / self._rb)), L.cdist + L.ch2)
        has2 = (L.cp2 >= 0) & (x2 > x1 * (1 + 1e-9))
        x2 = np.where(has2, x2, 2 * x1)
        k0 = np.where(has2, -1 / x1 - 1 / x2, -1 / x1)
        k1 = np.where(has2, x2 / (x1 * (x2 - x1)), 1 / x1)
        k2 = np.where(has2, -x1 / (x2 * (x2 - x1)), 0.0)
        scale = np.where(radial, 1.0 / self._rb, 1.0)
        mc = len(L.cp)
        self.G_cut = sp.csr_matrix((np.concatenate([-scale * k1, -scale * k2]),
                                    (np.tile(np.arange(mc), 2), np.concatenate([L.cp, np.maximum(L.cp2, 0)]))),
                                   shape=(mc, n))
        self.e_cut0 = -scale * k0 * self.cond_V[L.ccond]
        cw = 1.0 / (g.r_faces[-1] * np.log(g.r_faces[-1] / self._rw))
        self.G_wall = sp.csr_matrix((cw, (np.arange(len(L.wp)), L.wp)), shape=(len(L.wp), n))
        self.e_wall0 = -cw * self.wall_potential

    def link_fields(self, phi: np.ndarray):
        """Normal field on every link, signed along +r / +z (interior, wall)
        or along the outward normal of the conductor (cut links; positive
        means field pointing away from the conductor into the gas)."""
        f = phi.ravel()
        return self.G_int @ f, self.G_cut @ f + self.e_cut0, self.G_wall @ f + self.e_wall0

    def cell_field(self, phi: np.ndarray):
        """(E_r, E_z) at cell centers: area-weighted average of the two
        face-normal fields on each axis (cut/wall links included)."""
        g, L = self.g, self.links
        E_int, E_cut, E_wall = self.link_fields(phi)
        acc = {0: (np.zeros(g.n), np.zeros(g.n)), 1: (np.zeros(g.n), np.zeros(g.n))}
        for ax in (0, 1):
            m = L.axis == ax
            s, c = acc[ax]
            for cells in (L.p[m], L.q[m]):
                np.add.at(s, cells, E_int[m])
                np.add.at(c, cells, 1.0)
            mc = L.caxis == ax
            # cut link: field along +axis = E_cut * (-cdir) (conductor toward +axis means field points -axis)
            np.add.at(s, L.cp[mc], -E_cut[mc] * L.cdir[mc])
            np.add.at(c, L.cp[mc], 1.0)
        s0, c0 = acc[0]
        np.add.at(s0, L.wp, E_wall)
        np.add.at(c0, L.wp, 1.0)
        Er = (acc[0][0] / np.maximum(acc[0][1], 1)).reshape(g.nr, g.nz)
        Ez = (acc[1][0] / np.maximum(acc[1][1], 1)).reshape(g.nr, g.nz)
        Er[self.solid] = 0.0
        Ez[self.solid] = 0.0
        return Er, Ez


# ---------------------------------------------------------------------------
# Unipolar ion transport + Kaptsov corona
# ---------------------------------------------------------------------------

def _ion_matrix(es: AxiElectrostatics, w_int, w_cut, w_wall, inj_cut, k_loss, D_ion):
    """Steady upwind FV for div(rho w) + k rho = 0, plus optional diffusion.
    w_* are normal drift velocities (same sign conventions as link_fields).
    inj_cut: injected density on each cut link (0 where not emitting)."""
    import scipy.sparse as sp

    g, L = es.g, es.links
    n = g.n
    rows, cols, vals = [], [], []
    b = np.zeros(n)
    # interior: flux from p to q = w * A * (rho_p if w > 0 else rho_q)
    F = w_int * L.area
    pos, neg = np.maximum(F, 0), np.minimum(F, 0)
    # p loses pos*rho_p and neg*rho_q ; q gains the same
    rows += [L.p, L.p, L.q, L.q]
    cols += [L.p, L.q, L.p, L.q]
    vals += [pos, neg, -pos, -neg]
    if D_ion > 0:
        dif = D_ion * L.area / L.dist
        rows += [L.p, L.p, L.q, L.q]
        cols += [L.p, L.q, L.q, L.p]
        vals += [dif, -dif, dif, -dif]
    # cut links: w_cut > 0 means drift from the conductor into the gas cell
    Fc = w_cut * L.carea
    into = Fc > 0
    b_cut = np.where(into, Fc * inj_cut, 0.0)
    np.add.at(b, L.cp, b_cut)
    rows.append(L.cp)
    cols.append(L.cp)
    vals.append(np.where(into, 0.0, -Fc))  # outflow into the conductor
    # wall: w_wall > 0 is outflow to the wall
    Fw = w_wall * L.warea
    rows.append(L.wp)
    cols.append(L.wp)
    vals.append(np.maximum(Fw, 0.0))
    # sink
    diag_sink = (k_loss * g.volume).ravel() if np.ndim(k_loss) else np.full(n, k_loss) * g.volume.ravel()
    solid = es.solid.ravel()
    rows.append(np.arange(n))
    cols.append(np.arange(n))
    vals.append(np.where(solid, 1.0, diag_sink + 1e-30 * g.volume.ravel()))
    M = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    b[solid] = 0.0
    return M, b


@dataclass
class CoronaSolution:
    phi: np.ndarray
    rho_ion: np.ndarray          # signed ion charge density, C/m^3
    E_r: np.ndarray
    E_z: np.ndarray
    current_emitted: float       # A, from all emitters
    current_wall: float          # A, collected on the grounded tube wall
    current_ends: float          # A, leaving through the open z-ends
    current_to_particles: float  # A, absorbed by charging particles (k_loss sink)
    surface_field_ratio: np.ndarray  # E_surface / E_onset on each emitting link
    iterations: int
    converged: bool
    history: list = field(default_factory=list)


def _solve_corona_level(es: AxiElectrostatics, mobility: float, polarity: int,
                        rho_particles: Optional[np.ndarray] = None, k_loss=0.0, gas_velocity=None,
                        D_ion: float = 0.0, max_iter: int = 400, tol: float = 1e-3, relax: float = 1.0,
                        verbose: bool = False, initial: Optional[CoronaSolution] = None,
                        method: str = "newton", picard_warmup: int = 15) -> CoronaSolution:
    """One voltage level (see solve_corona for the public entry point).
    Kaptsov-closed unipolar corona. `polarity` is the sign of the ion
    charge (= sign of the emitter potential relative to the wall).
    `rho_particles` (signed C/m^3) enters Poisson; `k_loss` (1/s, scalar or
    (nr, nz)) is the ion loss rate to particle charging. `gas_velocity` is
    an optional (u_r, u_z) pair of cell arrays, face-interpolated."""
    import scipy.sparse.linalg as spla

    g, L = es.g, es.links
    s = 1 if polarity >= 0 else -1
    rho_p = np.zeros((g.nr, g.nz)) if rho_particles is None else rho_particles
    emitting_cond = np.array([c.emits for c in es.conductors])
    E_on = np.array([c.onset_field for c in es.conductors])[L.ccond]

    phi0 = es.solve(rho_p)
    _, E_cut0, _ = es.link_fields(phi0)
    # candidate emitting links: emitter surfaces whose space-charge-free field
    # points ions away (s*E > 0) and exceeds onset
    emit = emitting_cond[L.ccond] & (s * E_cut0 > E_on)
    if initial is not None and len(initial.history) and "inj" in initial.history[-1]:
        # a warm start keeps the initial injection only where it can still be: on links whose
        # space-charge-free field exceeds onset. A link the new particle space charge pushed below
        # onset can never emit (ion space charge only lowers its field further), but nothing below
        # updates it -- the active set is drawn from the candidates -- so its old injection stayed
        # on as a fixed source: "converged" solutions emitting with no link at onset (measured:
        # 27 uA = 0.32 I0 from a disc edge 1.7% below onset, where the true current is ~1 uA, so the
        # corona-mist coupling jumped between 0.32 I0 and extinction).
        inj = np.where(emit, initial.history[-1]["inj"], 0.0)
        rho = np.abs(initial.rho_ion)
    else:
        inj = np.where(emit, 1e-6, 0.0)
        rho = np.zeros((g.nr, g.nz))

    def face_gas_velocity():
        if gas_velocity is None:
            return 0.0, 0.0, 0.0
        ur, uz = (np.asarray(v).ravel() for v in gas_velocity)
        u_link = np.where(L.axis == 0, 0.5 * (ur[L.p] + ur[L.q]), 0.5 * (uz[L.p] + uz[L.q]))
        return u_link, 0.0, ur[L.wp]

    u_int, u_cut, u_wall = face_gas_velocity()
    history, converged = [], False
    phi = es.solve(s * rho + rho_p)
    rho_new, it, I_e, I_w, I_k = rho, 0, 0.0, 0.0, 0.0
    n_emit = int(emit.sum())
    ratio = np.zeros(n_emit)
    gain = np.ones(n_emit)            # per-link adaptive step (Rprop-style)
    prev_sign = np.zeros(n_emit)
    it = 0
    n_picard = min(max_iter, picard_warmup) if method == "newton" else max_iter
    for it in range(1, n_picard + 1):
        phi = es.solve(s * rho + rho_p)
        E_int, E_cut, E_wall = es.link_fields(phi)
        w_int = s * mobility * E_int + u_int
        w_cut = s * mobility * E_cut + u_cut
        w_wall = s * mobility * E_wall + u_wall
        inj_used = inj.copy()
        M, b = _ion_matrix(es, w_int, w_cut, w_wall, inj_used, k_loss, D_ion)
        rho_new = np.maximum(gridsolve.solve(M, b, g.nr, g.nz, periodic=g.periodic_z).reshape(g.nr, g.nz), 0.0)
        rho_new[es.solid] = 0.0
        # No under-relaxation of rho by default: relaxing it while the
        # injection is also being updated introduces a lag that drives a
        # +-25% limit cycle in the surface field (measured on the exact
        # coaxial case).
        d_rho = float(np.max(np.abs(rho_new - rho)) / max(np.max(rho_new), 1e-300)) if it > 1 else 1.0
        rho = (1 - relax) * rho + relax * rho_new if it > 1 else rho_new
        # current balance of THIS transport solve: emitted == wall + particle sink
        I_e = np.sum(np.where(w_cut > 0, w_cut * L.carea * inj_used, 0.0))
        I_w = np.sum(np.maximum(w_wall, 0) * L.warea * rho_new.ravel()[L.wp])
        I_k = np.sum(k_loss * g.volume * rho_new)
        if n_emit:
            ratio = (s * E_cut[emit]) / E_on[emit]
            # Kaptsov is a complementarity condition: an element either emits
            # with its surface field AT onset, or sits below onset emitting
            # nothing (screened by its neighbours' space charge -- the outer
            # links of a disc edge do exactly this).
            active = inj[emit] > 1e-3 * inj[emit].max()
            err = float(np.max(np.where(active, np.abs(ratio - 1.0), np.maximum(ratio - 1.0, 0.0))))
            # per-link adaptive multiplicative update: the step grows while
            # the sign of (ratio - 1) holds and halves when it flips
            sign = np.sign(ratio - 1.0)
            gain = np.where(sign * prev_sign < 0, np.maximum(gain * 0.5, 0.05),
                            np.where(sign * prev_sign > 0, np.minimum(gain * 1.3, 6.0), gain))
            prev_sign = sign
            step = np.clip(gain * np.log(np.maximum(ratio, 1e-6)), -0.7, 0.7)
            inj[emit] = np.maximum(inj[emit] * np.exp(step), 1e-12 * max(inj[emit].max(), 1e-12))
            bal = abs(I_e - I_w - I_k) / max(I_e, 1e-30)
            # the surface ratio was measured with the PREVIOUS density, so it
            # only means something once the density has stopped moving
            err = max(err, bal, d_rho)
        else:
            err = 0.0
        history.append({"it": it, "max_surface_err": err, "inj": inj_used})
        if len(history) > 2:
            history[-3].pop("inj", None)
        if verbose and it % 10 == 0:
            print(f"  corona it={it} err={err:.2e} I={I_w:.3e} A")
        if it > 3 and err < tol:
            converged = True
            if method != "newton":
                break

    if method == "newton" and n_emit:
        cand = np.zeros(len(L.cp), bool)
        cand[np.flatnonzero(emit)] = True
        phi_n, rho_n, inj_full, active, converged, nh = _newton_corona(
            es, mobility, s, rho_p, k_loss, D_ion, u_int, u_wall, phi, rho, inj, cand, E_on, verbose=verbose)
        history.append({"it": it, "newton_merit": nh, "inj": inj_full})
        rho, phi, inj = rho_n, phi_n, inj_full
        E_int, E_cut, E_wall = es.link_fields(phi)
        w_cut = s * mobility * E_cut
        w_wall = s * mobility * E_wall + u_wall
        I_e = np.sum(np.where(w_cut > 0, w_cut * L.carea * inj, 0.0))
        I_w = np.sum(np.maximum(w_wall, 0) * L.warea * rho.ravel()[L.wp])
        I_k = np.sum(k_loss * g.volume * rho)
        ratio = (s * E_cut[emit]) / E_on[emit]
        rho_new = rho

    # currents from the last transport solve (consistent fields, injection, density)
    I_emit, I_wall, I_part = float(I_e), float(I_w), float(I_k)
    rho = np.maximum(rho_new, 0.0)
    phi = es.solve(s * rho + rho_p)
    # z-ends: zero-normal-field boundary, so only gas convection can carry ions out
    I_ends = max(I_emit - I_wall - I_part, 0.0)
    Er, Ez = es.cell_field(phi)
    return CoronaSolution(phi=phi, rho_ion=s * rho, E_r=Er, E_z=Ez, current_emitted=s * I_emit,
                          current_wall=s * I_wall, current_ends=s * I_ends, current_to_particles=s * I_part,
                          surface_field_ratio=ratio, iterations=it, converged=converged, history=history)


@runstore.hook("ehd.solve_corona")
def solve_corona(es: AxiElectrostatics, mobility: float, polarity: int,
                 rho_particles: Optional[np.ndarray] = None, k_loss=0.0, gas_velocity=None,
                 D_ion: Optional[float] = None, method: str = "newton", verbose: bool = False,
                 max_levels: int = 40, initial: Optional[CoronaSolution] = None, **kw) -> CoronaSolution:
    """Kaptsov-closed unipolar corona. `polarity` is the sign of the ion
    charge (= sign of the emitter potential relative to the wall).
    `rho_particles` (signed C/m^3) enters Poisson; `k_loss` (1/s, scalar or
    (nr, nz)) is the ion loss rate to particle charging. `gas_velocity` is
    an optional (u_r, u_z) pair of cell arrays, face-interpolated.

    method="newton" (default): voltage continuation. Start where the peak
    space-charge-free surface field is 8% above onset (Picard is reliable
    there, and seeds Newton), then step the potentials up to the operating
    point, Newton at every level from the previous one, halving the step on
    a failed level. Picard alone diverges outright well above onset (coaxial
    case at 80 kV: surface ratio -1.25 after 15 iterations). method="picard"
    keeps the plain fixed-point iteration."""
    if D_ion is None:
        # Einstein relation at 293 K. Physically real, and it also regularizes
        # ion continuity in cells that drift alone leaves without outflow.
        D_ion = mobility * K_BOLTZMANN * 293.15 / E_CHARGE
    args = dict(rho_particles=rho_particles, k_loss=k_loss, gas_velocity=gas_velocity, D_ion=D_ion)
    if method != "newton":
        return _solve_corona_level(es, mobility, polarity, method=method, verbose=verbose, **args, **kw)
    L = es.links
    s = 1 if polarity >= 0 else -1
    es.set_potential_scale(1.0)
    rho_p = np.zeros((es.g.nr, es.g.nz)) if rho_particles is None else rho_particles
    emitting = np.array([c.emits for c in es.conductors])[L.ccond]
    E_on = np.array([c.onset_field for c in es.conductors])[L.ccond]
    _, E_cut, _ = es.link_fields(es.solve(rho_p))
    r_max = float(np.max(np.where(emitting, s * E_cut / E_on, 0.0))) if len(L.cp) else 0.0
    if initial is not None and initial.converged:
        # warm start at the operating point (e.g. the same corona with an
        # updated particle space charge); fall back to continuation on failure
        warm = _solve_corona_level(es, mobility, polarity, verbose=verbose, initial=initial, picard_warmup=0,
                                   **args, **kw)
        if warm.converged and np.isfinite(warm.current_wall):
            return warm
    if r_max <= 1.08:
        return _solve_corona_level(es, mobility, polarity, verbose=verbose, **args, **kw)
    f, f_good, prev, sol = 1.08 / r_max, None, None, None
    step = 1.25  # multiplicative step on the potential scale
    for level in range(max_levels):
        es.set_potential_scale(f)
        trial = _solve_corona_level(es, mobility, polarity, verbose=verbose, initial=prev,
                                    picard_warmup=15 if prev is None else 0, **args, **kw)
        ok = trial.converged and np.isfinite(trial.current_wall)
        if verbose:
            print(f"  continuation level={level} scale={f:.4f} ok={ok}")
        if ok:
            f_good, prev, sol = f, trial, trial
            if f >= 1.0:
                break
            f = min(1.0, f * step)
        else:
            if f_good is None:
                break  # the first level failed: nothing to continue from
            step = 1 + (step - 1) / 2
            f = min(1.0, f_good * step)
            if step < 1.0005:
                break
    es.set_potential_scale(1.0)
    if sol is None or f_good is None or f_good < 1.0:
        out = trial
        out.converged = False
        return out
    return sol


class _CoronaSystem:
    """The steady corona as one nonlinear system F(x) = 0,
    x = [phi (n), rho (n), injection on the active links (na)]:
      F1 = A phi - b(rho)                       Poisson (solid rows pinned)
      F2 = M(phi) rho - b_inj(phi, inj)         upwind ion continuity
      F3 = s E_cut(phi)[active] / E_on - 1      Kaptsov on active links
    jacobian() is exact up to the upwind/inflow switches, and is checked
    against finite differences in tests/test_ehd.py."""

    def __init__(self, es, mobility, s, rho_p, k_loss, D_ion, u_int, u_wall, E_on):
        import scipy.sparse as sp

        self.es, self.mu, self.s = es, mobility, s
        self.rho_p, self.k_loss, self.D_ion = rho_p.ravel(), k_loss, D_ion
        self.u_int, self.u_wall, self.E_on = u_int, u_wall, E_on
        g, L, n = es.g, es.links, es.g.n
        self.n = n
        self.vol = g.volume.ravel()
        self.solid = es.solid.ravel()
        self.gas = ~self.solid
        self.S_int = sp.csr_matrix((np.concatenate([np.ones(len(L.p)), -np.ones(len(L.p))]),
                                    (np.concatenate([L.p, L.q]), np.tile(np.arange(len(L.p)), 2))), shape=(n, len(L.p)))
        self.S_cut = sp.csr_matrix((np.ones(len(L.cp)), (L.cp, np.arange(len(L.cp)))), shape=(n, len(L.cp)))
        self.S_wall = sp.csr_matrix((np.ones(len(L.wp)), (L.wp, np.arange(len(L.wp)))), shape=(n, len(L.wp)))
        self.pin_gas = sp.diags(self.gas.astype(float))

    def velocities(self, phi):
        es, sm = self.es, self.s * self.mu
        return (sm * (es.G_int @ phi) + self.u_int, sm * (es.G_cut @ phi + es.e_cut0),
                sm * (es.G_wall @ phi + es.e_wall0) + self.u_wall)

    def residual(self, phi, rho, inj, active):
        es = self.es
        w_int, w_cut, w_wall = self.velocities(phi)
        bp = es._bc.copy()
        bp[self.solid] = es._solid_V[self.solid]
        bp += np.where(self.gas, self.vol * (self.s * rho + self.rho_p), 0.0)
        M, bi = _ion_matrix(es, w_int, w_cut, w_wall, inj, self.k_loss, self.D_ion)
        F3 = self.s * (es.G_cut @ phi + es.e_cut0)[active] / self.E_on[active] - 1.0
        return np.concatenate([es.A @ phi - bp, M @ rho - bi, F3]), M

    def jacobian(self, phi, rho, inj, active, M):
        import scipy.sparse as sp

        es, L, n = self.es, self.es.links, self.n
        sm = self.s * self.mu
        w_int, w_cut, w_wall = self.velocities(phi)
        idx_a = np.flatnonzero(active)
        na = len(idx_a)
        rho_up = np.where(w_int > 0, rho[L.p], rho[L.q])
        into = w_cut > 0
        J21 = (self.S_int @ sp.diags(L.area * rho_up) @ (sm * es.G_int)
               + self.S_cut @ sp.diags(-L.carea * np.where(into, inj, rho[L.cp])) @ (sm * es.G_cut)
               + self.S_wall @ sp.diags(L.warea * np.where(w_wall > 0, rho[L.wp], 0.0)) @ (sm * es.G_wall))
        J21 = self.pin_gas @ J21
        J12 = -sp.diags(np.where(self.gas, self.s * self.vol, 0.0))
        J23 = sp.csr_matrix((-(w_cut * L.carea * into)[idx_a], (L.cp[idx_a], np.arange(na))), shape=(n, na))
        J31 = sp.diags(self.s / self.E_on[idx_a]) @ es.G_cut[idx_a]
        return sp.bmat([[es.A, J12, None], [J21, M, J23], [J31, None, sp.csr_matrix((na, na))]], format="csc")


def _newton_corona(es, mobility, s, rho_p, k_loss, D_ion, u_int, u_wall, phi, rho, inj, candidates, E_on,
                   max_newton=80, tol=1e-9, verbose=False):
    """Pseudo-transient Newton (Psi-tc, Kelley & Keyes 1998) on
    `_CoronaSystem`, with an active set for the Kaptsov complementarity
    condition (emit at onset, or sit below onset emitting nothing): a link
    whose converged injection is negative leaves the set; a candidate left
    out whose surface field exceeds onset re-enters.

    Why each piece is there (each was measured, on the exact coaxial case
    and the disc unit cell):
      - Newton, not Picard: three different fixed-point update rules each
        converged in one regime and stalled or limit-cycled in another.
      - Psi-tc, not plain Newton + line search: the Jacobian is exact (FD-
        checked to 1e-9), but cells the ions never reach have no outflow and
        a near-zero diagonal, so a full Newton step predicted densities of
        -9e5 C/m^3 and flipped thousands of upwind directions. A V/dtau term
        on the density rows makes early steps stable implicit time steps;
        dtau grows by switched evolution relaxation as the residual falls,
        so the end game is pure Newton (quadratic).
      - density projected onto rho >= 0 after each step (a negative ion
        density is never a valid intermediate state)."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    sysm = _CoronaSystem(es, mobility, s, rho_p, k_loss, D_ion, u_int, u_wall, E_on)
    n = sysm.n
    active = candidates & (inj > 0)
    phi, rho, inj = phi.ravel().copy(), np.maximum(rho.ravel(), 0.0), inj.copy()
    vol_gas = np.where(sysm.gas, sysm.vol, 0.0)
    # initial pseudo time step: a fraction of the ion transit time across the gap
    L = es.links
    E_scale = max(float(np.max(np.abs(es.link_fields(phi.reshape(es.g.nr, es.g.nz))[1]))), 1.0)
    dtau0 = 0.05 * float(es.g.r_faces[-1]) / (mobility * 1e-2 * E_scale)
    hist, leak = [], np.inf
    for outer in range(30):
        # every new active set starts from the damped (small dtau) regime: a
        # dtau grown to 1e6 on the previous set left the next one undamped
        # and it stalled (95k-cell disc grid)
        dtau = dtau0
        idx_a = np.flatnonzero(active)
        na = len(idx_a)
        R, M = sysm.residual(phi, rho, inj, active)
        r_prev = None
        for k in range(max_newton):
            J = sysm.jacobian(phi, rho, inj, active, M)
            row = 1.0 / np.maximum(abs(J).max(axis=1).toarray().ravel(), 1e-300)
            merit = float(np.max(np.abs(row * R)))
            hist.append(merit)
            # Row-scaled max-norm alone is not enough: per-cell continuity
            # residuals of 8e-11 A pass it, yet summed over 425 cells they
            # broke current balance by 0.4% on the coaxial case. Also require
            # the net charge creation to be negligible against the current.
            w_cut_now = sysm.velocities(phi)[1]
            I_inj = float(np.sum(np.where(w_cut_now > 0, w_cut_now * L.carea * inj, 0.0)))
            net = float(np.sum(np.abs(R[n:2 * n])))
            leak = net / I_inj if I_inj > 0 else (0.0 if net < 1e-20 else np.inf)
            if verbose:
                print(f"    newton outer={outer} k={k} merit={merit:.3e} leak={leak:.1e} dtau={dtau:.2e} active={na}")
            if merit < tol and leak < 1e-7:
                break
            r2 = float(np.linalg.norm(row * R))
            if r_prev is not None:
                dtau = min(dtau * max(r_prev / r2, 0.1) ** 1.0, 1e12)
            r_prev = r2
            shift = sp.diags(np.concatenate([np.zeros(n), vol_gas / dtau, np.zeros(na)]))
            Jp = J + shift
            rowp = 1.0 / np.maximum(abs(Jp).max(axis=1).toarray().ravel(), 1e-300)
            Jr = sp.diags(rowp) @ Jp
            col = 1.0 / np.maximum(abs(Jr).max(axis=0).toarray().ravel(), 1e-300)
            # unknowns: phi and rho per cell, then the active injections (no cell)
            dx = -col * gridsolve.solve((Jr @ sp.diags(col)).tocsc(), rowp * R, es.g.nr, es.g.nz, per_cell=2,
                                        border=na, periodic=es.g.periodic_z)
            inj_t = inj.copy()
            inj_t[idx_a] = inj[idx_a] + dx[2 * n:]
            phi, rho, inj = phi + dx[:n], np.maximum(rho + dx[n:2 * n], 0.0), inj_t
            # A link that wants negative injection cannot satisfy E_s = E_on:
            # leave the active set now, not after the inner loop stalls on an
            # infeasible system (measured: ~150 wasted solves at constant merit).
            if (inj[idx_a] < 0).any():
                break
            R, M = sysm.residual(phi, rho, inj, active)
            if not np.all(np.isfinite(R)):
                break
            if k > 4 and hist[-1] > 0.98 * hist[-4]:
                break  # stagnation (within this active set): re-examine the set
        E_s = s * (es.G_cut @ phi + es.e_cut0)
        # drop ONE constraint at a time (the most negative injection, relative
        # to the largest): one overshooting step can push every link negative
        # at once, and dropping them all then rebuilds the set from nothing
        neg = active & (inj < 0)
        leave = np.zeros_like(active)
        if neg.any():
            leave[np.argmin(np.where(neg, inj, np.inf))] = True
            inj = np.where(active & ~leave, np.abs(inj), inj)
        # re-admit ONE link at a time (the largest excess over onset), with a
        # small hysteresis -- admitting every exceeding link at once made the
        # set cycle: drop 5 one by one, re-admit all 5, repeat
        excess = np.where(candidates & ~active, E_s / E_on - 1.0, -np.inf)
        enter = np.zeros_like(active)
        if not leave.any() and excess.max() > 1e-3:
            enter[np.argmax(excess)] = True
        if not leave.any() and not enter.any():
            break
        active = (active & ~leave) | enter
        inj = np.where(leave, 0.0, inj)
        inj = np.where(enter, np.maximum(inj, 1e-3 * max(inj.max(), 1e-12)), inj)
    converged = bool(hist and hist[-1] < tol * 10 and leak < 1e-6) and not (active & (inj < 0)).any()
    return phi.reshape(es.g.nr, es.g.nz), rho.reshape(es.g.nr, es.g.nz), inj, active, converged, hist


# ---------------------------------------------------------------------------
# Exact references
# ---------------------------------------------------------------------------

def coaxial_laplace(r, V, r0, R):
    """phi(r) between a rod (r0, at V) and a grounded tube (R)."""
    return V * np.log(R / r) / np.log(R / r0)


def coaxial_kaptsov(V, r0, R, E_on, mobility, n=4000):
    """Exact unipolar coaxial corona under the Kaptsov condition. With
    current per unit length I_L, Gauss + continuity give
        E(r)^2 = (r0 E_on / r)^2 + (I_L / (2 pi eps0 mu)) (1 - (r0/r)^2),
    and I_L is whatever makes integral_{r0}^{R} E dr = V. Returns
    (I_L [A/m], r grid, E(r)). I_L = 0 below onset."""
    from scipy.optimize import brentq

    r = np.geomspace(r0, R, n)
    V_on = E_on * r0 * np.log(R / r0)
    if V <= V_on:
        return 0.0, r, V / (r * np.log(R / r0))

    def gap(I_L):
        E = np.sqrt((r0 * E_on / r) ** 2 + I_L / (2 * np.pi * EPS0 * mobility) * (1 - (r0 / r) ** 2))
        return np.trapezoid(E, r) - V

    hi = 1e-9
    while gap(hi) < 0:
        hi *= 4
    I_L = brentq(gap, 0.0, hi, xtol=1e-16, rtol=1e-10)
    E = np.sqrt((r0 * E_on / r) ** 2 + I_L / (2 * np.pi * EPS0 * mobility) * (1 - (r0 / r) ** 2))
    return I_L, r, E
