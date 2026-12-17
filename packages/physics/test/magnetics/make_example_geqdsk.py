#!/usr/bin/env python3
"""Writes fixtures/geqdsk-example: StoneLab's example tokamak, an analytic up-down symmetric
double-null equilibrium on a gEQDSK grid, with a wall we drew for it. Not a model of any device.

The flux is the Solov'ev solution of Cerfon & Freidberg 2010 (Phys. Plasmas 17, 032502), "One size
fits all": psi(x, y) = x^4/8 + A (x^2 ln x / 2 - x^4/8) + sum_i c_i psi_i(x, y), x = R/R0, y = Z/R0,
with the seven up-down symmetric homogeneous terms. The c_i put psi = 0 on the inner and outer
equator points (1 -/+ eps, 0) and on the X-points (1 - 1.1 delta eps, +/-1.1 kappa eps), make the
X-points saddles (grad psi = 0 there), and set the boundary curvature at the equator points to the
Miller shape's (their eq. 11). Then mu0 p' and F F' are constants:
    Psi = Psi0 psi,  mu0 dp/dPsi = -Psi0 (1 - A) / R0^4,  F dF/dPsi = -Psi0 A / R0^2,
which solves Grad-Shafranov exactly. Psi0 is set by the plasma current.

Round, ARC-class parameters of our own: R0 4.5 m, a 1.2 m, kappa 1.6, delta 0.4, B0 11 T on axis
radius R0, I_p 10 MA. Sign conventions follow common free-boundary output (psi per radian,
increasing outward; I_p and F negative), so tracing against B (direction -1) from the outboard
midplane reaches the lower divertor.

Run (numpy only): python3 test/magnetics/make_example_geqdsk.py   (from packages/physics)
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

R0, A_MINOR, KAPPA, DELTA = 4.5, 1.2, 1.6, 0.4
B0, IP = 11.0, 10e6
A_SOL = 0.3  # Solov'ev pressure/F split: beta on axis ~2 % (a high-field, low-beta flattop)
MU0 = 4e-7 * math.pi
NW = NH = 129
R_GRID, Z_GRID = (2.5, 6.7), (-3.4, 3.4)

EPS = A_MINOR / R0


def basis(x, y):
    lx = np.log(x)
    return np.array([
        np.ones_like(x), x**2, y**2 - x**2 * lx, x**4 - 4 * x**2 * y**2,
        2 * y**4 - 9 * y**2 * x**2 + 3 * x**4 * lx - 12 * x**2 * y**2 * lx,
        x**6 - 12 * x**4 * y**2 + 8 * x**2 * y**4,
        8 * y**6 - 140 * y**4 * x**2 + 75 * y**2 * x**4 - 15 * x**6 * lx + 180 * x**4 * y**2 * lx - 120 * x**2 * y**4 * lx,
    ])


def particular(x, y):
    return x**4 / 8 + A_SOL * (x**2 * np.log(x) / 2 - x**4 / 8) + 0 * y


H = 1e-5


def dx(f, x, y): return (f(x + H, y) - f(x - H, y)) / (2 * H)
def dy(f, x, y): return (f(x, y + H) - f(x, y - H)) / (2 * H)
def dyy(f, x, y): return (f(x, y + H) - 2 * f(x, y) + f(x, y - H)) / H**2


def solve_coefficients() -> np.ndarray:
    xs, ys = 1 - 1.1 * DELTA * EPS, 1.1 * KAPPA * EPS
    al = math.asin(DELTA)
    n1, n2 = -(1 + al) ** 2 / (EPS * KAPPA**2), (1 - al) ** 2 / (EPS * KAPPA**2)
    conds = [
        lambda f: f(1 + EPS, 0.0),
        lambda f: f(1 - EPS, 0.0),
        lambda f: f(xs, ys),
        lambda f: dx(f, xs, ys),
        lambda f: dy(f, xs, ys),
        lambda f: dyy(f, 1 + EPS, 0.0) + n1 * dx(f, 1 + EPS, 0.0),
        lambda f: dyy(f, 1 - EPS, 0.0) + n2 * dx(f, 1 - EPS, 0.0),
    ]
    M = np.array([[c(lambda x, y, i=i: basis(np.asarray(x, float), np.asarray(y, float))[i]) for i in range(7)] for c in conds])
    return np.linalg.solve(M, [-c(particular) for c in conds])


C = solve_coefficients()


def psi_n(x, y):
    """Dimensionless Cerfon-Freidberg flux: < 0 inside the separatrix, 0 on it."""
    return particular(x, y) + np.tensordot(C, basis(np.asarray(x, float), np.asarray(y, float)), 1)


def bisect(f, lo, hi, it=80):
    flo = f(lo)
    for _ in range(it):
        m = 0.5 * (lo + hi)
        fm = f(m)
        if (fm > 0) == (flo > 0):
            lo, flo = m, fm
        else:
            hi = m
    return 0.5 * (lo + hi)


def axis() -> tuple[float, float]:
    x = 1.0
    for _ in range(50):
        g = dx(psi_n, x, 0.0)
        gg = (dx(psi_n, x + 1e-4, 0.0) - dx(psi_n, x - 1e-4, 0.0)) / 2e-4
        x -= g / gg
    return x, float(psi_n(x, 0.0))


X_AXIS, PSI_AXIS = axis()
X_XPT, Y_XPT = 1 - 1.1 * DELTA * EPS, 1.1 * KAPPA * EPS


_RAYS: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _rays(n: int):
    """Ray directions from the axis and, on each, the distance to the separatrix (the first point
    with psi >= 0, or the X-point height on the rays through the X-points)."""
    if n not in _RAYS:
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        c, s = np.cos(t), np.sin(t)
        r = np.full(n, 1e-3)
        live = np.ones(n, bool)
        while live.any():
            r[live] += 1e-3
            live &= (psi_n(X_AXIS + r * c, r * s) < 0) & (np.abs(r * s) < Y_XPT)
        _RAYS[n] = (c, s, r)
    return _RAYS[n]


def surface(level: float, n: int = 720):
    """Points (x, y) on the closed surface psi_n = level (PSI_AXIS < level <= 0), by bisection along
    rays from the axis out to the separatrix."""
    c, s, r_out = _rays(n)
    lo, hi = np.full(n, 1e-6), r_out.copy()
    for _ in range(60):
        m = 0.5 * (lo + hi)
        inside = psi_n(X_AXIS + m * c, m * s) < level
        lo = np.where(inside, m, lo)
        hi = np.where(inside, hi, m)
    r = 0.5 * (lo + hi)
    return np.column_stack([X_AXIS + r * c, r * s])


def loop_integral(level: float, w) -> float:
    """sum over the surface of w(x, y, |grad psi_n|) dl (dl in x, y units)."""
    p = surface(level)
    q = np.roll(p, -1, axis=0)
    m = 0.5 * (p + q)
    dl = np.hypot(*(q - p).T)
    g = np.hypot(dx(psi_n, m[:, 0], m[:, 1]), dy(psi_n, m[:, 0], m[:, 1]))
    return float(np.sum(w(m[:, 0], m[:, 1], g) * dl))


# Psi0 from the current: Ampere around the plasma boundary. B_p = |grad Psi| / R = Psi0 |grad psi_n| / (R0^2 x),
# dl = R0 dl_xy, so mu0 |I_p| = (Psi0 / R0) * loop of |grad psi_n| / x.
I_LOOP = loop_integral(-1e-6 * PSI_AXIS, lambda x, y, g: g / x)
PSI0 = MU0 * IP * R0 / I_LOOP
F0 = -R0 * B0


def flux(R, Z):
    return PSI0 * psi_n(np.asarray(R) / R0, np.asarray(Z) / R0)


def wall() -> tuple[list[float], list[float]]:
    """Our wall: a first wall ~12 cm off the separatrix at the outboard midplane, following the flux
    surface there up to the baffles, an inboard wall 25 cm off, and a box divertor at each end with a
    flat target plate 0.29 m beyond the X-point that both legs strike (outer-leg
    flux expansion ~1.5 there)."""
    Rsep = R0 * (1 + EPS)
    lvl = float(psi_n((Rsep + 0.12) / R0, 0.0))
    out = []
    for Z in np.linspace(0, -1.9, 8):
        out.append((bisect(lambda R: psi_n(R / R0, Z / R0) - lvl, R0 * X_AXIS, R_GRID[1] - 0.1), Z))
    half = out + [(4.85, -2.15), (4.80, -2.4), (3.35, -2.4), (3.40, -2.15), (3.10, -1.6), (3.05, -0.8), (3.05, 0.0)]
    lower = [(round(r, 4), round(z, 4)) for r, z in half]
    upper = [(r, -z) for r, z in reversed(lower[1:-1])]
    pts = lower + upper
    pts.append(pts[0])
    return [p[0] for p in pts], [p[1] for p in pts]


def fmt(vals) -> str:
    vals = list(vals)
    lines = ["".join(f"{v:16.9E}" for v in vals[i:i + 5]) for i in range(0, len(vals), 5)]
    return "\n".join(lines) + "\n"


def main() -> None:
    r = np.linspace(*R_GRID, NW)
    z = np.linspace(*Z_GRID, NH)
    RR, ZZ = np.meshgrid(r, z)  # [j][i]: R fastest
    psirz = flux(RR, ZZ)
    simag, sibry = PSI0 * PSI_AXIS, 0.0
    ps = np.linspace(simag, sibry, NW)
    c1 = PSI0 * (1 - A_SOL) / R0**4  # mu0 dp/dPsi = -c1
    c2 = PSI0 * A_SOL / R0**2  # F dF/dPsi = -c2
    pres = -c1 * (ps - sibry) / MU0
    fpol = -np.sqrt(F0**2 - 2 * c2 * (ps - sibry))
    ffprim = np.full(NW, -c2)
    pprime = np.full(NW, -c1 / MU0)
    # q = F / (2 pi) * loop dl / (R^2 B_p) = |F| R0 / (2 pi Psi0) * loop dl_xy / (x |grad psi_n|)
    qpsi = []
    for k, p in enumerate(ps):
        lvl = PSI_AXIS * (1 - min(k / (NW - 1), 0.995))
        if k == 0:
            lvl = PSI_AXIS * (1 - 1e-4)
        qpsi.append(abs(fpol[k]) * R0 / (2 * math.pi * PSI0) * loop_integral(lvl, lambda x, y, g: 1 / (x * g)))
    bd = surface(-1e-4 * PSI_AXIS, 180) * R0
    wr, wz = wall()
    beta_axis = 2 * MU0 * pres[0] / B0**2
    head = f"{'STONELAB EXAMPLE DN SOLOVEV (CERFON-FREIDBERG 2010)':<48}{0:4d}{NW:4d}{NH:4d}\n"
    body = (
        fmt([R_GRID[1] - R_GRID[0], Z_GRID[1] - Z_GRID[0], R0, R_GRID[0], 0.0])
        + fmt([R0 * X_AXIS, 0.0, simag, sibry, B0 * math.copysign(1, F0)])
        + fmt([-IP, simag, 0.0, R0 * X_AXIS, 0.0])
        + fmt([0.0, 0.0, sibry, 0.0, 0.0])
        + fmt(fpol) + fmt(pres) + fmt(ffprim) + fmt(pprime)
        + fmt(psirz.ravel())
        + fmt(qpsi)
        + f"{len(bd):5d}{len(wr):5d}\n"
        + fmt(np.column_stack([bd[:, 0], bd[:, 1]]).ravel())
        + fmt(np.column_stack([wr, wz]).ravel())
    )
    out = Path(__file__).resolve().parent / "fixtures" / "geqdsk-example"
    out.write_text(head + body)
    print(f"wrote {out}: Psi0 {PSI0:.4f} Wb/rad, axis R {R0 * X_AXIS:.4f} m, X-points ({R0 * X_XPT:.3f}, +/-{R0 * Y_XPT:.3f}) m, "
          f"q0 {qpsi[0]:.2f}, q95 {qpsi[int(0.95 * (NW - 1))]:.2f}, beta_axis {100 * beta_axis:.2f} %, wall points {len(wr)}")


if __name__ == "__main__":
    main()
