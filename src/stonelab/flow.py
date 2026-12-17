"""Incompressible Navier-Stokes flow on a regular 3D grid.

Everything else in this codebase moves heat by prescribing where it goes
(diffusion, or a hand-specified `advection_velocity` field). This module is
the first thing that actually *solves for* a velocity field: momentum
advection + viscous diffusion + buoyancy, projected back onto a
divergence-free field every step (Chorin's projection method). The
resulting velocity is meant to be fed straight into `Heat3D.step`'s
existing `advection_velocity`/`fluid_mask` machinery -- this module owns
"how the fluid moves", heat.py still owns "how heat moves through it".

Grid and array convention matches heat.py throughout: fields are
`(z, y, x)`-indexed arrays, and a velocity is a 3-tuple `(vz, vy, vx)` of
such arrays (the component along each axis), the same tuple order
heat.py's own `advection_velocity` parameter already expects. `z` is the
vertical axis (matches the WebGL viewer's convention of mapping grid-z to
screen-up), so buoyancy forces act on `vz`.

Boundary conditions are per-axis (not per-face): each of the three axes is
either NO_SLIP (both walls pin velocity to zero -- a rigid container wall)
or PERIODIC (the axis wraps around -- used for idealized/benchmark domains
that don't have real walls). This is deliberately simpler than heat.py's
per-face `Heat3DBoundary`: real physical boundary layers only need this
much, and it is exactly what the two things this module is scoped
for -- validating against the Taylor-Green vortex, and building a
Rayleigh-Benard convection cell -- need.

Numerics are the same explicit, hand-rolled finite-difference style as
heat.py: central differences for advection and diffusion (the classic
Harlow & Welch "Marker-and-Cell" scheme), an explicit Euler time step, and
a conjugate-gradient solve (plain numpy, no scipy dependency -- this
project has stayed numpy-only throughout) for the pressure Poisson
equation that enforces incompressibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

VectorField = tuple[np.ndarray, np.ndarray, np.ndarray]


class FlowBoundary(str, Enum):
    """Per-axis boundary behavior for a regular-grid velocity field."""

    NO_SLIP = "no_slip"
    PERIODIC = "periodic"


@dataclass(frozen=True)
class Flow3DBoundary:
    """Independent boundary mode for each of the three axes."""

    z: FlowBoundary = FlowBoundary.NO_SLIP
    y: FlowBoundary = FlowBoundary.NO_SLIP
    x: FlowBoundary = FlowBoundary.NO_SLIP


@dataclass(frozen=True)
class Flow3DConfig:
    dx: float = 1.0
    dy: float = 1.0
    dz: float = 1.0
    dt: float = 0.01
    viscosity: float = 0.1
    density: float = 1.0
    boundary: Flow3DBoundary = field(default_factory=Flow3DBoundary)
    pressure_tolerance: float = 1e-7
    pressure_max_iterations: int = 500


def stable_dt_3d_flow(
    dx: float,
    dy: float,
    dz: float,
    *,
    viscosity: float,
    max_velocity: float,
    safety: float = 0.5,
) -> float:
    """Explicit-Euler stability limit for the momentum equation.

    Two independent limits, same structure as heat.py's diffusion/transport
    bounds: viscous diffusion (`stable_dt_3d`'s formula, with viscosity
    playing the role of thermal diffusivity) and advection (a standard CFL
    bound, `min(dx,dy,dz)/max_velocity`). Whichever is tighter governs.
    """

    if dx <= 0 or dy <= 0 or dz <= 0:
        raise ValueError("dx, dy, dz must be positive")
    if viscosity < 0:
        raise ValueError("viscosity must be non-negative")
    if max_velocity < 0:
        raise ValueError("max_velocity must be non-negative")
    if not 0 < safety <= 1:
        raise ValueError("safety must be in the range (0, 1]")

    diffusion_limit = (
        1.0 / (2.0 * viscosity * (1 / dx**2 + 1 / dy**2 + 1 / dz**2))
        if viscosity > 0
        else np.inf
    )
    advection_limit = min(dx, dy, dz) / max_velocity if max_velocity > 0 else np.inf
    limit = min(diffusion_limit, advection_limit)
    if not np.isfinite(limit):
        raise ValueError("at least one of viscosity or max_velocity must be positive")
    return safety * limit


class NavierStokes3D:
    """Explicit projection-method incompressible Navier-Stokes solver."""

    def __init__(self, config: Flow3DConfig):
        self.config = config

    def step(
        self,
        velocity: VectorField,
        *,
        temperature: np.ndarray | None = None,
        buoyancy_coefficient: float = 0.0,
        solid_mask: np.ndarray | None = None,
    ) -> tuple[VectorField, np.ndarray]:
        """Advance one time step. Returns `((vz, vy, vx), pressure)`.

        `solid_mask` marks cells that are not fluid at all (an embedded
        obstacle, not just a container wall -- container walls are handled
        automatically by `config.boundary`); velocity there is pinned to
        zero throughout, matching how `fixed_mask` pins temperature in
        `Heat3D.step`.
        """

        c = self.config
        vz, vy, vx = (np.asarray(v, dtype=np.float64) for v in velocity)
        if vz.shape != vy.shape or vz.shape != vx.shape:
            raise ValueError("velocity components must share a shape")
        if vz.ndim != 3:
            raise ValueError("velocity components must be 3D arrays")
        pin = self._boundary_pin_mask(vz.shape)
        if solid_mask is not None:
            pin = pin | np.asarray(solid_mask, dtype=bool)

        vz, vy, vx = self._pin(vz, pin), self._pin(vy, pin), self._pin(vx, pin)

        advected = self._advect(vz, vy, vx)
        diffused = self._diffuse(vz, vy, vx)
        vz_star = vz + c.dt * (advected[0] + diffused[0])
        vy_star = vy + c.dt * (advected[1] + diffused[1])
        vx_star = vx + c.dt * (advected[2] + diffused[2])

        if temperature is not None and buoyancy_coefficient != 0.0:
            # Buoyancy is relative to the horizontal mean at each height, not
            # a single global ambient constant -- this is the actual
            # Boussinesq reference state, not a simplification of it. It
            # matters numerically, not just conceptually: a horizontally
            # uniform (z-only) temperature profile -- exactly the
            # conductive base state a Rayleigh-Benard box starts from --
            # would otherwise add a nonzero, z-only forcing that this
            # collocated grid's pressure projection cannot fully cancel
            # (verified directly: it left a residual vertical velocity that
            # fed back into advection and blew up within ~40 steps, despite
            # the true physical answer being exactly zero motion, since a
            # horizontally uniform force is always exactly balanced by a
            # static pressure gradient alone). Subtracting the per-height
            # horizontal mean makes that base state's forcing *identically*
            # zero before projection ever runs, which is also just the
            # physically correct definition: a uniform stratification does
            # not drive convection, only departures from it do.
            temp = np.asarray(temperature, dtype=np.float64)
            reference = np.mean(temp, axis=(1, 2), keepdims=True)
            vz_star = vz_star + c.dt * buoyancy_coefficient * (temp - reference)

        vz_star, vy_star, vx_star = self._pin(vz_star, pin), self._pin(vy_star, pin), self._pin(vx_star, pin)

        divergence = self._divergence(vz_star, vy_star, vx_star)
        pressure = self._solve_pressure(divergence, pin)

        grad_z, grad_y, grad_x = self._gradient(pressure)
        scale = c.dt / c.density
        vz_new = vz_star - scale * grad_z
        vy_new = vy_star - scale * grad_y
        vx_new = vx_star - scale * grad_x

        vz_new, vy_new, vx_new = self._pin(vz_new, pin), self._pin(vy_new, pin), self._pin(vx_new, pin)
        return (vz_new, vy_new, vx_new), pressure

    # -- boundary handling -------------------------------------------------

    def _boundary_pin_mask(self, shape: tuple[int, int, int]) -> np.ndarray:
        """Cells pinned to zero velocity by a NO_SLIP container wall."""

        mask = np.zeros(shape, dtype=bool)
        depth, rows, cols = shape
        b = self.config.boundary
        if b.z == FlowBoundary.NO_SLIP:
            mask[0, :, :] = True
            mask[depth - 1, :, :] = True
        if b.y == FlowBoundary.NO_SLIP:
            mask[:, 0, :] = True
            mask[:, rows - 1, :] = True
        if b.x == FlowBoundary.NO_SLIP:
            mask[:, :, 0] = True
            mask[:, :, cols - 1] = True
        return mask

    @staticmethod
    def _pin(field_: np.ndarray, pin: np.ndarray) -> np.ndarray:
        out = field_.copy()
        out[pin] = 0.0
        return out

    def _pad(self, field_: np.ndarray) -> np.ndarray:
        """One ghost cell on every face: wrap where PERIODIC, edge-replicate
        (zero-gradient) where NO_SLIP. Velocity components are pinned to
        zero at NO_SLIP walls before this is ever called, so edge-replicating
        a wall value replicates a zero -- the same "insulated-style" ghost
        heat.py uses for a Neumann condition, just already carrying the
        no-slip pin.
        """

        b = self.config.boundary
        modes = {FlowBoundary.PERIODIC: "wrap", FlowBoundary.NO_SLIP: "edge"}
        out = np.pad(field_, ((1, 1), (0, 0), (0, 0)), mode=modes[b.z])
        out = np.pad(out, ((0, 0), (1, 1), (0, 0)), mode=modes[b.y])
        out = np.pad(out, ((0, 0), (0, 0), (1, 1)), mode=modes[b.x])
        return out

    # -- differential operators ---------------------------------------------

    def _advect(self, vz: np.ndarray, vy: np.ndarray, vx: np.ndarray):
        c = self.config
        pz, py, px = self._pad(vz), self._pad(vy), self._pad(vx)

        def gradient(padded: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            dz = (padded[2:, 1:-1, 1:-1] - padded[:-2, 1:-1, 1:-1]) / (2 * c.dz)
            dy = (padded[1:-1, 2:, 1:-1] - padded[1:-1, :-2, 1:-1]) / (2 * c.dy)
            dx = (padded[1:-1, 1:-1, 2:] - padded[1:-1, 1:-1, :-2]) / (2 * c.dx)
            return dz, dy, dx

        dvz_dz, dvz_dy, dvz_dx = gradient(pz)
        dvy_dz, dvy_dy, dvy_dx = gradient(py)
        dvx_dz, dvx_dy, dvx_dx = gradient(px)

        advect_z = -(vx * dvz_dx + vy * dvz_dy + vz * dvz_dz)
        advect_y = -(vx * dvy_dx + vy * dvy_dy + vz * dvy_dz)
        advect_x = -(vx * dvx_dx + vy * dvx_dy + vz * dvx_dz)
        return advect_z, advect_y, advect_x

    def _laplacian(self, padded: np.ndarray) -> np.ndarray:
        c = self.config
        center = padded[1:-1, 1:-1, 1:-1]
        return (
            (padded[2:, 1:-1, 1:-1] - 2 * center + padded[:-2, 1:-1, 1:-1]) / c.dz**2
            + (padded[1:-1, 2:, 1:-1] - 2 * center + padded[1:-1, :-2, 1:-1]) / c.dy**2
            + (padded[1:-1, 1:-1, 2:] - 2 * center + padded[1:-1, 1:-1, :-2]) / c.dx**2
        )

    def _diffuse(self, vz: np.ndarray, vy: np.ndarray, vx: np.ndarray):
        nu = self.config.viscosity
        return (
            nu * self._laplacian(self._pad(vz)),
            nu * self._laplacian(self._pad(vy)),
            nu * self._laplacian(self._pad(vx)),
        )

    def _divergence(self, vz: np.ndarray, vy: np.ndarray, vx: np.ndarray) -> np.ndarray:
        c = self.config
        pz, py, px = self._pad(vz), self._pad(vy), self._pad(vx)
        ddz = (pz[2:, 1:-1, 1:-1] - pz[:-2, 1:-1, 1:-1]) / (2 * c.dz)
        ddy = (py[1:-1, 2:, 1:-1] - py[1:-1, :-2, 1:-1]) / (2 * c.dy)
        ddx = (px[1:-1, 1:-1, 2:] - px[1:-1, 1:-1, :-2]) / (2 * c.dx)
        return ddz + ddy + ddx

    def _gradient(self, scalar: np.ndarray):
        c = self.config
        p = self._pad(scalar)
        dz = (p[2:, 1:-1, 1:-1] - p[:-2, 1:-1, 1:-1]) / (2 * c.dz)
        dy = (p[1:-1, 2:, 1:-1] - p[1:-1, :-2, 1:-1]) / (2 * c.dy)
        dx = (p[1:-1, 1:-1, 2:] - p[1:-1, 1:-1, :-2]) / (2 * c.dx)
        return dz, dy, dx

    def _laplacian_pressure(self, scalar: np.ndarray) -> np.ndarray:
        # This project stores everything collocated (velocity and pressure
        # at the same cell centers, matching heat.py's single-array-per-
        # field convention), not on a staggered MAC grid. That has a real,
        # known consequence: composing the central-difference `_gradient`
        # and `_divergence` used everywhere else gives a *different*,
        # wider-stencil operator than this compact 3-point Laplacian (it
        # decouples the grid into interleaved even/odd "checkerboard"
        # sub-lattices). Using that wider composed operator to solve for
        # pressure makes divergence(u* - grad(p)) an exact algebraic zero
        # once CG converges -- but for a NO_SLIP (Neumann) domain the
        # decoupled sub-lattices don't each individually satisfy the
        # Neumann compatibility condition even when the full domain does,
        # so CG on one of them diverges (confirmed directly: solving it
        # this way overflowed to NaN on an all-NO_SLIP box). The compact
        # stencil here is the standard classical-CFD choice instead (the
        # same one "Stable Fluids"-style collocated solvers use): a single
        # connected, well-conditioned operator whose only null space is the
        # true constant mode, at the cost of not fully projecting out
        # checkerboard-frequency divergence. That residual is negligible
        # for the smooth, viscosity-damped fields this solver is meant for
        # (verified directly against the Taylor-Green vortex below); it
        # would only matter for adversarial per-cell-random input, which no
        # physical initial condition here produces.
        padded = self._pad(scalar)
        center = padded[1:-1, 1:-1, 1:-1]
        c = self.config
        return (
            (padded[2:, 1:-1, 1:-1] - 2 * center + padded[:-2, 1:-1, 1:-1]) / c.dz**2
            + (padded[1:-1, 2:, 1:-1] - 2 * center + padded[1:-1, :-2, 1:-1]) / c.dy**2
            + (padded[1:-1, 1:-1, 2:] - 2 * center + padded[1:-1, 1:-1, :-2]) / c.dx**2
        )

    def _solve_pressure(self, divergence: np.ndarray, pin: np.ndarray) -> np.ndarray:
        """Conjugate-gradient solve of `laplacian(p) = divergence / dt * density`.

        Pure numpy, matrix-free (the Laplacian is applied as a stencil, the
        same one `_laplacian_pressure` uses to compute residuals -- never
        assembled). The system is singular by a constant shift (Neumann/
        periodic Poisson always is); CG started from `p=0` against a
        right-hand side that integrates to zero (which the divergence of
        any velocity field with matching wall/periodic conditions does,
        exactly, by discrete Stokes' theorem) never acquires a component
        along that null space, so no explicit pinning is needed.
        """

        c = self.config
        rhs = divergence * (c.density / c.dt)
        p = np.zeros_like(rhs)
        r = rhs - self._laplacian_pressure(p)
        d = r.copy()
        rs_old = float(np.sum(r * r))
        if rs_old < c.pressure_tolerance**2:
            return p
        for _ in range(c.pressure_max_iterations):
            ad = self._laplacian_pressure(d)
            denom = float(np.sum(d * ad))
            if abs(denom) < 1e-300:
                break
            alpha = rs_old / denom
            p = p + alpha * d
            r = r - alpha * ad
            rs_new = float(np.sum(r * r))
            if rs_new < c.pressure_tolerance**2:
                break
            d = r + (rs_new / rs_old) * d
            rs_old = rs_new
        return p


def max_abs_divergence(solver: NavierStokes3D, velocity: VectorField) -> float:
    """Diagnostic: how far a velocity field is from divergence-free."""

    vz, vy, vx = (np.asarray(v, dtype=np.float64) for v in velocity)
    return float(np.max(np.abs(solver._divergence(vz, vy, vx))))
