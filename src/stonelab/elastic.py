"""Linear thermoelasticity on a regular 3D grid: thermal stress.

Given a temperature field (from heat.py/flow.py, or any array the same
shape), this solves for the displacement field a solid develops as it
expands or contracts thermally, and the resulting stress -- the first new
physics domain in this codebase beyond heat and fluid flow, and the one
named directly in the project's own scope ("thermal, stress, strain, and
materials workflows").

Numerics: explicit dynamic relaxation, the same all-explicit-stepper
philosophy as heat.py and flow.py. The governing equation is the transient
Navier-Cauchy equation with a thermal body-force term:

    rho * d2u/dt2 = (lambda + mu) * grad(div(u)) + mu * laplacian(u)
                    - beta * grad(T - T_ref) - damping * du/dt

where beta = (3*lambda + 2*mu) * thermal_expansion is the thermal-stress
coefficient. Stepped forward with real (if fictitious) inertia and enough
damping, this relaxes to the same equilibrium a real static thermoelastic
solve would find -- "dynamic relaxation" is a genuine, established
technique for reaching static equilibrium via explicit time integration
(used in real FEA codes), not an approximation invented for this project.
It reuses this codebase's existing CFL-limited explicit-stepper machinery
instead of requiring a new elliptic (matrix) solver for a coupled vector
system, the way pressure projection needed one for a scalar field.

Grid and array convention matches heat.py/flow.py: fields are
`(z, y, x)`-indexed arrays, and displacement/velocity are 3-tuples
`(uz, uy, ux)` / `(vz, vy, vx)` -- the component along each axis.

Boundary conditions are `fixed_mask`/`fixed_displacement`, matching
heat.py's `fixed_mask`/`fixed_temperature` naming exactly: cells there are
pinned (a clamped support). Everywhere else on the domain's outer boundary
uses a zero-*gradient* displacement ghost (`_pad`) -- the same style of
approximation flow.py uses for a NO_SLIP wall's pressure. This is a real,
known limitation, not a minor one: it is validated to be exactly correct
for a fully- or partially-clamped body (the thermal-stress-in-a-
constrained-solid problem this module is chiefly meant for), but it is
NOT a physically correct free (traction-free) surface. A largely-
unconstrained body under uniform heating should relax to exactly zero
stress; with this boundary treatment it does not (measured directly: a
spatially uniform stress field is a spurious equilibrium of the discrete
equations, so nothing ever drives it away from the wrong nonzero state a
naive `sigma = -beta*delta_T` calculation gives everywhere).

Known limitation -- a proper traction-free ghost-cell condition (the
standard explicit-elastodynamics technique, e.g. Levander 1988's imaging
method: choose ghost displacement values so centered-difference normal
and shear stress are exactly zero at each free face) was implemented and
then reverted this same pass. It fixed the zero-stress problem in the
bulk of a free face, but the three faces' ghost derivations turned out to
feed back into each other at every edge/corner, and that coupling was not
just "somewhat less accurate at edges" -- it was an active feedback loop
that reliably diverged to floating-point overflow within a few hundred
steps, at any dt, including a genuine test case as simple as a cantilever
(one face clamped, the rest truly free). Decoupling the three faces'
ghost derivations (each computed from an unmutated baseline instead of
each other's in-progress corrections) removed that specific feedback loop
but did not fix the underlying instability, and diagnosing it further
would mean either a real staggered-grid rewrite or one of the published
edge/corner-stable free-surface schemes -- both larger, separate efforts.
Scope this pass to clamped-boundary problems, which are exact and stable
(see `tests/test_elastic.py`), and treat "a genuinely free surface" the
same way `flow.py` treats "a staggered MAC grid": a real, open item, not
solved here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

VectorField = tuple[np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True)
class Elastic3DConfig:
    dx: float = 1.0
    dy: float = 1.0
    dz: float = 1.0
    dt: float = 0.01
    density: float = 1.0
    young_modulus: float = 1.0
    poisson_ratio: float = 0.3
    thermal_expansion: float = 1.0e-3
    # Artificial (Rayleigh-style) velocity damping, purely numerical: its
    # job is to dissipate the kinetic energy of the fictitious dynamics so
    # the field relaxes to static equilibrium instead of ringing forever,
    # not to model any real material damping.
    damping: float = 1.0

    def __post_init__(self) -> None:
        if self.dx <= 0 or self.dy <= 0 or self.dz <= 0:
            raise ValueError("dx, dy, dz must be positive")
        if self.dt <= 0:
            raise ValueError("dt must be positive")
        if self.density <= 0:
            raise ValueError("density must be positive")
        if self.young_modulus <= 0:
            raise ValueError("young_modulus must be positive")
        if not -1.0 < self.poisson_ratio < 0.5:
            raise ValueError("poisson_ratio must be in (-1, 0.5) for a stable isotropic material")
        if self.damping < 0:
            raise ValueError("damping must be non-negative")

    @property
    def lame_lambda(self) -> float:
        e, nu = self.young_modulus, self.poisson_ratio
        return e * nu / ((1 + nu) * (1 - 2 * nu))

    @property
    def lame_mu(self) -> float:
        e, nu = self.young_modulus, self.poisson_ratio
        return e / (2 * (1 + nu))

    @property
    def bulk_modulus(self) -> float:
        return self.lame_lambda + 2 * self.lame_mu / 3

    @property
    def thermal_stress_coefficient(self) -> float:
        """beta in sigma = C:strain - beta*(T - T_ref)*I; beta = 3*K*thermal_expansion."""

        return 3 * self.bulk_modulus * self.thermal_expansion

    @property
    def p_wave_speed(self) -> float:
        return float(np.sqrt((self.lame_lambda + 2 * self.lame_mu) / self.density))


def stable_dt_3d_elastic(
    dx: float,
    dy: float,
    dz: float,
    *,
    density: float,
    young_modulus: float,
    poisson_ratio: float,
    safety: float = 0.5,
) -> float:
    """Explicit-Euler CFL bound for the elastic wave equation.

    An elastic disturbance travels at the P-wave speed
    `sqrt((lambda+2*mu)/density)`; the standard explicit stability bound is
    `dt <= min(dx,dy,dz) / c_p`, mirroring `stable_dt_3d_flow`'s advection
    bound with the wave speed playing the role of the advection velocity.
    """

    config = Elastic3DConfig(
        dx=dx, dy=dy, dz=dz, dt=1.0, density=density,
        young_modulus=young_modulus, poisson_ratio=poisson_ratio,
    )
    if not 0 < safety <= 1:
        raise ValueError("safety must be in the range (0, 1]")
    return safety * min(dx, dy, dz) / config.p_wave_speed


class LinearThermoelastic3D:
    """Explicit dynamic-relaxation solver for linear thermoelasticity."""

    def __init__(self, config: Elastic3DConfig):
        self.config = config

    def step(
        self,
        displacement: VectorField,
        velocity: VectorField,
        *,
        temperature: np.ndarray,
        reference_temperature: float,
        fixed_mask: np.ndarray | None = None,
        fixed_displacement: VectorField | None = None,
    ) -> tuple[VectorField, VectorField]:
        """Advance one time step. Returns `(displacement, velocity)`."""

        c = self.config
        uz, uy, ux = (np.asarray(u, dtype=np.float64) for u in displacement)
        vz, vy, vx = (np.asarray(v, dtype=np.float64) for v in velocity)
        delta_t = np.asarray(temperature, dtype=np.float64) - reference_temperature

        if fixed_mask is not None:
            fixed = np.asarray(fixed_mask, dtype=bool)
            pinned = (
                fixed_displacement
                if fixed_displacement is not None
                else (np.zeros_like(uz), np.zeros_like(uy), np.zeros_like(ux))
            )
            uz, uy, ux = self._pin(uz, fixed, pinned[0]), self._pin(uy, fixed, pinned[1]), self._pin(ux, fixed, pinned[2])
            vz, vy, vx = self._pin(vz, fixed, 0.0), self._pin(vy, fixed, 0.0), self._pin(vx, fixed, 0.0)

        puz, puy, pux = self._pad(uz), self._pad(uy), self._pad(ux)
        grad_dt_z, grad_dt_y, grad_dt_x = self._gradient(delta_t)

        # grad(div(u)) via mixed second partials of the original components
        # directly, rather than divergence(u) as an intermediate scalar
        # field re-padded on its own -- see `_pad`'s docstring for why an
        # unconstrained boundary is only approximately right here.
        grad_div_z = self._d2_zz(puz) + self._d2_zy(puy) + self._d2_zx(pux)
        grad_div_y = self._d2_zy(puz) + self._d2_yy(puy) + self._d2_yx(pux)
        grad_div_x = self._d2_zx(puz) + self._d2_yx(puy) + self._d2_xx(pux)
        lap_z = self._d2_zz(puz) + self._d2_yy(puz) + self._d2_xx(puz)
        lap_y = self._d2_zz(puy) + self._d2_yy(puy) + self._d2_xx(puy)
        lap_x = self._d2_zz(pux) + self._d2_yy(pux) + self._d2_xx(pux)

        lame_sum = c.lame_lambda + c.lame_mu
        beta = c.thermal_stress_coefficient
        accel_z = (lame_sum * grad_div_z + c.lame_mu * lap_z - beta * grad_dt_z) / c.density - c.damping * vz / c.density
        accel_y = (lame_sum * grad_div_y + c.lame_mu * lap_y - beta * grad_dt_y) / c.density - c.damping * vy / c.density
        accel_x = (lame_sum * grad_div_x + c.lame_mu * lap_x - beta * grad_dt_x) / c.density - c.damping * vx / c.density

        vz_new = vz + c.dt * accel_z
        vy_new = vy + c.dt * accel_y
        vx_new = vx + c.dt * accel_x
        uz_new = uz + c.dt * vz_new
        uy_new = uy + c.dt * vy_new
        ux_new = ux + c.dt * vx_new

        if fixed_mask is not None:
            fixed = np.asarray(fixed_mask, dtype=bool)
            pinned = (
                fixed_displacement
                if fixed_displacement is not None
                else (np.zeros_like(uz), np.zeros_like(uy), np.zeros_like(ux))
            )
            uz_new, uy_new, ux_new = (
                self._pin(uz_new, fixed, pinned[0]),
                self._pin(uy_new, fixed, pinned[1]),
                self._pin(ux_new, fixed, pinned[2]),
            )
            vz_new, vy_new, vx_new = self._pin(vz_new, fixed, 0.0), self._pin(vy_new, fixed, 0.0), self._pin(vx_new, fixed, 0.0)

        return (uz_new, uy_new, ux_new), (vz_new, vy_new, vx_new)

    def stress(
        self,
        displacement: VectorField,
        *,
        temperature: np.ndarray,
        reference_temperature: float,
    ) -> dict[str, np.ndarray]:
        """Return the Cauchy stress tensor's independent components plus
        the von Mises equivalent stress, from the current displacement
        field and temperature."""

        c = self.config
        uz, uy, ux = (np.asarray(u, dtype=np.float64) for u in displacement)
        delta_t = np.asarray(temperature, dtype=np.float64) - reference_temperature

        puz, puy, pux = self._pad(uz), self._pad(uy), self._pad(ux)

        def grad(padded: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            dz = (padded[2:, 1:-1, 1:-1] - padded[:-2, 1:-1, 1:-1]) / (2 * c.dz)
            dy = (padded[1:-1, 2:, 1:-1] - padded[1:-1, :-2, 1:-1]) / (2 * c.dy)
            dx = (padded[1:-1, 1:-1, 2:] - padded[1:-1, 1:-1, :-2]) / (2 * c.dx)
            return dz, dy, dx

        duz_dz, duz_dy, duz_dx = grad(puz)
        duy_dz, duy_dy, duy_dx = grad(puy)
        dux_dz, dux_dy, dux_dx = grad(pux)

        strain_zz, strain_yy, strain_xx = duz_dz, duy_dy, dux_dx
        strain_yz = 0.5 * (duy_dz + duz_dy)
        strain_zx = 0.5 * (dux_dz + duz_dx)
        strain_xy = 0.5 * (dux_dy + duy_dx)
        trace = strain_xx + strain_yy + strain_zz

        beta = c.thermal_stress_coefficient
        thermal_term = beta * delta_t
        sigma_xx = c.lame_lambda * trace + 2 * c.lame_mu * strain_xx - thermal_term
        sigma_yy = c.lame_lambda * trace + 2 * c.lame_mu * strain_yy - thermal_term
        sigma_zz = c.lame_lambda * trace + 2 * c.lame_mu * strain_zz - thermal_term
        sigma_yz = 2 * c.lame_mu * strain_yz
        sigma_zx = 2 * c.lame_mu * strain_zx
        sigma_xy = 2 * c.lame_mu * strain_xy

        von_mises = np.sqrt(
            0.5
            * (
                (sigma_xx - sigma_yy) ** 2
                + (sigma_yy - sigma_zz) ** 2
                + (sigma_zz - sigma_xx) ** 2
                + 6 * (sigma_xy**2 + sigma_yz**2 + sigma_zx**2)
            )
        )
        return {
            "xx": sigma_xx, "yy": sigma_yy, "zz": sigma_zz,
            "yz": sigma_yz, "zx": sigma_zx, "xy": sigma_xy,
            "vonMises": von_mises,
        }

    @staticmethod
    def _pin(field_: np.ndarray, mask: np.ndarray, value) -> np.ndarray:
        out = field_.copy()
        out[mask] = value if np.isscalar(value) else np.asarray(value)[mask]
        return out

    def _pad(self, field_: np.ndarray) -> np.ndarray:
        # Zero-*gradient* ghost. This is a real, documented simplification
        # for a displacement field at an unconstrained boundary, not an
        # exact traction-free (sigma.n = 0) condition -- see the module
        # docstring's "Known limitation" section for what was tried and
        # why it was reverted, and `tests/test_elastic.py` for exactly
        # which configurations (clamped boundaries) are validated exactly
        # versus which (a body free to expand with little or no
        # constraint) are known to be off.
        return np.pad(field_, 1, mode="edge")

    def _gradient(self, scalar: np.ndarray):
        c = self.config
        p = self._pad(scalar)
        dz = (p[2:, 1:-1, 1:-1] - p[:-2, 1:-1, 1:-1]) / (2 * c.dz)
        dy = (p[1:-1, 2:, 1:-1] - p[1:-1, :-2, 1:-1]) / (2 * c.dy)
        dx = (p[1:-1, 1:-1, 2:] - p[1:-1, 1:-1, :-2]) / (2 * c.dx)
        return dz, dy, dx

    # Pure and mixed second partial derivatives of an already 1-ring-padded
    # field, evaluated over the original (unpadded) domain shape. Used to
    # build grad(div(u)) and laplacian(u) directly from the components'
    # mixed partials (see `step`'s comment) rather than through an
    # intermediate divergence(u) scalar field that would need its own
    # (unavailable, second-ring) free-surface ghost.
    def _d2_zz(self, padded: np.ndarray) -> np.ndarray:
        c = self.config
        center = padded[1:-1, 1:-1, 1:-1]
        return (padded[2:, 1:-1, 1:-1] - 2 * center + padded[:-2, 1:-1, 1:-1]) / c.dz**2

    def _d2_yy(self, padded: np.ndarray) -> np.ndarray:
        c = self.config
        center = padded[1:-1, 1:-1, 1:-1]
        return (padded[1:-1, 2:, 1:-1] - 2 * center + padded[1:-1, :-2, 1:-1]) / c.dy**2

    def _d2_xx(self, padded: np.ndarray) -> np.ndarray:
        c = self.config
        center = padded[1:-1, 1:-1, 1:-1]
        return (padded[1:-1, 1:-1, 2:] - 2 * center + padded[1:-1, 1:-1, :-2]) / c.dx**2

    def _d2_zy(self, padded: np.ndarray) -> np.ndarray:
        c = self.config
        return (
            padded[2:, 2:, 1:-1] - padded[2:, :-2, 1:-1] - padded[:-2, 2:, 1:-1] + padded[:-2, :-2, 1:-1]
        ) / (4 * c.dz * c.dy)

    def _d2_zx(self, padded: np.ndarray) -> np.ndarray:
        c = self.config
        return (
            padded[2:, 1:-1, 2:] - padded[2:, 1:-1, :-2] - padded[:-2, 1:-1, 2:] + padded[:-2, 1:-1, :-2]
        ) / (4 * c.dz * c.dx)

    def _d2_yx(self, padded: np.ndarray) -> np.ndarray:
        c = self.config
        return (
            padded[1:-1, 2:, 2:] - padded[1:-1, 2:, :-2] - padded[1:-1, :-2, 2:] + padded[1:-1, :-2, :-2]
        ) / (4 * c.dy * c.dx)
