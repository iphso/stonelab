"""Axisymmetric two-way coupled spray condenser: cold spray, mist, fog and a
wall film in a vertical tube carrying warm, humid, mist-laden air upward.

A 1D well-mixed reduced-order model (ROM) of such a condenser (water recovery
from a cooling-tower plume, for example) assumes the tube cross-section is
perfectly mixed. It is not: the first radial mixing mode of turbulent pipe
flow decays in ~R^2 / (5.8 D_t) ~ 1-3 s, against ~1 s of gas residence in
a 1-2 m spray section. A spray on the axis cools a core while the near-wall
air bypasses it; a spray that hits the wall becomes a falling film that
keeps condensing. This module resolves that.

Gas (steady, parabolic: axial advection by the turbulent pipe profile,
radial turbulent + molecular diffusion; axial diffusion is negligible at
Peclet U L / D ~ 1e3). Transported per kg of dry air, all with one
diffusivity (turbulent Lewis number 1, molecular D = 2.4e-5 m^2/s):
    w      water vapor (kg/kg)
    h      enthalpy of air + vapor + fog liquid, J/kg dry air:
           cp_a T + w (L0 + cp_v T) + l cp_L T
    l, nf  fog liquid (kg/kg) and fog drop number (1/kg)
    N_b, M_b  mist number and liquid (per kg dry air) in each mist size bin
Temperature is diagnosed from (h, w, l). Because every exchange moves mass
and enthalpy between these variables and the liquid phases with the SAME
definitions (liquid enthalpy cp_L T, vapor L0 + cp_v T, so the latent heat
is L0 + (cp_v - cp_L) T), water and energy close by construction; the only
residual is the spray coupling's fixed-point error, reported.

  Grid: radial cells graded toward the wall so the first cell sits inside
    the viscous sublayer (y+ < 1): wall fluxes go through molecular
    diffusion, no wall function. Eddy diffusivity nu_t / Sc_t with the
    van Driest-damped mixing length of stonelab.ehd_particles.PipeFlow.
    Validated against Dittus-Boelter wall heat transfer (tests).
  Mist: Eulerian size bins advected at u - v_settle, quasi-steady drop
    temperature (Kelvin-Thomson), grows/evaporates locally; scavenged by
    the spray (impaction efficiency + image-force enhancement for charged
    collectors) using the spray density fields from the last trace.
  Fog: CCN activation where the supersaturation exceeds S_ACT (N_ccn drops
    per m^3 activated), then diffusional growth/evaporation at a finite
    rate. Radial stratification is what makes fog: mixing a cold saturated
    core with warm saturated wall air is supersaturated.
  Spray: Lagrangian parcels in 3D Cartesian (so ring nozzles and tilted
    cones are exact; statistics are axisymmetric), full inertia with
    Schiller-Naumann drag (exponential integrator: valid for any dt/tau_p),
    gravity, radial space-charge field of the spray cloud (Gauss's law per
    slice: exact for a long cloud in a grounded tube) plus the image force
    at the wall, turbulent dispersion as a drift-diffusion walk with the
    Csanady crossing-trajectory reduction D_p = D_t / sqrt(1 + (v_rel /
    u')^2) and its Ito drift. Drop temperature by an exponential
    integrator toward the quasi-steady wet-bulb state (as in the ROM).
  Coupling: PSI-cell. The trace accumulates, per gas cell, the spray's
    exchange CONDUCTANCES (kg/s per unit humidity difference, W/K) and
    conductance-weighted surface states; the gas march applies them
    implicitly (the gas relaxes toward the drop surface state and cannot
    overshoot it -- the failure mode of lagged explicit sources the ROM hit).
    Under-relaxed, with common random numbers so the fixed point is
    deterministic.
  Wall film: deposited spray + condensate flows down the wall; a film/wall
    cell balance (deposited enthalpy, gas-side sensible + latent flux,
    optional heat loss to ambient through a conductance U) sets the wall
    temperature, which is the gas march's Dirichlet wall state where wet.

What is prescribed and NOT solved (reported as validity numbers):
  - the gas velocity: the 1/7-power pipe profile, unperturbed by the
    spray's drag. `momentum_number` = spray drag pressure / (0.5 rho U^2);
    >~1 means the spray would reorganize the flow (entrainment, reverse
    flow) and the profile assumption fails.
  - spray-generated turbulence (none), coalescence and breakup (none).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import runstore

# --- constants (textbook values, the same as the 1D well-mixed ROM's) ----------
P_ATM = 101325.0
R_D, R_V, R_U = 287.05, 461.5, 8.314
M_W = 0.018015
CP_A, CP_V, CP_L = 1006.0, 1860.0, 4186.0
L0 = 2.501e6                       # latent heat at 0 C; L(T) = L0 + (cp_v - cp_L) T keeps enthalpy exact
RHO_L = 998.0
EPS0 = 8.854e-12
EPS_R_W = 80.0
G = 9.81
MU_G = 1.81e-5
K_G = 0.026
PR, SC = 0.71, 0.60
D_MOL = 2.4e-5                      # molecular diffusivity used for heat AND vapor (Le = 1)
SC_T = 0.85                         # turbulent Schmidt/Prandtl number
KAPPA = 0.41
E_BREAKDOWN_V_M = 2.4e6
S_ACT = 3e-3                        # CCN activation supersaturation -- named, uncalibrated
R_FOG0 = 0.5e-6                     # radius of a freshly activated fog drop
CSANADY_BETA = 1.0
PUMP_EFF = 0.6
NOZZLE_CD = 0.85                    # default nozzle velocity coefficient v0 / sqrt(2 dp / rho_l), used to get the pump
                                    # pressure from the launch speed. Kept for reproducibility of the plain tiers;
                                    # measured on pressure-swirl atomizers at our flows: 0.62-0.72 (Tokgoz 2019, MSc
                                    # METU, atomizer A-1, |V|max / sqrt(2 dP / rho) at Q1-Q3; validation/tokgoz2019/
                                    # data.json) -- set TowerConfig / CFDConfig nozzle_cd (0.67 = mid-range) to use it.
NOZZLE_CD_TOKGOZ2019 = 0.67


def p_sat(T_C):
    T_C = np.clip(np.asarray(T_C, dtype=float), -60.0, 150.0)
    return 611.21 * np.exp((18.678 - T_C / 234.5) * (T_C / (257.14 + T_C)))


def dp_sat_dT(T_C):
    h = 1e-3
    return (p_sat(T_C + h) - p_sat(T_C - h)) / (2 * h)


def latent(T_C):
    return L0 + (CP_V - CP_L) * np.asarray(T_C, float)


def w_from_pv(pv):
    return 0.622 * pv / (P_ATM - pv)


def pv_from_w(w):
    return w * P_ATM / (0.622 + w)


def rho_dry(T_C, w):
    return (P_ATM - pv_from_w(w)) / (R_D * (np.asarray(T_C, float) + 273.15))


def surface_tension(T_C):
    return 0.0756 - 1.4e-4 * np.asarray(T_C, float)


def vapor_diffusivity(T_C):
    return 2.11e-5 * ((np.asarray(T_C, float) + 273.15) / 273.15) ** 1.94


def kelvin_thomson(a, q, T_C):
    term = 2 * surface_tension(T_C) / a - (1 - 1 / EPS_R_W) * q ** 2 / (32 * np.pi ** 2 * EPS0 * a ** 4)
    return np.exp(np.clip(M_W / (RHO_L * R_U * (np.asarray(T_C, float) + 273.15)) * term, -5.0, 5.0))


def rayleigh_charge(a, T_C):
    return 8 * np.pi * np.sqrt(EPS0 * surface_tension(T_C) * a ** 3)


def cunningham(a):
    kn = 0.066e-6 / a
    return 1 + kn * (1.257 + 0.4 * np.exp(-1.1 / kn))


def terminal_velocity(a, rho_g=1.15):
    v = 2 * RHO_L * G * a ** 2 / (9 * MU_G)
    for _ in range(10):
        re = rho_g * v * 2 * a / MU_G
        v = 2 * RHO_L * G * a ** 2 / (9 * MU_G * (1 + 0.15 * re ** 0.687))
    return v


def h_moist(T, w, l=0.0):
    return CP_A * T + w * (L0 + CP_V * T) + l * CP_L * T


def T_from_h(h, w, l=0.0):
    return (h - w * L0) / (CP_A + w * CP_V + l * CP_L)


def transfer_numbers(a, v_rel, rho_g):
    re = rho_g * np.abs(v_rel) * 2 * a / MU_G
    s = 0.6 * np.sqrt(re)
    return 2 + s * PR ** (1 / 3), 2 + s * SC ** (1 / 3)


def drop_rates(a, q, T_d, T_g, w, rho_g, nu, sh):
    """dm/dt (kg/s, + = condensation) and convective heat into the drop (W)."""
    D = vapor_diffusivity(T_g)
    rv_inf = pv_from_w(w) / (R_V * (T_g + 273.15))
    rv_s = p_sat(T_d) * kelvin_thomson(a, q, T_d) / (R_V * (T_d + 273.15))
    return 2 * np.pi * a * sh * D * (rv_inf - rv_s), 2 * np.pi * a * nu * K_G * (T_g - T_d)


def wet_bulb(a, q, T_g, w, rho_g, nu, sh, iters=6, T0=None):
    """Quasi-steady drop temperature: convective heat in = latent heat out,
    with Kelvin-Thomson. Newton, vectorized; T0 is an optional warm start."""
    D = vapor_diffusivity(T_g)
    rv_inf = pv_from_w(w) / (R_V * (T_g + 273.15))
    T_d = (np.asarray(T_g, float) - 0.5 + 0 * a) if T0 is None else np.asarray(T0, float).copy()
    for _ in range(iters):
        Tk = T_d + 273.15
        kt = kelvin_thomson(a, q, T_d)
        rv_s = p_sat(T_d) * kt / (R_V * Tk)
        drv = dp_sat_dT(T_d) * kt / (R_V * Tk) - rv_s / Tk
        f = nu * K_G * (T_g - T_d) + latent(T_d) * sh * D * (rv_inf - rv_s)
        df = -nu * K_G - latent(T_d) * sh * D * drv
        T_d = T_d - f / df
    return T_d


def w_sat(T_C):
    return w_from_pv(p_sat(T_C))


# ---------------------------------------------------------------------------
# Drop model "as_conduction" (spray_cfd CFDConfig.drop_model): Abramzon &
# Sirignano (1989) film model with Stefan flow, and finite liquid conductivity
# with internal circulation (A&S's effective conductivity). The default "ranz"
# path above is untouched.
# ---------------------------------------------------------------------------

def k_liquid(T_C):
    T = np.asarray(T_C, float)
    return 0.5706 + 1.756e-3 * T - 6.46e-6 * T * T


def mu_liquid(T_C):
    return 2.414e-5 * 10 ** (247.8 / (np.asarray(T_C, float) + 133.15))


def _ln1p_over(B):
    """log(1 + B) / B, = 1 at B = 0."""
    B = np.asarray(B, float)
    small = np.abs(B) < 1e-6
    Bs = np.where(small, 1.0, B)
    return np.where(small, 1 - 0.5 * B, np.log1p(Bs) / Bs)


def _film_F(B):
    """A&S film-thickness correction F(B) = (1 + B)^0.7 ln(1 + B) / B."""
    return (1 + np.asarray(B, float)) ** 0.7 * _ln1p_over(B)


def film_as(a, q, v_rel, rho_g, T_d, T_g, w, nu0, sh0):
    """Abramzon-Sirignano film model, as effective (nu, sh) for drop_rates /
    wet_bulb (which take the dilute vapor-density drive), plus the internal-
    circulation factor chi of A&S's effective liquid conductivity.

    B_M = (Y_s - Y_inf) / (1 - Y_s) at the drop's surface state (its mean
    temperature at the step's start: Bi/5 < 0.1 between surface and mean here);
    Sh* = 2 + (Sh0 - 2) / F(B_M); the mass rate 2 pi a rho D Sh* ln(1 + B_M) is
    the dilute rate times ln(1 + B_M) / (B_M (1 - Y_s)). Heat: B_T = (1 + B_M)^phi
    - 1, phi = (cp_v / cp_g)(Sh* / Nu*) / Le, Nu* = 2 + (Nu0 - 2) / F(B_T), and
    the surface conduction is Nu* ln(1 + B_T) / B_T times the plain one. B < 0
    (condensation) raises both. chi = 1.86 + 0.86 tanh(2.225 log10(Pe_l / 30)),
    from the Hill's-vortex surface speed u_s = dU (mu_g / mu_l) Re C_F / 32,
    C_F = 12.69 Re^(-2/3) / (1 + B_T)."""
    T_d = np.asarray(T_d, float)
    pv_s = p_sat(T_d) * kelvin_thomson(a, q, T_d)
    Ys = 0.622 * pv_s / (P_ATM - 0.378 * pv_s)
    Yi = np.asarray(w, float) / (1 + np.asarray(w, float))
    BM = np.maximum((Ys - Yi) / (1 - Ys), -0.9)
    sh_s = 2 + (sh0 - 2) / _film_F(BM)
    cp_g = (CP_A + np.asarray(w, float) * CP_V) / (1 + np.asarray(w, float))
    le = SC / PR
    nu_s = nu0 + 0 * BM
    for _ in range(2):
        BT = np.maximum((1 + BM) ** (CP_V / cp_g * sh_s / nu_s / le) - 1, -0.9)
        nu_s = 2 + (nu0 - 2) / _film_F(BT)
    BT = np.maximum((1 + BM) ** (CP_V / cp_g * sh_s / nu_s / le) - 1, -0.9)
    re = rho_g * np.abs(v_rel) * 2 * a / MU_G
    mul = mu_liquid(T_d)
    us = np.abs(v_rel) * (MU_G / mul) * 12.69 * np.maximum(re, 1e-30) ** (1 / 3) / (1 + BT) / 32
    pe = 2 * a * us * RHO_L * CP_L / k_liquid(T_d)
    chi = 1.86 + 0.86 * np.tanh(2.225 * np.log10(np.maximum(pe, 1e-30) / 30))
    return nu_s * _ln1p_over(BT), sh_s * _ln1p_over(BM) / (1 - Ys), chi


# the sphere's slowest conduction mode against a convective surface: f(Bi) =
# 3 Bi / lambda_1^2, 1 - lambda_1 cot(lambda_1) = Bi; rational fit, max rel.
# error 1.2e-4 on [0, 1000], exact limits 1 + Bi/5 and 3(Bi + 2)/pi^2
_FB = (0.38955552, 0.15633566, 0.0620311)


def conduction_lag(Bi):
    """f(Bi) - 1: the drop's thermal time with internal conduction is
    (1 + lag) times the gas-side one; its surface sits at
    (T_mean + lag T_eq) / (1 + lag) (parabolic profile, slowest mode)."""
    c1, c2, c3 = _FB
    b = np.asarray(Bi, float)
    return (1 + (c1 + 0.2) * b + c2 * b * b + 3 / np.pi ** 2 * c3 * b ** 3) / (1 + c1 * b + c3 * b * b) - 1


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class Injector:
    """A nozzle (r_ring = 0: on the axis) or a ring of nozzles at radius
    r_ring, treated as a continuous ring source. The cone axis points down
    (axis_angle_deg = 0), tilted toward the tube axis by axis_angle_deg (a
    wall ring spraying inward-and-down), or up (180)."""

    z: float
    flow_kg_s: float
    T_C: float
    d_mmd: float                  # mass-median diameter, m
    gsd: float = 1.5
    v0: float = 10.0
    cone_half_angle_deg: float = 30.0
    r_ring: float = 0.0
    axis_angle_deg: float = 0.0
    q_frac_rayleigh: float = 0.0
    polarity: int = 1


@dataclass
class Inlet:
    U: float                      # bulk velocity, m/s
    T_C: float
    RH: float
    lwc_kg_m3: float
    mist_mmd: float               # m
    mist_gsd: float
    ccn_per_m3: float = 3e8


@dataclass
class TowerConfig:
    nr: int = 28
    dz: float = 0.01
    dr_wall: float = 5e-5
    growth: float = 1.3
    n_mist_bins: int = 6
    n_spray_bins: int = 6
    n_per_bin: int = 250
    outer_iters: int = 14
    min_iters: int = 4
    relax: float = 0.5
    tol: float = 2e-4
    seed: int = 0
    cfl: float = 0.5
    dt_max: float = 0.01
    t_max: float = 30.0
    max_steps: int = 40000
    wall_U: float = 0.0           # W/m^2K from the wall/film to ambient
    T_amb: float = 25.0
    nozzle_cd: float = NOZZLE_CD  # nozzle velocity coefficient for the pump pressure (see NOZZLE_CD)
    mist_scavenge_fate: bool = True  # BUG FIX (default on): mist scavenged by spray follows its collectors' fate,
                                  # split by each spray class's fate fractions in the last trace -- the part on drops
                                  # leaving the top is outlet water (and corona handoff), the part on drops that
                                  # evaporate returns to vapour. False: the old separate liquid sink.


def graded_radial_faces(R, nr, dr_wall, growth):
    """nr cells: geometric from the wall inward until the cell reaches the
    uniform core size that fills the rest. When nr cells growing by `growth`
    from dr_wall cannot reach R (the legacy coarse presets: nr 20 from 6e-5 at 1.35
    sums to 0.07 m against R ~ 0.2 m), the whole series is rescaled to fill R
    instead: the wall cell comes out larger than dr_wall (x2.9 there) and there
    is no uniform core -- the axis cell is ~R/4. Kept as is (stored results
    reproduce); core_graded_radial_faces resolves the core (CFDConfig.dr_core)."""
    for _ in range(60):
        widths = [dr_wall]
        while len(widths) < nr:
            widths.append(widths[-1] * growth)
        widths = np.array(widths)
        # cap: cells may not exceed the uniform size of what remains
        for k in range(nr):
            rest = R - widths[:k].sum()
            cap = rest / (nr - k)
            if widths[k] > cap:
                widths[k:] = cap
                break
        if abs(widths.sum() - R) < 1e-12 * R:
            break
        widths *= R / widths.sum()
    edges = R - np.concatenate([[0], np.cumsum(widths)])
    return np.sort(np.clip(edges, 0, R))


def core_graded_radial_faces(R, dr_wall, growth, dr_core):
    """Radial faces that resolve the core as well as the wall: the first cell is exactly dr_wall,
    widths grow geometrically by `growth` while below the core width, and the rest of the radius
    is filled with uniform cells of width ~dr_core (adjusted down so they tile R exactly). The
    cell count follows from the three lengths (graded_radial_faces fixes it instead and, when
    the geometric series from dr_wall cannot reach R in nr cells, rescales the whole series:
    the wall cell then grows and the axis cell ends up ~R/4 wide on the legacy coarse presets)."""
    widths = [float(dr_wall)]
    while widths[-1] * growth < dr_core and sum(widths) + widths[-1] * growth < R:
        widths.append(widths[-1] * growth)
    rest = R - sum(widths)
    n_core = max(1, int(np.ceil(rest / dr_core - 1e-9)))
    widths += [rest / n_core] * n_core
    edges = R - np.concatenate([[0], np.cumsum(widths)])
    edges[-1] = 0.0
    return np.sort(np.clip(edges, 0, R))


class TubeFlow:
    """Turbulent pipe flow, bulk U, radius R: 1/7-power mean profile matched
    to the linear sublayer u+ = y+, van Driest-damped mixing-length eddy
    viscosity kappa u* y (1 - y/R) (1 - e^{-y+/26})^2 (as
    stonelab.ehd_particles.PipeFlow), friction velocity from Blasius."""

    def __init__(self, U, R, nu=1.6e-5):
        self.U, self.R, self.nu = U, R, nu
        re = U * 2 * R / nu
        f = 0.316 * re ** -0.25 if re > 4000 else 64 / max(re, 1.0)
        self.u_star = U * np.sqrt(f / 8)
        self.U_max = U * 60 / 49

    def u(self, r):
        y = np.clip(self.R - np.asarray(r, float), 0, self.R)
        return np.minimum(self.U_max * (y / self.R) ** (1 / 7), self.u_star ** 2 * y / self.nu)

    def nu_t(self, r):
        y = np.clip(self.R - np.asarray(r, float), 0, self.R)
        yp = y * self.u_star / self.nu
        return KAPPA * self.u_star * y * (1 - y / self.R) * (1 - np.exp(-yp / 26)) ** 2

    def u_rms(self, r):
        """Radial velocity fluctuation, ~0.8 u* in the core (pipe-flow data)."""
        return 0.8 * self.u_star + 0 * np.asarray(r, float)


def lognormal_bins(mmd, gsd, n):
    from scipy.stats import norm
    qs = (np.arange(n) + 0.5) / n
    return mmd * np.exp(np.log(max(gsd, 1 + 1e-6)) * norm.ppf(qs))  # diameters, equal mass per bin


def thomas(a, b, c, d):
    """Batched tridiagonal solve along the last axis: a sub, b diag, c super."""
    n = b.shape[-1]
    cp = np.zeros_like(b)
    dp = np.zeros_like(d)
    cp[..., 0] = c[..., 0] / b[..., 0]
    dp[..., 0] = d[..., 0] / b[..., 0]
    for i in range(1, n):
        m = b[..., i] - a[..., i] * cp[..., i - 1]
        cp[..., i] = c[..., i] / m
        dp[..., i] = (d[..., i] - a[..., i] * dp[..., i - 1]) / m
    x = np.zeros_like(d)
    x[..., -1] = dp[..., -1]
    for i in range(n - 2, -1, -1):
        x[..., i] = dp[..., i] - cp[..., i] * x[..., i + 1]
    return x


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

@dataclass
class TowerResult:
    ok: bool
    outlet: dict
    fates: dict
    diag: dict
    handoff: dict
    fields: dict = field(default_factory=dict)


class SprayTower:
    def __init__(self, R, L_spray, L_total, inlet: Inlet, injectors, cfg: TowerConfig = TowerConfig()):
        self.R, self.Ls, self.L = R, L_spray, L_total
        self.inlet, self.inj, self.cfg = inlet, list(injectors), cfg
        c = cfg
        self.rf = graded_radial_faces(R, c.nr, c.dr_wall, c.growth)
        self.rc = 0.5 * (self.rf[1:] + self.rf[:-1])
        self.nr = len(self.rc)
        self.nz = int(np.ceil(L_total / c.dz))
        self.dz = L_total / self.nz
        self.zf = np.linspace(0, L_total, self.nz + 1)
        self.zc = 0.5 * (self.zf[1:] + self.zf[:-1])
        self.ring = np.pi * (self.rf[1:] ** 2 - self.rf[:-1] ** 2)
        self.vol = self.ring[:, None] * self.dz
        self.flow = TubeFlow(inlet.U, R)
        fl = self.flow
        # face velocity-weighted ring flows (dry air kg/s per ring), normalized to the bulk flow
        rr = np.linspace(0, R, 4001)
        self.T_in = inlet.T_C
        self.w_in = w_from_pv(inlet.RH * p_sat(inlet.T_C))
        self.rho_d_in = float(rho_dry(self.T_in, self.w_in))
        self.mdot_air = self.rho_d_in * inlet.U * np.pi * R ** 2
        u_ring = np.array([np.trapezoid(fl.u(rr[(rr >= a) & (rr <= b)]) * rr[(rr >= a) & (rr <= b)],
                                        rr[(rr >= a) & (rr <= b)]) * 2 * np.pi if b - a > 8e-4 * R
                           else fl.u(0.5 * (a + b)) * np.pi * (b * b - a * a)
                           for a, b in zip(self.rf[:-1], self.rf[1:])])
        self.Gr = self.mdot_air * u_ring / u_ring.sum()          # kg dry air / s through each ring
        self.u_c = self.Gr / (self.rho_d_in * self.ring)          # cell axial velocity consistent with Gr
        # diffusive conductances per unit length (kg/s/m per unit scalar difference)
        D_face = D_MOL + fl.nu_t(self.rf[1:-1]) / SC_T
        self.k_face = 2 * np.pi * self.rf[1:-1] * self.rho_d_in * D_face / np.diff(self.rc)
        self.k_wall = 2 * np.pi * R * self.rho_d_in * D_MOL / (R - self.rc[-1])
        D_face_p = fl.nu_t(self.rf[1:-1]) / SC_T + 1e-9            # drops: no molecular diffusion
        self.k_face_p = 2 * np.pi * self.rf[1:-1] * self.rho_d_in * D_face_p / np.diff(self.rc)
        # mist bins
        dm = lognormal_bins(inlet.mist_mmd, inlet.mist_gsd, c.n_mist_bins) if inlet.lwc_kg_m3 > 0 else np.zeros(0)
        self.mist_d0 = dm
        self.mist_m0 = RHO_L * np.pi * dm ** 3 / 6
        lwc_per_kg = inlet.lwc_kg_m3 / self.rho_d_in               # kg liquid / kg dry air
        self.mist_N0 = (lwc_per_kg / max(len(dm), 1)) / np.maximum(self.mist_m0, 1e-300)
        self.ns = c.n_spray_bins
        self.spray_d0 = [lognormal_bins(j.d_mmd, j.gsd, self.ns) for j in self.inj]

    # -- gas march -------------------------------------------------------------
    def march(self, sp, wall):
        """Upward march of the gas + mist + fog against frozen spray fields
        `sp` (per-cell conductances etc.) and wall state `wall`. Returns
        fields and per-z wall fluxes."""
        nr, nz, nb = self.nr, self.nz, len(self.mist_d0)
        inl = self.inlet
        w = np.full(nr, self.w_in)
        l = np.zeros(nr)
        nf = np.zeros(nr)
        h = h_moist(self.T_in, self.w_in) + 0 * w
        N = np.tile(self.mist_N0[:, None], (1, nr))
        M = np.tile((self.mist_N0 * self.mist_m0)[:, None], (1, nr))
        HM = M * CP_L * self.T_in            # mist enthalpy per kg dry air (outside h)
        F = {k: np.zeros((nr, nz)) for k in ("T", "w", "l", "S", "rho_d", "u")}
        F["mist_M"] = np.zeros((nb, nr, nz))
        F["mist_N"] = np.zeros((nb, nr, nz))
        wall_vap = np.zeros(nz)    # kg/s vapor INTO the wall/film from the gas
        wall_E = np.zeros(nz)      # W of enthalpy into the wall/film from the gas
        scav = np.zeros(nz)        # kg/s mist liquid scavenged by spray
        scav_E = np.zeros(nz)
        # cfg.mist_scavenge_fate: the scavenged mist split by its collectors' fate, per spray class (sp["f_top"],
        # sp["f_evap"]: each class's top / evaporated mass fraction in the last trace)
        n_cls = sp["coll_n"].shape[0]
        fate = self.cfg.mist_scavenge_fate and "f_top" in sp
        scav_top = np.zeros(nz)
        scav_top_E = np.zeros(nz)
        scav_top_cls = np.zeros(n_cls)
        scav_ev = np.zeros(nz)
        scav_ev_E = np.zeros(nz)
        spray_vap = np.zeros(nz)   # kg/s vapor gained by the gas from spray (gas-side)
        handoff = None
        Gr = self.Gr
        kf, kfp = self.k_face * self.dz, self.k_face_p * self.dz
        ccn = inl.ccn_per_m3 / self.rho_d_in
        vs = terminal_velocity(np.maximum((M / np.maximum(N, 1e-300) / (RHO_L * 4 / 3 * np.pi)) ** (1 / 3), 1e-9))
        for k in range(nz):
            T = T_from_h(h, w, l)
            # ---- implicit transport step for (w, h, l, nf, N_b, M_b)
            A, Aws = sp["A"][:, k], sp["Aws"][:, k]
            B, BTd = sp["B"][:, k], sp["BTd"][:, k]
            cpm = CP_A + w * CP_V + l * CP_L
            sub = np.zeros(nr)
            sup = np.zeros(nr)
            sub[1:] = -kf
            sup[:-1] = -kf
            diag = Gr.copy()
            diag[1:] += kf
            diag[:-1] += kf
            # wall: Dirichlet through the sublayer where wet/condensing, else adiabatic
            kw = self.k_wall * self.dz if wall["active"][k] else 0.0
            w_wall, h_wall = wall["w"][k], h_moist(wall["T"][k], wall["w"][k])
            # vapor
            dw = diag.copy()
            dw[-1] += kw
            dw += A
            rhs = Gr * w + A * np.where(A > 0, Aws / np.maximum(A, 1e-300), 0.0)
            rhs[-1] += kw * w_wall
            w_new = thomas(sub, dw, sup, rhs)
            S_v = A * np.where(A > 0, Aws / np.maximum(A, 1e-300), 0.0) - A * w_new   # kg/s vapor from spray to gas
            Td_bar = np.where(B > 0, BTd / np.maximum(B, 1e-300), T)
            Tx = np.where(S_v > 0, Td_bar, T)
            # enthalpy: sensible B (Td - T(h)) implicit through T = (h - w L0)/cpm
            dh = diag.copy()
            dh[-1] += kw
            dh += B / cpm
            rhs = Gr * h + B * (Td_bar + w_new * L0 / cpm) + S_v * (L0 + CP_V * Tx)
            rhs[-1] += kw * h_wall
            h_new = thomas(sub, dh, sup, rhs)
            wall_vap[k] = kw * (w_new[-1] - w_wall)
            wall_E[k] = kw * (h_new[-1] - h_wall)
            spray_vap[k] = S_v.sum()
            # fog: transported with the gas, no wall flux (no Brownian deposition in the sublayer)
            dpart = Gr.copy()
            dpart[1:] += kf
            dpart[:-1] += kf
            l_new = thomas(sub, dpart, sup, Gr * l)
            nf_new = thomas(sub, dpart, sup, Gr * nf)
            # mist: advected at u - v_settle, turbulent diffusion only, zero wall flux
            if nb:
                fs = np.clip(1 - vs / np.maximum(self.u_c[None, :], 1e-6), 0.2, 1.0)
                Gm = Gr[None, :] * fs
                subp = np.zeros((nb, nr))
                supp = np.zeros((nb, nr))
                subp[:, 1:] = -kfp
                supp[:, :-1] = -kfp
                dm_ = Gm.copy()
                dm_[:, 1:] += kfp
                dm_[:, :-1] += kfp
                N = thomas(subp, dm_, supp, Gm * N)
                M = thomas(subp, dm_, supp, Gm * M)
                HM = thomas(subp, dm_, supp, Gm * HM)
            w, h, l, nf = w_new, h_new, np.maximum(l_new, 0.0), np.maximum(nf_new, 0.0)
            # ---- local microphysics over the cell residence time
            rho_d = rho_dry(T_from_h(h, w, l), w)
            t_res = self.dz / np.maximum(self.u_c, 1e-4)
            if nb:
                # scavenging by spray collectors (first-order, exact decay)
                Ksc, Kc = self._scavenge_rate(sp, k, M, N, per_class=fate)
                dec = np.exp(-Ksc * t_res[None, :])
                lost = M * (1 - dec)
                lost_E = HM * (1 - dec)
                scav[k] = float((lost * Gr[None, :] * fs).sum())
                scav_E[k] = float((lost_E * Gr[None, :] * fs).sum())
                N, M, HM = N * dec, M * dec, HM * dec   # mist enthalpy is outside h: it leaves with the mist
                if fate and np.any(Ksc > 0):
                    # share of each cell's capture by class c: Kc / Ksc (the capture is linear in the collectors)
                    sh = np.where(Ksc[None] > 0, Kc / np.maximum(Ksc[None], 1e-300), 0.0)       # (n_cls, nb, nr)
                    G_ = (Gr[None, :] * fs)[None]
                    top_c = (sh * sp["f_top"][:, None, None] * lost[None] * G_).sum(axis=(1, 2))
                    scav_top_cls += top_c
                    scav_top[k] = float(top_c.sum())
                    scav_top_E[k] = float((sh * sp["f_top"][:, None, None] * lost_E[None] * G_).sum())
                    # caught by drops that then evaporate: the water returns to vapour (here, at the capture
                    # height), its liquid enthalpy into h -- the latent heat is taken from the gas
                    fe = (sh * sp["f_evap"][:, None, None]).sum(axis=0)                           # (nb, nr)
                    if np.any(fe > 0):
                        dw = (fe * lost * fs).sum(axis=0)          # kg vapour / kg dry air
                        dhv = (fe * lost_E * fs).sum(axis=0)
                        w = w + dw
                        h = h + dhv
                        scav_ev[k] = float((dw * Gr).sum())
                        scav_ev_E[k] = float((dhv * Gr).sum())
            h, w, l, nf, M, HM = self._microphysics(h, w, l, nf, N, M, HM, rho_d, t_res, ccn)
            Tn = T_from_h(h, w, l)
            vs = terminal_velocity(np.maximum((M / np.maximum(N, 1e-300) / (RHO_L * 4 / 3 * np.pi)) ** (1 / 3), 1e-9)) if nb else vs
            F["T"][:, k], F["w"][:, k], F["l"][:, k] = Tn, w, l
            F["S"][:, k] = w / w_sat(Tn)
            F["rho_d"][:, k] = rho_dry(Tn, w)
            if nb:
                F["mist_M"][:, :, k], F["mist_N"][:, :, k] = M, N
            if handoff is None and self.zf[k + 1] >= self.Ls - 1e-12:
                handoff = self._handoff_state(w, h, l, nf, N, M, HM, vs)
        fs = np.clip(1 - vs / np.maximum(self.u_c[None, :], 1e-6), 0.2, 1.0) if nb else None
        out = dict(w=w, h=h, l=l, nf=nf, N=N, M=M, HM=HM, fs=fs)
        return F, out, dict(wall_vap=wall_vap, wall_E=wall_E, scav=scav, scav_E=scav_E, spray_vap=spray_vap,
                            scav_top=scav_top, scav_top_E=scav_top_E, scav_top_cls=scav_top_cls, scav_ev=scav_ev,
                            scav_ev_E=scav_ev_E, scav_fate=fate), handoff

    def _handoff_state(self, w, h, l, nf, N, M, HM, vs):
        nb = N.shape[0]
        fs = np.clip(1 - vs / np.maximum(self.u_c[None, :], 1e-6), 0.2, 1.0) if nb else np.zeros((0, self.nr))
        return dict(w=w.copy(), h=h.copy(), l=l.copy(), nf=nf.copy(), N=N.copy(), M=M.copy(), fs=fs.copy(),
                    HM=HM.copy())

    def _scavenge_rate(self, sp, k, M, N, per_class=False):
        """1/s loss rate of each mist bin in each radial cell to spray drops: K (nb, nr) and, with
        per_class, each spray class's part of it (n_cls, nb, nr; else None)."""
        nb = M.shape[0]
        K = np.zeros((nb, self.nr))
        Kc = np.zeros((sp["coll_n"].shape[0], nb, self.nr)) if per_class else None
        a_m = (M / np.maximum(N, 1e-300) / (RHO_L * 4 / 3 * np.pi)) ** (1 / 3)
        for c in range(sp["coll_n"].shape[0]):
            n_c = sp["coll_n"][c][:, k]
            if not np.any(n_c > 0):
                continue
            vrel = np.where(n_c > 0, sp["coll_v"][c][:, k] / np.maximum(n_c, 1e-300), 0.0)
            a_c = sp["coll_a"][c]
            q2 = np.where(n_c > 0, sp["coll_q2"][c][:, k] / np.maximum(n_c, 1e-300), 0.0)
            vr = np.maximum(vrel[None, :], 1e-3)
            stk = RHO_L * (2 * a_m) ** 2 * vr / (18 * MU_G * 2 * a_c)
            e_imp = (stk / (stk + 0.25)) ** 2
            kim = q2[None, :] * a_m ** 2 * cunningham(a_m) / (3 * np.pi ** 2 * EPS0 * MU_G * (2 * a_c) ** 5 * vr)
            e = np.minimum(e_imp + np.minimum((15 * np.pi / 8 * kim) ** 0.4, 1.0), 1.0)
            kc = n_c[None, :] * e * np.pi * (a_c + a_m) ** 2 * vr
            K += kc
            if per_class:
                Kc[c] = kc
        return K, Kc

    def _microphysics(self, h, w, l, nf, N, M, HM, rho_d, t_res, ccn):
        """Mist + fog condensation/evaporation over each cell's residence
        time, conserving water (w + l + sum M) and enthalpy (h + mist
        enthalpy) exactly. Substeps bounded by the vapor relaxation time."""
        nb = N.shape[0]
        t_left = t_res.copy()
        for _ in range(64):
            if np.all(t_left <= 0):
                break
            T = T_from_h(h, w, l)
            S = w / w_sat(T)
            act = (S > 1 + S_ACT) & (nf < ccn)
            nf = np.where(act, ccn, nf)
            # fog radius from its liquid; fog that has evaporated releases its CCN
            r_f = np.where(nf > 0, np.maximum((3 * l / (4 * np.pi * RHO_L * np.maximum(nf, 1e-300))) ** (1 / 3), R_FOG0), R_FOG0)
            D = vapor_diffusivity(T)
            lam = nf * 4 * np.pi * r_f * D * rho_d
            if nb:
                a_m = np.maximum((M / np.maximum(N, 1e-300) / (RHO_L * 4 / 3 * np.pi)) ** (1 / 3), 1e-8)
                vt = terminal_velocity(a_m)
                nu, sh = transfer_numbers(a_m, vt, rho_d)
                Td_m = wet_bulb(a_m, 0.0, T[None, :], w[None, :], rho_d[None, :], nu, sh, iters=4)
                lam = lam + (N * 2 * np.pi * a_m * sh * D[None, :] * rho_d[None, :]).sum(axis=0)
            dt = np.minimum(t_left, 0.25 / np.maximum(lam, 1e-12))
            dt = np.where(t_left > 0, dt, 0.0)
            # fog growth at quasi-steady T ~ T (tiny drops, Sh = Nu = 2)
            Tf = wet_bulb(r_f, 0.0, T, w, rho_d, 2.0, 2.0, iters=4)
            mf, _ = drop_rates(r_f, 0.0, Tf, T, w, rho_d, 2.0, 2.0)
            dl = np.where(nf > 0, nf * mf * dt, 0.0)
            dl = np.maximum(dl, -l)
            dM = np.zeros_like(M)
            if nb:
                md, _ = drop_rates(a_m, 0.0, Td_m, T[None, :], w[None, :], rho_d[None, :], nu, sh)
                dM = N * md * dt[None, :]
                dM = np.where(dM < 0, np.maximum(dM, -0.5 * M), dM)
            tot = dl + dM.sum(axis=0)
            # never condense below saturation at the cell's current T (latent heat makes the true limit tighter)
            avail = w - w_sat(T)
            scale = np.where((tot > 0) & (tot > avail), np.maximum(avail, 0) / np.maximum(tot, 1e-300), 1.0)
            dl, dM = dl * scale, dM * scale[None, :]
            H_old = HM.sum(axis=0) if nb else 0.0
            w = w - dl - dM.sum(axis=0)
            l = l + dl
            M = M + dM
            if nb:
                HM = M * CP_L * Td_m
            H_new = HM.sum(axis=0) if nb else 0.0
            # fog liquid lives inside h at gas T; vapor -> fog conserves h. Mist enthalpy is outside h.
            h = h - (H_new - H_old)
            nf = np.where(l <= 1e-12 * np.maximum(w, 1e-6), 0.0, nf)
            l = np.where(nf > 0, l, 0.0)
            t_left = t_left - dt
        return h, w, l, nf, M, HM

    # -- spray trace -------------------------------------------------------------
    def _spawn(self, rng):
        P = dict(x=[], y=[], z=[], vx=[], vy=[], vz=[], a=[], T=[], q=[], wt=[], cls=[], m0=[])
        for ji, j in enumerate(self.inj):
            if j.flow_kg_s <= 0:
                continue
            for b, d in enumerate(self.spray_d0[ji]):
                n = self.cfg.n_per_bin
                a = d / 2
                m0 = RHO_L * 4 / 3 * np.pi * a ** 3
                ndot = (j.flow_kg_s / self.ns) / m0 / n
                # full cone, uniform in solid angle about the cone axis
                ct = 1 - rng.random(n) * (1 - np.cos(np.radians(j.cone_half_angle_deg)))
                st = np.sqrt(1 - ct ** 2)
                ph = 2 * np.pi * rng.random(n)
                loc = np.stack([st * np.cos(ph), st * np.sin(ph), -ct])       # about -z
                al = np.radians(j.axis_angle_deg)
                # rotate about y so -z tilts toward -x (the tube axis, for a ring at +x)
                rot = np.array([[np.cos(al), 0, -np.sin(al)], [0, 1, 0], [np.sin(al), 0, np.cos(al)]])
                dirv = rot @ loc
                P["x"].append(np.full(n, j.r_ring))
                P["y"].append(np.zeros(n))
                P["z"].append(np.full(n, j.z))
                for key, comp in zip(("vx", "vy", "vz"), dirv):
                    P[key].append(j.v0 * comp)
                P["a"].append(np.full(n, a))
                P["T"].append(np.full(n, j.T_C))
                P["q"].append(np.full(n, j.polarity * j.q_frac_rayleigh * rayleigh_charge(a, j.T_C)))
                P["wt"].append(np.full(n, ndot))
                P["cls"].append(np.full(n, ji * self.ns + b))
                P["m0"].append(np.full(n, m0))
        if not P["x"]:
            return None
        return {k: np.concatenate(v).astype(np.intp if k == "cls" else float) for k, v in P.items()}

    def trace(self, F, Er_face, rng):
        """Trace all spray parcels through the frozen gas fields. Returns the
        per-cell exchange fields and the parcel fates."""
        nr, nz = self.nr, self.nz
        ncell = nr * nz
        P = self._spawn(rng)
        n_cls = len(self.inj) * self.ns
        acc = {k: np.zeros(ncell) for k in ("A", "Aws", "B", "BTd", "rhoq", "Fz", "cond", "liq")}
        coll_n = np.zeros((n_cls, ncell))
        coll_v = np.zeros((n_cls, ncell))
        coll_q2 = np.zeros((n_cls, ncell))
        dep_m = np.zeros(nz)
        dep_E = np.zeros(nz)
        fates = dict(top=0.0, bottom=0.0, wall=0.0, hover=0.0, evaporated=0.0, top_E=0.0, bottom_E=0.0, hover_E=0.0)
        top_by_cls = np.zeros(n_cls)
        self._evap_by_cls = np.zeros(n_cls)
        self._top0_by_cls = np.zeros(n_cls)
        cross = dict(r=[], a=[], q=[], T=[], wt=[], cls=[])
        if P is None:
            return self._pack(acc, coll_n, coll_v, coll_q2, n_cls), dep_m, dep_E, fates, top_by_cls, None
        x, y, z = P["x"], P["y"], P["z"]
        vx, vy, vz = P["vx"], P["vy"], P["vz"]
        a, Td, q, wt, cls = P["a"].copy(), P["T"].copy(), P["q"].copy(), P["wt"], P["cls"]
        m = RHO_L * 4 / 3 * np.pi * a ** 3
        m0 = P["m0"]
        in_by_cls = np.bincount(cls, wt * m0, n_cls)
        t = np.zeros(len(x))
        alive = np.ones(len(x), bool)
        cr_state = np.stack([np.hypot(x, y), a, q, Td], axis=1)   # r, a, q, T at the last upward crossing of Ls
        fl = self.flow
        Tg_f, w_f, rd_f = F["T"], F["w"], F["rho_d"]
        R, dz = self.R, self.dz
        h_r = np.diff(self.rf)
        steps = 0
        while alive.any() and steps < self.cfg.max_steps:
            i = np.flatnonzero(alive)
            xi, yi, zi = x[i], y[i], z[i]
            r = np.hypot(xi, yi)
            ir = np.clip(np.searchsorted(self.rf, r) - 1, 0, nr - 1)
            iz = np.clip((zi / dz).astype(int), 0, nz - 1)
            Tg, wg, rg = Tg_f[ir, iz], w_f[ir, iz], rd_f[ir, iz]
            rho_g = rg * (1 + wg)
            ug = fl.u(r)
            ai, mi = a[i], m[i]
            ux, uy, uz = vx[i], vy[i], vz[i] - ug
            vrel = np.sqrt(ux ** 2 + uy ** 2 + uz ** 2)
            re = rho_g * vrel * 2 * ai / MU_G
            tau = RHO_L * (2 * ai) ** 2 / (18 * MU_G * (1 + 0.15 * re ** 0.687))
            # electric: radial space-charge field (Gauss) + image attraction to the grounded wall
            Er = self._Er_at(Er_face, r, iz)
            gap = np.maximum(R - r, ai)
            F_img = q[i] ** 2 / (16 * np.pi * EPS0 * gap ** 2)          # toward the wall (+r)
            ar = (q[i] * Er + F_img) / mi                                # radial acceleration
            cx = np.where(r > 0, xi / np.maximum(r, 1e-12), 1.0)
            cy = np.where(r > 0, yi / np.maximum(r, 1e-12), 0.0)
            # time step: cell CFL on the larger of drift speed and the local diffusion scale
            Dt = fl.nu_t(r) / SC_T / np.sqrt(1 + (CSANADY_BETA * vrel / np.maximum(fl.u_rms(r), 1e-6)) ** 2)
            vmag = np.sqrt(vx[i] ** 2 + vy[i] ** 2 + vz[i] ** 2) + 1e-6
            dt = np.minimum(self.cfg.dt_max, self.cfg.cfl * np.minimum(dz, np.maximum(h_r[ir], 2e-4)) / vmag)
            dt = np.minimum(dt, 0.25 * np.maximum(h_r[ir], 2e-4) ** 2 / np.maximum(2 * Dt, 1e-12))
            # heat/mass
            nu, sh = transfer_numbers(ai, vrel, rho_g)
            Teq = wet_bulb(ai, q[i], Tg, wg, rg, nu, sh, iters=5)
            dpdT = dp_sat_dT(Td[i]) / (R_V * (Td[i] + 273.15))
            tauT = mi * CP_L / (2 * np.pi * ai * (nu * K_G + latent(Td[i]) * sh * vapor_diffusivity(Tg) * dpdT))
            tauT = np.maximum(tauT, 1e-9)
            eT = np.exp(-dt / tauT)
            T_avg = Teq + (Td[i] - Teq) * tauT / dt * (1 - eT)
            md, qc = drop_rates(ai, q[i], T_avg, Tg, wg, rg, nu, sh)
            lim = (md < 0) & (-md * dt > 0.2 * mi)
            dt = np.where(lim, 0.2 * mi / np.maximum(-md, 1e-300), dt)
            eT = np.exp(-dt / tauT)
            T_avg = np.where(lim, Teq + (Td[i] - Teq) * tauT / dt * (1 - eT), T_avg)
            md, qc = np.where(lim, drop_rates(ai, q[i], T_avg, Tg, wg, rg, nu, sh), (md, qc))
            T_new = Teq + (Td[i] - Teq) * eT
            # energy-consistent drop temperature: the drop's enthalpy change is qconv + md * h_v(T_x)
            Tx = np.where(md > 0, Tg, T_avg)
            m_new = np.maximum(mi + md * dt, 1e-30)
            H_new = mi * CP_L * Td[i] + (qc + md * (L0 + CP_V * Tx)) * dt
            T_new = H_new / (m_new * CP_L)
            # accumulate exchange conductances + surface states (per parcel-step)
            cell = ir * nz + iz
            D = vapor_diffusivity(Tg)
            gv = 2 * np.pi * ai * sh * D * rg                               # kg/s per unit w difference
            rv_s = p_sat(T_avg) * kelvin_thomson(ai, q[i], T_avg) / (R_V * (T_avg + 273.15))
            ws = rv_s / rg
            gh = 2 * np.pi * ai * nu * K_G
            wdt = wt[i] * dt
            acc["A"] += np.bincount(cell, wdt * gv, ncell)
            acc["Aws"] += np.bincount(cell, wdt * gv * ws, ncell)
            acc["B"] += np.bincount(cell, wdt * gh, ncell)
            acc["BTd"] += np.bincount(cell, wdt * gh * T_avg, ncell)
            acc["rhoq"] += np.bincount(cell, wdt * q[i], ncell)
            acc["cond"] += np.bincount(cell, wdt * md, ncell)
            acc["liq"] += np.bincount(cell, wdt * mi, ncell)
            ci = cls[i]
            fi = ci * ncell + cell
            coll_n += np.bincount(fi, wdt, n_cls * ncell).reshape(n_cls, ncell)
            coll_v += np.bincount(fi, wdt * vrel, n_cls * ncell).reshape(n_cls, ncell)
            coll_q2 += np.bincount(fi, wdt * q[i] ** 2, n_cls * ncell).reshape(n_cls, ncell)
            # velocity: exact exponential relaxation to (u_gas + tau*accel)
            e = np.exp(-dt / tau)
            g1 = tau * (1 - e)
            ax_ = ar * cx
            ay_ = ar * cy
            az_ = -G
            veq = (ax_ * tau, ay_ * tau, ug + az_ * tau)
            vold = (vx[i], vy[i], vz[i])
            dx = [ve * dt + (vo - ve) * g1 for ve, vo in zip(veq, vold)]
            vnew = [ve + (vo - ve) * e for ve, vo in zip(veq, vold)]
            # drag reaction on the gas (axial), for the pressure drop
            acc["Fz"] += np.bincount(cell, -wt[i] * mi * ((vnew[2] - vold[2]) - az_ * dt), ncell)
            # turbulent dispersion (radial diffusivity, Ito drift dD/dr in Cartesian)
            hd = 1e-5
            rp, rm = np.minimum(r + hd, R), np.maximum(r - hd, 0.0)
            Dp = fl.nu_t(rp) / SC_T / np.sqrt(1 + (CSANADY_BETA * vrel / np.maximum(fl.u_rms(rp), 1e-6)) ** 2)
            Dm = fl.nu_t(rm) / SC_T / np.sqrt(1 + (CSANADY_BETA * vrel / np.maximum(fl.u_rms(rm), 1e-6)) ** 2)
            dDdr = (Dp - Dm) / (rp - rm)
            sdev = np.sqrt(2 * Dt * dt)
            xn = xi + dx[0] + dDdr * cx * dt + sdev * rng.standard_normal(len(i))
            yn = yi + dx[1] + dDdr * cy * dt + sdev * rng.standard_normal(len(i))
            zn = zi + dx[2] + sdev * rng.standard_normal(len(i))
            x[i], y[i], z[i] = xn, yn, zn
            vx[i], vy[i], vz[i] = vnew
            a[i] = (m_new / (RHO_L * 4 / 3 * np.pi)) ** (1 / 3)
            m[i] = m_new
            Td[i] = T_new
            q[i] = np.sign(q[i]) * np.minimum(np.abs(q[i]), rayleigh_charge(a[i], T_new))
            t[i] += dt
            # handoff log: last upward crossing of the spray/corona boundary
            up = (zi < self.Ls) & (zn >= self.Ls)
            if up.any():
                iu = i[up]
                cr_state[iu] = np.stack([np.hypot(xn[up], yn[up]), a[iu], q[iu], Td[iu]], axis=1)
            # fates
            rn = np.hypot(xn, yn)
            hit = rn >= R
            top = (zn >= self.L) & ~hit
            bot = (zn < 0) & ~hit
            evap = (m_new < 1e-6 * m0[i]) & ~hit & ~top & ~bot
            hov = (t[i] > self.cfg.t_max) & ~hit & ~top & ~bot & ~evap
            if hit.any():
                ih = i[hit]
                izh = np.clip((zn[hit] / dz).astype(int), 0, nz - 1)
                dep_m += np.bincount(izh, wt[ih] * m[ih], nz)
                dep_E += np.bincount(izh, wt[ih] * m[ih] * CP_L * Td[ih], nz)
                fates["wall"] += float((wt[ih] * m[ih]).sum())
            for msk, key in ((top, "top"), (bot, "bottom"), (hov, "hover")):
                if msk.any():
                    ii = i[msk]
                    fates[key] += float((wt[ii] * m[ii]).sum())
                    fates[key + "_E"] += float((wt[ii] * m[ii] * CP_L * Td[ii]).sum())
                    if key == "top":
                        top_by_cls += np.bincount(cls[ii], wt[ii] * m[ii], n_cls)
                        self._top0_by_cls += np.bincount(cls[ii], wt[ii] * m0[ii], n_cls)
                        for kk, col in zip(("r", "a", "q", "T"), range(4)):
                            cross[kk].append(cr_state[ii, col])
                        cross["wt"].append(wt[ii])
                        cross["cls"].append(cls[ii])
            if evap.any():
                fates["evaporated"] += float((wt[i[evap]] * m[i[evap]]).sum())
                self._evap_by_cls += np.bincount(cls[i[evap]], wt[i[evap]] * m0[i[evap]], n_cls)
            alive[i[hit | top | bot | evap | hov]] = False
            steps += 1
        if alive.any():
            ii = np.flatnonzero(alive)
            fates["hover"] += float((wt[ii] * m[ii]).sum())
            fates["hover_E"] += float((wt[ii] * m[ii] * CP_L * Td[ii]).sum())
        fates["steps"] = steps
        # per class: the injected mass fraction of the parcels that left the top / evaporated (the fate split of
        # the mist they scavenge, cfg.mist_scavenge_fate)
        self._f_top = self._top0_by_cls / np.maximum(in_by_cls, 1e-300)
        self._f_evap = self._evap_by_cls / np.maximum(in_by_cls, 1e-300)
        fates["spray_in"] = float(sum(j.flow_kg_s for j in self.inj))
        fates["spray_in_E"] = float(sum(j.flow_kg_s * CP_L * j.T_C for j in self.inj))
        hand = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cross.items()}
        return self._pack(acc, coll_n, coll_v, coll_q2, n_cls), dep_m, dep_E, fates, top_by_cls, hand

    def _Er_at(self, Er_face, r, iz):
        """Radial field at radius r in z-slice iz, linear between faces."""
        j = np.clip(np.searchsorted(self.rf, r) - 1, 0, self.nr - 1)
        r0, r1 = self.rf[j], self.rf[j + 1]
        f = np.clip((r - r0) / np.maximum(r1 - r0, 1e-12), 0, 1)
        return Er_face[j, iz] * (1 - f) + Er_face[j + 1, iz] * f

    def _pack(self, acc, coll_n, coll_v, coll_q2, n_cls):
        nr, nz = self.nr, self.nz
        out = {k: v.reshape(nr, nz) for k, v in acc.items()}
        out["coll_n"] = coll_n.reshape(n_cls, nr, nz) / self.vol[None]
        out["coll_v"] = coll_v.reshape(n_cls, nr, nz) / self.vol[None]
        out["coll_q2"] = coll_q2.reshape(n_cls, nr, nz) / self.vol[None]
        out["coll_a"] = np.concatenate([d / 2 for d in self.spray_d0]) if self.spray_d0 else np.zeros(0)
        out["rhoq"] = out["rhoq"] / self.vol
        return out

    def gauss_field(self, rhoq):
        """E_r on radial faces for each z slice (long-cloud Gauss's law)."""
        enc = np.concatenate([np.zeros((1, self.nz)), np.cumsum(rhoq * self.ring[:, None], axis=0)], axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            E = np.where(self.rf[:, None] > 0, enc / (2 * np.pi * EPS0 * np.maximum(self.rf[:, None], 1e-12)), 0.0)
        return E

    # -- wall film -------------------------------------------------------------
    def film(self, dep_m, dep_E, F):
        """Downward march of the wall film. Each z cell's wall temperature
        solves the cell's energy balance against the near-wall gas state
        (lagged), with condensation only where the wall is below the gas dew
        point or already wet. Returns the wall state for the gas march and
        the film drain at the bottom."""
        nz = self.nz
        kw = self.k_wall * self.dz
        perim = 2 * np.pi * self.R * self.dz
        U, Ta = self.cfg.wall_U, self.cfg.T_amb
        Tw = np.zeros(nz)
        ww = np.zeros(nz)
        active = np.zeros(nz, bool)
        Gam, E = 0.0, 0.0      # film mass flow and enthalpy flow coming down
        loss = 0.0
        for k in range(nz - 1, -1, -1):
            Tg, wg, l_g = F["T"][-1, k], F["w"][-1, k], F["l"][-1, k]
            hg = h_moist(Tg, wg, l_g)
            Gin = Gam + dep_m[k]
            Ein = E + dep_E[k]
            if Gin <= 0 and U <= 0:
                Tw[k], ww[k], active[k] = Tg, wg, False
                continue

            def bal(T):
                wsT = w_sat(T)
                wet = Gin > 0 or wsT < wg
                wwT = wsT if wet else wg
                vap = kw * (wg - wwT)                    # into film
                Eg = kw * (hg - h_moist(T, wwT))         # enthalpy into film from gas
                Gout = Gin + vap
                return Ein + Eg - U * perim * (T - Ta) - max(Gout, 0.0) * CP_L * T, wet, wwT, vap

            lo, hi = min(Ta if U > 0 else Tg, Tg, (Ein / (Gin * CP_L)) if Gin > 0 else Tg) - 5, max(Tg, Ta) + 5
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if bal(mid)[0] > 0:
                    lo = mid
                else:
                    hi = mid
            T = 0.5 * (lo + hi)
            _, wet, wwT, vap = bal(T)
            Tw[k], ww[k], active[k] = T, wwT, wet or U > 0
            Gam = max(Gin + vap, 0.0)
            E = Gam * CP_L * T
            loss += U * perim * (T - Ta)
        return dict(T=Tw, w=ww, active=active), dict(drain=Gam, drain_E=E, ambient_loss_W=loss)

    # -- outer loop ---------------------------------------------------------------
    @runstore.hook("spray_tower")
    def solve(self, verbose=False):
        c = self.cfg
        nr, nz = self.nr, self.nz
        n_cls = len(self.inj) * self.ns
        zero = lambda: np.zeros((nr, nz))
        sp = dict(A=zero(), Aws=zero(), B=zero(), BTd=zero(), rhoq=zero(), Fz=zero(), cond=zero(), liq=zero(),
                  coll_n=np.zeros((n_cls, nr, nz)), coll_v=np.zeros((n_cls, nr, nz)),
                  coll_q2=np.zeros((n_cls, nr, nz)),
                  coll_a=np.concatenate([d / 2 for d in self.spray_d0]) if self.spray_d0 else np.zeros(0))
        wall = dict(T=np.full(nz, self.T_in), w=np.full(nz, self.w_in), active=np.zeros(nz, bool))
        has_spray = any(j.flow_kg_s > 0 for j in self.inj)
        history = []
        F, out, wfl, hand_gas = self.march(sp, wall)
        dep_m = dep_E = np.zeros(nz)
        fates, top_cls, hand_sp = dict(top=0, bottom=0, wall=0, hover=0, evaporated=0, top_E=0, bottom_E=0,
                                       hover_E=0, spray_in=0, spray_in_E=0, steps=0), np.zeros(n_cls), None
        film_out = dict(drain=0.0, drain_E=0.0, ambient_loss_W=0.0)
        w_prev = None
        it = 0
        n_it = c.outer_iters if (has_spray or c.wall_U > 0) else 1
        for it in range(n_it):
            if has_spray:
                rng = np.random.default_rng(c.seed)
                Er = self.gauss_field(sp["rhoq"])
                new, dep_m, dep_E, fates, top_cls, hand_sp = self.trace(F, Er, rng)
                om = 1.0 if it == 0 else c.relax
                for k_ in ("A", "Aws", "B", "BTd", "rhoq", "Fz", "cond", "liq", "coll_n", "coll_v", "coll_q2"):
                    sp[k_] = om * new[k_] + (1 - om) * sp[k_]
                if hasattr(self, "_f_top"):
                    sp["f_top"], sp["f_evap"] = self._f_top, self._f_evap
            wall, film_out = self.film(dep_m, dep_E, F)
            F, out, wfl, hand_gas = self.march(sp, wall)
            w_out = float((self.Gr * out["w"]).sum() / self.mdot_air)
            history.append(w_out)
            if verbose:
                print(f"  it {it}: w_out={w_out:.6f} spray top/bot/wall={fates['top']:.2e}/{fates['bottom']:.2e}/"
                      f"{fates['wall']:.2e} steps={fates['steps']}")
            if w_prev is not None and it + 1 >= c.min_iters and abs(w_out - w_prev) < c.tol * self.w_in:
                break
            w_prev = w_out
        return self._result(F, out, wfl, sp, fates, top_cls, hand_sp, hand_gas, film_out, dep_m, history, it + 1)

    def _result(self, F, out, wfl, sp, fates, top_cls, hand_sp, hand_gas, film_out, dep_m, history, n_it):
        Gr, mdot = self.Gr, self.mdot_air
        nb = len(self.mist_d0)
        vapor_in = mdot * self.w_in
        mist_in = float(mdot * (self.mist_N0 * self.mist_m0).sum()) if nb else 0.0
        vapor_out = float((Gr * out["w"]).sum())
        fog_out = float((Gr * out["l"]).sum())
        fs = out["fs"]
        mist_out_b = (out["M"] * Gr[None, :] * fs).sum(axis=1) if nb else np.zeros(0)
        mist_out = float(mist_out_b.sum())
        spray_in = fates["spray_in"]
        scav_all = float(wfl["scav"].sum())
        scav_E = float(wfl["scav_E"].sum())
        # scavenged mist rides with its collectors (cfg.mist_scavenge_fate; split in the march by each spray
        # class's fate fractions -- no per-parcel labels in this tier): the share on drops that leave the top is
        # outlet water (and corona handoff), the share on drops that evaporate is already back in the vapour
        # (vapor_out); the rest (bottom, wall, hover) leaves as liquid
        scav_top = scav_top_E = scav_ev = scav_ev_E = 0.0
        if wfl.get("scav_fate"):
            scav_top, scav_top_E = float(wfl["scav_top"].sum()), float(wfl["scav_top_E"].sum())
            scav_ev, scav_ev_E = float(wfl["scav_ev"].sum()), float(wfl["scav_ev_E"].sum())
            top_cls = np.asarray(top_cls, float) + wfl["scav_top_cls"]
        scav, scav_E = scav_all - scav_top - scav_ev, scav_E - scav_top_E - scav_ev_E
        spray_top = fates["top"] + scav_top
        wall_cond = float(wfl["wall_vap"].sum())
        # water: in = vapor_in + mist_in + spray_in; out = vapor/fog/mist/spray at top + bottom + wall film drain +
        # scavenged mist + spray hover + spray "evaporated" (already in the vapor)
        total_in = vapor_in + mist_in
        liquid_top = fog_out + mist_out + spray_top
        total_out = vapor_out + liquid_top
        # coupling closure: gas-side spray exchange vs drop-side
        gas_side = float(wfl["spray_vap"].sum())                  # vapor gained by gas from spray
        drop_side = -float(sp["cond"].sum())                     # vapor released by drops (relaxed fields)
        water_res = (vapor_in + mist_in + spray_in) - (vapor_out + fog_out + mist_out + spray_top + fates["bottom"]
                                                         + fates["hover"] + film_out["drain"] + scav
                                                         + fates["evaporated"])
        # enthalpy closure
        H_in = mdot * h_moist(self.T_in, self.w_in) + mist_in * CP_L * self.T_in + fates["spray_in_E"]
        H_gas_out = float((Gr * out["h"]).sum())
        H_mist_out = float((out["HM"] * Gr[None, :] * fs).sum()) if nb else 0.0
        H_out = (H_gas_out + H_mist_out + fates["top_E"] + scav_top_E + fates["bottom_E"] + fates["hover_E"]
                 + film_out["drain_E"] + scav_E + film_out["ambient_loss_W"])
        T_out = float((Gr * T_from_h(out["h"], out["w"], out["l"])).sum() / mdot)
        rho = self.rho_d_in * (1 + self.w_in)
        A = np.pi * self.R ** 2
        dp_spray = abs(float(sp["Fz"].sum())) / A
        q_dyn = 0.5 * rho * self.inlet.U ** 2
        Emax = float(np.max(np.abs(self.gauss_field(sp["rhoq"])))) if np.any(sp["rhoq"]) else 0.0
        S = F["S"]
        pump_W = sum(j.flow_kg_s / RHO_L * 0.5 * RHO_L * (j.v0 / self.cfg.nozzle_cd) ** 2 for j in self.inj) / PUMP_EFF
        # heat the spray + film carried away (what a chiller/dry cooler must reject to reuse the water)
        heat_absorbed = (fates["bottom_E"] + film_out["drain_E"] + fates["top_E"] + fates["hover_E"]
                         - fates["spray_in_E"] + scav_E + scav_top_E)
        outlet = dict(vapor_in=vapor_in, mist_in=mist_in, spray_in=spray_in, vapor_out=vapor_out, fog_out=fog_out,
                      mist_out=mist_out, mist_out_by_bin=mist_out_b, spray_top=spray_top,
                      spray_top_by_cls=top_cls, total_in=total_in, total_out=total_out,
                      outlet_total_water_frac=total_out / total_in if total_in > 0 else 1.0,
                      vapor_removed_frac=(vapor_in - vapor_out) / vapor_in, T_out=T_out,
                      film_drain=film_out["drain"], wall_condensation=wall_cond, mist_scavenged=scav_all, mist_scavenged_top=scav_top,
                      mist_scavenged_evaporated=scav_ev,
                      dp_spray_Pa=dp_spray, pump_W=pump_W, heat_absorbed_W=heat_absorbed,
                      ambient_loss_W=film_out["ambient_loss_W"])
        diag = dict(water_residual=water_res / max(total_in, 1e-12),
                    energy_residual=(H_in - H_out) / max(abs(H_in - mdot * CP_A * self.T_in), 1e-9),
                    coupling_residual=(gas_side - drop_side) / max(total_in, 1e-12),
                    max_supersat=float(S.max() - 1), supersat_volume_frac=float((self.vol * (S > 1.001)).sum() / self.vol.sum()),
                    momentum_number=dp_spray / q_dyn, spray_wall_field_kV_cm=Emax / 1e5,
                    spray_arc_margin=1 - Emax / E_BREAKDOWN_V_M, hover_frac=fates["hover"] / max(spray_in, 1e-12),
                    n_outer=n_it, history=history, trace_steps=fates["steps"],
                    T_core_min=float(F["T"][:, :max(1, int(self.Ls / self.dz))].min()))
        hand = dict(gas=hand_gas, spray=hand_sp, Gr=Gr, rc=self.rc, rf=self.rf, u_c=self.u_c,
                    mist_d0=self.mist_d0, rho_d=self.rho_d_in)
        fields = dict(T=F["T"], w=F["w"], S=S, l=F["l"], rc=self.rc, zc=self.zc,
                      spray_liq=sp["liq"] / self.vol)
        return TowerResult(ok=True, outlet=outlet, fates=fates, diag=diag, handoff=hand, fields=fields)
