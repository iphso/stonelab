"""Axisymmetric RANS + Lagrangian spray condenser: a cold spray, mist, fog
and a wall film in a vertical tube carrying warm, humid, mist-laden air.

Why a flow solve and not a prescribed pipe profile (stonelab.spray_tower's
first version): a useful spray carries as much momentum as the air it
treats (1 L/min launched at 10 m/s: 0.17 N, against 0.14 N of air momentum
flux in a 20 cm tube at 2 m/s). Against a frozen profile, a nozzle on the
axis exchanges with only the ~1% of the air in the core annulus, saturates
it, and the two-way coupling converges to a state the spray never reached
(measured: drop-side condensation 7e-4 kg/s, gas-side 2e-7). In reality
the spray drags air with it and stirs the core. Momentum coupling is
therefore first order here, and with it comes recirculation, so the gas
problem is elliptic.

Gas (steady, incompressible with Boussinesq buoyancy -- 5 K of core
cooling is 1.6% density, ~0.4 m/s of buoyant velocity over a metre):
  momentum   staggered axisymmetric finite volume, SIMPLE, first-order
             upwind convection; eddy viscosity from Nikuradse's pipe mixing
             length with van Driest damping, nu_t = l_m^2 |S| on the local
             strain rate (so the spray's shear layers make their own
             turbulence). The grid is graded so the first cell is inside the
             viscous sublayer: no wall functions. Validated: developed pipe
             flow friction factor vs Blasius/Colebrook (tests).
             CFDConfig(turbulence="sst"): k-omega SST instead (stonelab.spray_sst,
             low-Re walls), which matches OpenFOAM kOmegaSST on the spray-driven
             tube flow where the mixing length misplaces the spray wake.
  scalars    w (vapor), h (enthalpy of air + vapor + suspended liquid), l
             (fog liquid), and N_b, M_b (mist number and liquid per mist size
             bin), steady advection-diffusion with turbulent Sc = 0.85 and
             one molecular diffusivity (Le = 1; CFDConfig(molecular_props=
             "local"): local rho_d D_v(T) for vapor and k(T)/cp for heat, Le != 1,
             validated against Gnielinski-Sh + Stefan suction to Y_v = 0.4 in
             validation/wall_transfer). Suspended liquid (fog and
             mist) is carried in h at the gas temperature -- its sensible
             heat is ~0.7% of the air's -- so phase change between vapor and
             suspended liquid conserves h exactly, and T is diagnosed.
  mist       Eulerian bins at u - v_settle, quasi-steady (wet-bulb) drop
             temperature with Kelvin-Thomson, growth/evaporation, scavenged by
             the spray (impaction + image-force enhancement). Mist and fog
             liquid are unknowns of the same implicit system as w and h, so the
             vapor they exchange is conserved by the solve itself and no more
             evaporates than is there (see _coupled_solve). The mist's liquid
             is outside h; its latent and sensible exchange with the gas is in
             the h equation explicitly.
  fog        CCN activation where supersaturation exceeds S_ACT, then
             diffusional growth on N_ccn drops per m^3.
  wall film  deposited spray + condensate flowing down; each wall cell's
             temperature solves its energy balance (gas-side sensible + latent,
             deposited enthalpy, optional loss to ambient; film_resistance adds
             the Nusselt/Kutateladze film conduction in series; diag['film']
             reports Re_f, thickness and Ishii-Grolmes re-entrainment).

Spray: Lagrangian parcels in 3D Cartesian (ring nozzles, tilted cones),
full inertia with Schiller-Naumann drag (exponential integrator), gravity,
Gauss-law space-charge field + wall image force, turbulent dispersion with
the Csanady crossing-trajectory reduction, drop temperature by an
exponential integrator toward the local wet-bulb state.

Coupling (PSI-cell, the standard Euler-Lagrange scheme): the trace yields
per-cell DROP-SIDE sources of vapor, enthalpy and momentum, plus their
linearization (the wet-bulb sensitivity of a drop's exchange to the gas
state, and m/tau_p for drag). The gas applies them in Patankar form
S = S* + dS/dphi (phi - phi*): exact conservation at the fixed point,
implicit (non-overshooting) away from it. Sources are under-relaxed and the
trace uses common random numbers, so the fixed point is deterministic.

Reported validity numbers instead of hidden assumptions: momentum_number,
outer-loop coupling residual, water and energy closure, hover fraction, and
how the outer iteration ended (diag['converged'], diag['convergence']: status
converged / noise_floor / oscillating, residuals, trailing-window bands of dp,
outlet humidity and spray force). 'oscillating' means the returned state is
not a steady solution -- e.g. a counter-current spray near flooding, where
drop hold-up and the updraft holding it feed back into a limit cycle of the
iteration -- and the last iterate is an arbitrary phase of it.
Not modeled: coalescence, breakup, spray-generated turbulence beyond the
mixing-length response to mean shear, secondary flows from the corona's
ion wind (the corona stage is stonelab.ehd's job).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import gridsolve, runstore

from .spray_tower import (CP_A, CP_L, CP_V, CSANADY_BETA, D_MOL, E_BREAKDOWN_V_M, EPS0, G, K_G, KAPPA, L0, MU_G,
                          NOZZLE_CD, PUMP_EFF, P_ATM, R_D, R_FOG0, R_V, RHO_L, S_ACT, SC_T, Injector, Inlet,
                          cunningham, dp_sat_dT, drop_rates, graded_radial_faces, h_moist, kelvin_thomson, latent,
                          lognormal_bins, p_sat, pv_from_w, rayleigh_charge, rho_dry, terminal_velocity,
                          transfer_numbers, vapor_diffusivity, w_from_pv, w_sat, wet_bulb)
from .spray_tower import M_W, R_U, conduction_lag, film_as, k_liquid

NU_G = 1.6e-5
A_MIST_MIN = 1e-7      # m: a mist bin whose mean drop has evaporated below this has lost its drops
R_ACT_MAX = 1e-6       # m: largest radius a CCN joins the fog section at (see SprayCFD._activate)
A_FOG_MIN = 1e-8       # m: the same for the fog section (CCN-sized haze is real; below this the drops are gone)
FATES = ("top", "bottom", "wall", "hover", "evaporated")   # wck.spray state codes 1..5, in this order
N_FATES = len(FATES)


def _spray_kernel():
    """wck.spray (None if switched off with STONELAB_PARTICLES=python)."""
    import os
    if os.environ.get("STONELAB_PARTICLES") == "python":
        return None
    gridsolve.wck()
    from wck import spray
    return spray


@dataclass
class CFDConfig:
    nr: int = 24
    dz: float = 0.0125
    dr_wall: float = 6e-5
    growth: float = 1.35
    dr_core: float = 0.0          # > 0: radial grid core_graded_radial_faces(R, dr_wall, growth, dr_core) -- first cell
                                  # exactly dr_wall, geometric growth up to a uniform core of this width, nr then
                                  # follows from the lengths and is ignored. 0: graded_radial_faces(R, nr, dr_wall,
                                  # growth), whose series rescales to fill R (axis cell ~R/4 at nr 20)
    n_mist_bins: int = 5
    n_spray_bins: int = 5
    n_per_bin: int = 200
    outer_iters: int = 30
    min_outer: int = 8
    simple_per_outer: int = 25
    simple_first: int = 60
    relax_src: float = 0.5
    alpha_u: float = 0.6
    alpha_p: float = 0.3
    tol: float = 3e-4
    src_tol: float = 0.02
    dp_tol: float = 1e-3          # pressure drop steady to this (relative, per outer iteration, twice running):
                                  # w_out settles in a few iterations while dp, set by the spray force the
                                  # source relaxation builds up, was still rising ~4%/iteration when that alone
                                  # stopped the loop (a cold-spray case: dp reported ~7% below the converged value)
    src_average: int = -1         # spray sources as the running mean of the traces (relaxation 1/n) from outer
                                  # iteration k > 0; -1 = from the iteration where dp and w_out stop trending
                                  # (stall_window iterations whose linear trend is inside their scatter: the
                                  # trace's discrete-event noise floor, where plain relaxation never meets the
                                  # stopping test and the last iterate is a +-1..5% sample); 0 = never
    stall_window: int = 8
    avg_gap_tol: float = 2e-3     # averaged sources: the stopping test also wants fresh traces' mean relative gap to
                                  # them (spray force Fz, enthalpy Sh) inside 2 sigma / sqrt(n) + this. The running
                                  # mean keeps the early iterates' bias ~1/n while 2 sigma / sqrt(n) shrinks faster
                                  # than it: one spray-tower case (hifi + wall options) sat at a 0.9 % Fz gap (sigma
                                  # 2 %) from iteration 30 to the 200 cap, everything else steady. 0.01 accepts
                                  # sources within 1 % of the traces.
    coupling: str = "defect"      # "defect" (Eulerian drop response + Lagrangian defect) or "patankar" (cell-local)
    anderson: int = 0             # Anderson acceleration depth on the outer (h, w) iteration; 0 = plain Picard
                                  # (tried 5: erratic -- the map is non-smooth and flow/mist are outside x)
    lin_scale: float = 1.0        # scale on the Patankar coefficients of the spray heat/vapor sources
                                  # (0.3 / 0.1 overshoot on the first iteration: the local damping is needed)
    warm_start: bool = True       # start the gas above the lowest nozzle at the air+spray mixing equilibrium
    seed: int = 0
    cfl: float = 0.5
    dt_max: float = 0.01
    t_max: float = 30.0
    max_steps: int = 30000
    wall_U: float = 0.0
    film_min_wetting: float = 0.0  # kg/(m s) per unit perimeter for full wetting; 0 = always fully wetted.
                                  # Thin falling films break into rivulets below ~0.03-0.1 kg/(m s) on metal
                                  # (Hartley & Murgatroyd 1964); the wetted fraction then scales the exchange.
    T_amb: float = 25.0
    buoyancy: bool = True
    drop_model: str = "ranz"      # spray-drop heat/mass transfer: "ranz" (Ranz-Marshall, lumped drop) or
                                  # "as_conduction" (Abramzon-Sirignano film + Stefan flow, finite liquid
                                  # conductivity with internal circulation: spray_tower.film_as / conduction_lag)
    turbulence: str = "mixing_length"  # or "sst": k-omega SST with low-Re walls (stonelab.spray_sst); the inlet is
                                  # then SST's own developed pipe flow and the spray's dispersion uses sqrt(2k/3)
    # time-accurate spray (solve_transient): parcels carried step to step (persistent hold-up), the gas
    # quasi-steady within each step; spin-up, then time averages with batch-means uncertainty
    tr_dt: float = 0.05           # s per step (parcel window; dynamics unchanged at 0.025 and 0.01)
    tr_spin: float = 30.0         # s discarded: >= t_max, since hovering parcels live up to t_max and the
                                  # hold-up of a near-flooding spray fills over ~15-30 s
    tr_avg: float = 30.0          # s averaged
    tr_n_per_bin: int = 40        # parcels per size class injected per step
    tr_simple: int = 15           # SIMPLE iterations per step (warm-started; 8 and 20 give the same dynamics)
    tr_src_tau: float = 0.5       # s: the gas sees the window sources' running mean over this (noise; 0 = raw)
    tr_t_max: float = 60.0        # hover cutoff (parcel age) in the transient, if above t_max: a hovering drop
                                  # removed mid-air takes its water and heat out of the balance; near flooding
                                  # 15 s removed 10% of the spray (and left T_out below the spray temperature),
                                  # 30 s 3%, 60 s 0.3% -- and 30 and 60 agree on the outlet to 0.4%
    tr_batches: int = 8
    # ---- wall film / wall transfer options (2026-10-25; all off = the plain tiers, bitwise) ----
    gravity: tuple = (0.0, 0.0, -G)   # m/s^2 in the spray trace's frame (x, y transverse; z = tube axis, +z = gas
                                  # flow). The default is a vertical up-flow tube and uses the compiled kernel.
                                  # Anything else traces the parcels in Python (wck's spray_trace.rs hard-codes
                                  # -G along z). The GAS sees only the axial part (axisymmetric: Boussinesq
                                  # buoyancy and mist settling along z); a transverse part acts on the spray
                                  # parcels in 3-D and settles the mist onto the wall as a well-mixed sink
                                  # (flux c v_t 2R per unit length). It cannot represent the stratification or
                                  # the secondary flow of a horizontal duct.
    film_resistance: bool = False  # conduction across the falling film in series with wall_U: local Nusselt
                                  # thickness delta = (3 mu_l Gamma / (rho_l^2 g))^(1/3), h_f = k_l / delta,
                                  # x Kutateladze's wavy-laminar factor 0.8 (Re_f / 4)^0.11 above Re_f = 30.
                                  # Off: the film surface sits at the film temperature that exchanges wall_U
                                  # with T_amb (no film resistance), as before.
    molecular_props: str = "constant"  # molecular transport of vapor and heat. "constant": one diffusivity D_MOL for
                                  # both (Le = 1) times the INLET dry-air density -- for a hot humid inlet over a
                                  # cold wall that is 0.82 kg/m^3 where the sublayer holds 1.13, so the sublayer
                                  # conducts ~25 % too little heat and ~35 % too little vapor. "local": vapor
                                  # rho_d(T, w) D_v(T) and heat k(T, x_v) / cp, each cell's own state (Le != 1,
                                  # with the vapor enthalpy that diffuses at the vapor's rate, not the heat's, put
                                  # back in the energy equation); the turbulent parts and the inlet face unchanged.
    nozzle_cd: float = NOZZLE_CD  # nozzle velocity coefficient v0 / sqrt(2 dp / rho_l) for pump_W. Default 0.85 keeps the
                                  # plain tiers reproducible; Tokgoz (2019) measured 0.62-0.72 on pressure-swirl atomizers
                                  # at our flows (validation/tokgoz2019): 0.67 (spray_tower.NOZZLE_CD_TOKGOZ2019) for hifi
    mist_scavenge_fate: bool = True   # BUG FIX (default on): mist scavenged by spray drops follows the fate of the
                                  # drop that caught it -- up the tube with it (outlet water / corona handoff),
                                  # into the film, out of the bottom, or back to vapour where the drop evaporates.
                                  # False: the old accounting, where captured mist left the water balance as a
                                  # separate sink whatever its collector did (the outlet lost it).
    adjacent_transfers: bool = False  # the Eulerian drop model's cell-to-cell capacity flux (phi, coupling="defect")
                                  # routed through neighbouring cells only: a parcel step that crosses several cells
                                  # (fast drops through the thin graded wall cells, e.g. a wall ring spray) is
                                  # recorded as a chain of one-cell moves. phi only sets the outer iteration's
                                  # convergence rate (the defect correction makes the fixed point the traced one),
                                  # but long links widen the coupled solve's fronts: one ring-spray tower 6x the flops,
                                  # 4 s per factorization against 0.6. False keeps the traced links (reproducible).
    settle_band: float = 0.0      # > 0: an outer iteration that hits the cap with its trailing-window dp and outlet
                                  # humidity bands under this (relative) but above the 1 % noise floor, and is not
                                  # drifting, reports 'settling' (a slow damped approach within a few % of steady)
                                  # instead of 'oscillating' (a cycle with no steady state). The near-flooding cycles
                                  # of dense spray towers swing dp by 50-150 %; one ring-spray case (hifi + wall options) hit
                                  # the cap at a 1.2 % dp band and went to the time-accurate solve (8x the cost) for
                                  # an answer the transient itself only knows to its +-3-6 % dp fluctuation. 0: off.
    mist_phoresis: bool = False   # thermophoresis (Talbot et al. 1980) + diffusiophoresis with Stefan flow
                                  # (Waldmann & Schmitt 1966) of the mist toward a cold, condensing wall: a
                                  # drift velocity in the mist transport and a wall deposition flux
    # ---- condensation fog on CCN (2026-10-26; default "threshold" = the plain tiers, bitwise) ----
    fog_model: str = "threshold"  # "threshold": the original fog -- inlet.ccn_per_m3 drops switched on wherever S > 1 + S_ACT
                                  # (0.3 %, uncalibrated), radius from l / N_ccn everywhere, no settling/scavenging/wall
                                  # loss, handed to the corona as one class. "kohler": an interstitial CCN population
                                  # (ccn_modes, transported with the gas) activates by kappa-Koehler at the local
                                  # supersaturation (stonelab.ccn) into an extra two-moment (N, M) mist section -- the
                                  # fog section, last of the mist bins -- that also carries its drops' dry volume and
                                  # kappa, grows/evaporates at the Maxwell-Mason rate with Fuchs kinetic corrections and
                                  # solute + Kelvin equilibrium, implicit with w and h (supersaturation relaxes at the
                                  # physical rate, nothing is clipped), and settles, deposits and is scavenged like mist
    ccn_modes: tuple = ()         # ((N per cm^3, dry r_g m, sigma_g, kappa), ...) or a stonelab.ccn.SPECTRA name; () = the
                                  # cooling-tower exhaust default (ccn.CT_EXHAUST_MODES: Jaenicke rural x 0.8, ~7000 cm^-3)
    ccn_alpha_c: float = 1.0      # mass accommodation coefficient of the fog drops (1.0: Laaksonen et al. 2005)
    ccn_tau_act: float = 1e-3     # s: activation relaxation (CCN above their critical supersaturation join the fog
                                  # section at their critical radius within this time; growth after that is kinetic)
    fog_subgrid: str = "none"     # "mixing_line": activate on the peak supersaturation of the mixing line between the gas
                                  # and the spray drops' surface state (cells holding spray) -- an UPPER BOUND on
                                  # activation in the drops' diffusive boundary layers; "none": the cell's mean S


def thermophoretic_K(a, T_C):
    """Thermophoretic coefficient K (v = -K nu grad T / T) of a water drop of radius a in air at T_C:
    Talbot, Cheng, Schefer & Willis (1980), J. Fluid Mech. 101:737, with C_s = 1.17, C_t = 2.18,
    C_m = 1.14 and the Cunningham constants A, B, C = 1.2, 0.41, 0.88; k_g / k_p = 0.026 / 0.6."""
    T = np.asarray(T_C, float) + 273.15
    lam = MU_G / P_ATM * np.sqrt(np.pi * 8.314 * T / (2 * 0.02897))      # mean free path
    Kn = lam / np.maximum(np.asarray(a, float), 1e-9)
    kr = K_G / 0.6
    Cs, Ct, Cm = 1.17, 2.18, 1.14
    return 2 * Cs * (kr + Ct * Kn) * (1 + Kn * (1.2 + 0.41 * np.exp(-0.88 / Kn))) / \
        ((1 + 3 * Cm * Kn) * (1 + 2 * kr + 2 * Ct * Kn))


def film_conductance(G_kg_s, perimeter, T_C, g=G):
    """Conductance (W/m^2K) across a falling film carrying G_kg_s (kg/s) over `perimeter` (m) at T_C:
    the local Nusselt (1916) laminar thickness delta = (3 mu_l Gamma / (rho_l^2 g))^(1/3), h = k_l / delta,
    times Kutateladze's (1963) wavy-laminar enhancement 0.8 (Re_f / 4)^0.11 for Re_f = 4 Gamma / mu_l
    above 30 (the factor is 1.0 at ~Re_f 30). Also returns delta and Re_f. No film: infinite (delta 0)."""
    from .spray_tower import mu_liquid
    Gam = np.maximum(np.asarray(G_kg_s, float), 0.0) / perimeter
    mu, kl = mu_liquid(T_C), k_liquid(T_C)
    delta = (3 * mu * Gam / (RHO_L ** 2 * g)) ** (1 / 3)
    Re = 4 * Gam / mu
    wavy = np.where(Re > 30, np.maximum(0.8 * (np.maximum(Re, 1e-12) / 4) ** 0.11, 1.0), 1.0)
    h = np.where(delta > 0, kl / np.maximum(delta, 1e-300) * wavy, np.inf)
    return h, delta, Re


def mixing_length(y, R, u_star):
    """Nikuradse's pipe mixing length with van Driest damping."""
    s = 1 - np.clip(y / R, 0, 1)
    lm = R * (0.14 - 0.08 * s ** 2 - 0.06 * s ** 4)
    return lm * (1 - np.exp(-y * u_star / NU_G / 26))


def developed_pipe(R, U, rc, rf, rho):
    """Fully developed profile of THIS turbulence model (so the inlet is
    already developed): tau(r) = tau_w r/R = rho (nu + l^2 |du/dr|) |du/dr|,
    tau_w found by bisection on the bulk velocity. Returns u at rc, nu_t at
    rc, tau_w, friction factor."""
    rr = np.linspace(0, R, 4001)

    def prof(tau_w):
        us = np.sqrt(tau_w / rho)
        tau = tau_w * rr / R
        lm = mixing_length(R - rr, R, us)
        g = np.where(lm > 1e-12, (-NU_G + np.sqrt(NU_G ** 2 + 4 * lm ** 2 * tau / rho)) / (2 * np.maximum(lm, 1e-12) ** 2),
                     tau / (rho * NU_G))
        # u(r) = int_r^R g ds
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(rr))])
        u = cum[-1] - cum
        Ub = np.trapezoid(u * rr, rr) * 2 / R ** 2
        return u, g, lm, Ub

    lo, hi = 1e-6, 50.0
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        if prof(mid)[3] < U:
            lo = mid
        else:
            hi = mid
    tau_w = np.sqrt(lo * hi)
    u, g, lm, Ub = prof(tau_w)
    u *= U / Ub
    nut = lm ** 2 * g
    f = 8 * tau_w / (rho * U ** 2)
    return np.interp(rc, rr, u), np.interp(rc, rr, nut), tau_w, f, (rr, u)


def _no_trend(v):
    """True when the linear trend across the samples is inside their scatter about it."""
    v = np.asarray(v, float)
    t = np.arange(len(v), dtype=float)
    slope, icpt = np.polyfit(t, v, 1)
    return abs(slope) * (len(v) - 1) < 2 * float(np.std(v - (slope * t + icpt)))


def _reversals(v, frac=0.25):
    """Direction reversals of v larger than frac of its range (hysteresis: a reversal counts once the
    series has come back by that much from its running extreme)."""
    v = np.asarray(v, float)
    if len(v) < 3:
        return 0
    thr = frac * float(v.max() - v.min())
    if thr <= 0:
        return 0
    n, d, hi, lo = 0, 0, v[0], v[0]
    for x in v[1:]:
        hi, lo = max(hi, x), min(lo, x)
        if d >= 0 and x < hi - thr:
            n, d, lo = n + (d == 1), -1, x
        elif d <= 0 and x > lo + thr:
            n, d, hi = n + (d == -1), 1, x
    return n


def _drifting(v, k, skip):
    """A monotone creep, not a cycle: the trailing k samples trend beyond their scatter, and the
    history after the first `skip` (start-up) iterations reverses at most once (an overshoot and
    then the creep back); a limit cycle reverses every half period."""
    v = np.asarray(v, float)
    return len(v) >= skip + k and not _no_trend(v[-k:]) and _reversals(v[skip:]) <= 1


class SprayCFD:
    def __init__(self, R, L_spray, L_total, inlet: Inlet, injectors, cfg: CFDConfig = CFDConfig()):
        c = cfg
        self.R, self.Ls, self.L, self.inlet, self.inj, self.cfg = R, L_spray, L_total, inlet, list(injectors), cfg
        g = tuple(float(x) for x in c.gravity)
        if len(g) != 3:
            raise ValueError("CFDConfig.gravity: (gx, gy, gz)")
        self._g_default = g == (0.0, 0.0, -G)
        self._gz = g[2]                                   # axial component (the gas and the mist see this)
        self._gt = float(np.hypot(g[0], g[1]))            # transverse magnitude (spray parcels; mist sink)
        self._gx, self._gy = g[0], g[1]
        if c.dr_core > 0:
            from .spray_tower import core_graded_radial_faces
            self.rf = core_graded_radial_faces(R, c.dr_wall, c.growth, c.dr_core)
        else:
            self.rf = graded_radial_faces(R, c.nr, c.dr_wall, c.growth)
        self.rc = 0.5 * (self.rf[1:] + self.rf[:-1])
        self.nr = nr = len(self.rc)
        self.nz = nz = int(np.ceil(L_total / c.dz))
        self.zf = np.linspace(0, L_total, nz + 1)
        self.zc = 0.5 * (self.zf[1:] + self.zf[:-1])
        self.dzc = np.diff(self.zf)                      # cell lengths
        self.drc = np.diff(self.rf)
        self.ring = np.pi * (self.rf[1:] ** 2 - self.rf[:-1] ** 2)
        self.vol = self.ring[:, None] * self.dzc[None, :]
        self.T_in = inlet.T_C
        self.w_in = float(w_from_pv(inlet.RH * p_sat(inlet.T_C)))
        self.rho_d = float(rho_dry(self.T_in, self.w_in))
        self.rho0 = self.rho_d * (1 + self.w_in)
        self.mdot_air = self.rho_d * inlet.U * np.pi * R ** 2
        if c.turbulence == "sst":
            from .spray_sst import developed_pipe_sst
            u_in, nut_in, k_in, om_in, tau_w, f = developed_pipe_sst(R, inlet.U, self.rc, self.rf, self.rho0, MU_G)
        elif c.turbulence == "mixing_length":
            u_in, nut_in, tau_w, f, _ = developed_pipe(R, inlet.U, self.rc, self.rf, self.rho0)
        else:
            raise ValueError(f"spray_cfd: turbulence {c.turbulence!r} (mixing_length or sst)")
        # inlet face velocities normalized to the exact bulk flow on this grid
        u_in *= inlet.U * np.pi * R ** 2 / (u_in * self.ring).sum()
        self.u_in, self.nut_in, self.f_dev = u_in, nut_in, f
        self.u_star0 = np.sqrt(tau_w / self.rho0)
        # state
        self.u = np.tile(u_in[:, None], (1, nz + 1))          # axial, at z-faces
        self.v = np.zeros((nr + 1, nz))                         # radial, at r-faces
        self.p = np.zeros((nr, nz))
        self.nut = np.tile(nut_in[:, None], (1, nz))
        if c.turbulence == "sst":
            from .spray_sst import TubeSST
            self._sst = TubeSST(self, k_in, om_in)
        self.T = np.full((nr, nz), self.T_in)
        self.w = np.full((nr, nz), self.w_in)
        self.l = np.zeros((nr, nz))
        self.h = np.full((nr, nz), h_moist(self.T_in, self.w_in))
        dm = lognormal_bins(inlet.mist_mmd, inlet.mist_gsd, c.n_mist_bins) if inlet.lwc_kg_m3 > 0 else np.zeros(0)
        self.mist_d0 = dm
        self.mist_m0 = RHO_L * np.pi * dm ** 3 / 6
        self.nb = len(dm)
        lwc_kg = inlet.lwc_kg_m3 / self.rho_d
        self.mist_N0 = (lwc_kg / max(self.nb, 1)) / np.maximum(self.mist_m0, 1e-300)
        self.N = np.tile(self.mist_N0[:, None, None], (1, nr, nz))
        self.M = np.tile((self.mist_N0 * self.mist_m0)[:, None, None], (1, nr, nz))
        self.fog_bin = None
        if c.fog_model == "kohler":
            # the fog section: one more mist bin, empty at the inlet; its drops' dry volume and kappa ride along
            from .ccn import modes_of
            self.ccn_modes = modes_of(c.ccn_modes)
            self.fog_bin = self.nb
            self.nb += 1
            self.mist_d0 = np.append(self.mist_d0, 0.0)
            self.mist_m0 = np.append(self.mist_m0, 0.0)
            self.mist_N0 = np.append(self.mist_N0, 0.0)
            self.N = np.concatenate([self.N, np.zeros((1, nr, nz))])
            self.M = np.concatenate([self.M, np.zeros((1, nr, nz))])
            self.ccn_N0 = sum(m.N_cm3 for m in self.ccn_modes) * 1e6 / self.rho_d   # per kg dry air
            self.Nccn = np.full((nr, nz), self.ccn_N0)                          # interstitial (unactivated) CCN
            self.fogV = np.zeros((nr, nz))                                       # fog drops' dry volume, m^3/kg
            self.fogKV = np.zeros((nr, nz))                                      # kappa-weighted dry volume
            self._act_rate = np.zeros((nr, nz))                                  # activations, 1/s per cell
            self._act_mass = np.zeros((nr, nz))                                  # kg/s per cell vapour -> fog
        elif c.fog_model != "threshold":
            raise ValueError(f"CFDConfig.fog_model {c.fog_model!r}: 'threshold' or 'kohler'")
        self.h_in = float(self.h[0, 0])
        self.rho_ref = self.rho0 + self.rho_d * float(self.M[:, 0, 0].sum() if self.nb else 0.0)
        self.ns = c.n_spray_bins
        self.spray_d0 = [lognormal_bins(j.d_mmd, j.gsd, self.ns) for j in self.inj]
        self.film_state = dict(T=np.full(nz, self.T_in), wet=np.zeros(nz, bool), Gin=np.zeros(nz), Gout=np.zeros(nz),
                               drain=0.0, drain_E=0.0, ambient_loss_W=0.0)
        self._dep_m, self._dep_E = np.zeros(nz), np.zeros(nz)
        self.src = None
        self._u_star = np.full(nz, self.u_star0)
        self._load_b = None

    # ------------------------------------------------------------------ helpers
    def liquid_in_h(self):
        """Liquid whose enthalpy h carries: fog only. Fog moves with the gas;
        mist does not (it settles), and carrying mist enthalpy in h while
        transporting the mist at u - v_settle let liquid pile up in the
        sublayer with too little enthalpy -- T diagnosed at 3 C, S = 7."""
        return self.l

    def liquid_suspended(self):
        return self.l + (self.M.sum(axis=0) if self.nb else 0.0)

    def _buoyant_load(self):
        """Suspended liquid (kg/kg dry air) whose weight the gas carries in the momentum equation: the
        live field, or in the steady outer iteration its under-relaxed copy (see solve)."""
        lb = getattr(self, "_load_b", None)
        return self.liquid_suspended() if lb is None else lb

    def diagnose_T(self):
        self.T = (self.h - self.w * L0) / (CP_A + self.w * CP_V + self.liquid_in_h() * CP_L)
        return self.T

    def cell_velocity(self):
        uc = 0.5 * (self.u[:, 1:] + self.u[:, :-1])
        vc = 0.5 * (self.v[1:, :] + self.v[:-1, :])
        return uc, vc

    def update_turbulence(self, relax=0.5):
        R, nr, nz = self.R, self.nr, self.nz
        uc, vc = self.cell_velocity()
        # wall shear -> local friction velocity
        tw = MU_G * np.abs(uc[-1, :]) / (R - self.rc[-1])
        self._u_star = np.sqrt(np.maximum(tw, 1e-12) / self.rho0)
        dudr = np.gradient(uc, self.rc, axis=0)
        dvdz = np.gradient(vc, self.zc, axis=1) if nz > 1 else 0 * vc
        dudz = (self.u[:, 1:] - self.u[:, :-1]) / self.dzc[None, :]
        dvdr = (self.v[1:, :] - self.v[:-1, :]) / self.drc[:, None]
        vr = vc / self.rc[:, None]
        S2 = 2 * (dudz ** 2 + dvdr ** 2 + vr ** 2) + (dudr + dvdz) ** 2
        y = (R - self.rc)[:, None]
        if self.cfg.turbulence == "sst":
            nut = self._sst.step(self.u, self.v, S2)
        else:
            lm = mixing_length(y, R, self._u_star[None, :])
            nut = lm ** 2 * np.sqrt(S2)
        self.nut = relax * nut + (1 - relax) * self.nut

    def _urms(self, uc):
        """The spray's turbulent velocity scale per cell: with SST sqrt(2k/3); with the mixing
        length u' ~ l_m |S| = sqrt(nu_t |du/dr|), floored at the pipe-core value 0.7 u*."""
        if self.cfg.turbulence == "sst":
            return self._sst.urms()
        return np.maximum(np.sqrt(self.nut * np.abs(np.gradient(uc, self.rc, axis=0))), 0.7 * self.u_star0)

    # ------------------------------------------------------------------ flow
    def _mu_eff(self):
        return MU_G + self.rho0 * self.nut

    def simple(self, n_iter):
        """n_iter SIMPLE iterations with the current spray momentum sources."""
        R, nr, nz, c = self.R, self.nr, self.nz, self.cfg
        rho0 = self.rho0
        rf, rc, zf, zc = self.rf, self.rc, self.zf, self.zc
        dzc, drc, ring = self.dzc, self.drc, self.ring
        src = self.src
        res_hist = []
        for _ in range(n_iter):
            self.update_turbulence()
            mu = self._mu_eff()
            u, v, p = self.u, self.v, self.p
            # buoyancy per cell (N/m^3, +z), Boussinesq on the moist-air density
            if c.buoyancy:
                # moist air + suspended (mist/fog) liquid loading, relative to the inlet mixture
                rho_c = rho_dry(self.T, self.w) * (1 + self.w) + self.rho_d * self._buoyant_load()
                fb = -(rho_c - self.rho_ref) * G if self._g_default else (rho_c - self.rho_ref) * self._gz
            else:
                fb = np.zeros((nr, nz))
            # ---------------- u (z-faces j = 1..nz-1)
            J = np.arange(1, nz)
            dzu = zc[1:] - zc[:-1]                                  # (nz-1)
            A = ring[:, None]
            Fz_top = rho0 * 0.5 * (u[:, J] + u[:, J + 1]) * A
            Fz_bot = rho0 * 0.5 * (u[:, J - 1] + u[:, J]) * A
            vbar_out = 0.5 * (v[1:, J - 1] + v[1:, J])               # (nr, nz-1) at rf[1..nr]
            vbar_in = 0.5 * (v[:-1, J - 1] + v[:-1, J])
            Fr_out = rho0 * vbar_out * 2 * np.pi * rf[1:, None] * dzu[None, :]
            Fr_in = rho0 * vbar_in * 2 * np.pi * rf[:-1, None] * dzu[None, :]
            D_top = mu[:, J] * A / dzc[J][None, :]
            D_bot = mu[:, J - 1] * A / dzc[J - 1][None, :]
            mu_rf = 0.25 * (mu[1:, J - 1] + mu[1:, J] + mu[:-1, J - 1] + mu[:-1, J])   # at rf[1..nr-1]
            D_out = np.zeros((nr, nz - 1))
            D_out[:-1] = mu_rf * 2 * np.pi * rf[1:-1, None] * dzu[None, :] / (rc[1:] - rc[:-1])[:, None]
            D_in = np.zeros((nr, nz - 1))
            D_in[1:] = D_out[:-1]
            D_wall = MU_G * 2 * np.pi * R * dzu / (R - rc[-1])
            aT = D_top + np.maximum(-Fz_top, 0)
            aB = D_bot + np.maximum(Fz_bot, 0)
            aN = D_out + np.maximum(-Fr_out, 0)
            aN[-1] = 0.0
            aS = D_in + np.maximum(Fr_in, 0)
            aS[0] = 0.0
            aP = (D_top + np.maximum(Fz_top, 0)) + (D_bot + np.maximum(-Fz_bot, 0)) \
                + (D_out + np.maximum(Fr_out, 0)) + (D_in + np.maximum(-Fr_in, 0))
            # wall (u = 0 through the sublayer) replaces the outer link; the axis face has zero area
            aP[-1] += D_wall - D_out[-1] - np.maximum(Fr_out[-1], 0)
            aP[0] -= D_in[0] + np.maximum(-Fr_in[0], 0)
            vol_u = A * dzu[None, :]
            b = (p[:, J - 1] - p[:, J]) * A + 0.5 * (fb[:, J - 1] + fb[:, J]) * vol_u
            if src is not None:
                Su = 0.5 * (src["Fz"][:, J - 1] + src["Fz"][:, J])
                Cu = 0.5 * (src["Cz"][:, J - 1] + src["Cz"][:, J])
                aP = aP + Cu
                b = b + Su + Cu * src["u_star"][:, J]          # Patankar: S = S* - C (u - u*), u* = flow the trace saw
            # Dirichlet inlet (j-1 = 0) and outlet (j+1 = nz, extrapolated) neighbours
            b[:, 0] += aB[:, 0] * u[:, 0]
            aB0 = aB.copy()
            aB0[:, 0] = 0
            b[:, -1] += aT[:, -1] * u[:, nz]
            aT0 = aT.copy()
            aT0[:, -1] = 0
            aPr = aP / c.alpha_u
            b = b + (1 - c.alpha_u) * aPr * u[:, J]
            un = self._solve5(aPr, aT0, aB0, aN, aS, b, nr, nz - 1)
            du = A / aPr
            # ---------------- v (r-faces i = 1..nr-1, all z cells)
            I = np.arange(1, nr)
            Av = np.pi * (rc[I] ** 2 - rc[I - 1] ** 2)[:, None]
            dzv = dzc[None, :]
            Fo = rho0 * 0.5 * (v[I, :] + v[I + 1, :]) * 2 * np.pi * rc[I, None] * dzv
            Fi = rho0 * 0.5 * (v[I - 1, :] + v[I, :]) * 2 * np.pi * rc[I - 1, None] * dzv
            wgt = ((rf[I] - rc[I - 1]) / (rc[I] - rc[I - 1]))[:, None]
            u_rf = (1 - wgt) * u[I - 1, :] + wgt * u[I, :]                   # (nr-1, nz+1) at rf[i]
            Ft = rho0 * u_rf[:, 1:] * Av
            Fb = rho0 * u_rf[:, :-1] * Av
            Do = mu[I, :] * 2 * np.pi * rc[I, None] * dzv / drc[I, None]
            Di = mu[I - 1, :] * 2 * np.pi * rc[I - 1, None] * dzv / drc[I - 1, None]
            mu_zf = 0.5 * (mu[I - 1, :] + mu[I, :])
            Dt = np.zeros((nr - 1, nz))
            Dt[:, :-1] = 0.5 * (mu_zf[:, :-1] + mu_zf[:, 1:]) * Av / (zc[1:] - zc[:-1])[None, :]
            Db = np.zeros((nr - 1, nz))
            Db[:, 1:] = Dt[:, :-1]
            Db_in = mu_zf[:, 0] * Av[:, 0] / (0.5 * dzc[0])
            aNv = Do + np.maximum(-Fo, 0)
            aSv = Di + np.maximum(Fi, 0)
            aTv = Dt + np.maximum(-Ft, 0)
            aBv = Db + np.maximum(Fb, 0)
            aTv[:, -1] = 0.0                              # outlet: zero gradient
            aPv = (Do + np.maximum(Fo, 0)) + (Di + np.maximum(-Fi, 0)) + (Dt + np.maximum(Ft, 0)) + (Db + np.maximum(-Fb, 0))
            aPv[:, -1] -= Dt[:, -1]                       # (Dt is 0 there anyway)
            aPv[:, 0] += Db_in                            # inlet v = 0
            aBv[:, 0] = 0.0
            vol_v = Av * dzv
            aPv = aPv + 2 * mu_zf * vol_v / rf[I, None] ** 2     # hoop stress
            bv = (p[I - 1, :] - p[I, :]) * 2 * np.pi * rf[I, None] * dzv
            if src is not None:
                Sv = 0.5 * (src["Fr"][I - 1, :] + src["Fr"][I, :])
                Cv = 0.5 * (src["Cr"][I - 1, :] + src["Cr"][I, :])
                aPv = aPv + Cv
                bv = bv + Sv + Cv * src["v_star"][I, :]
            # axis (i-1 = 0) and wall (i+1 = nr) v are zero: drop those links
            aSv[0] = 0.0
            aNv[-1] = 0.0
            aPvr = aPv / c.alpha_u
            bv = bv + (1 - c.alpha_u) * aPvr * v[I, :]
            vn = self._solve5(aPvr, aTv, aBv, aNv, aSv, bv, nr - 1, nz)
            dv = 2 * np.pi * rf[I, None] * dzv / aPvr
            # ---------------- pressure correction
            ustar = u.copy()
            ustar[:, J] = un
            vstar = v.copy()
            vstar[I, :] = vn
            # outlet: zero-gradient, scaled to global mass balance
            m_in = (ustar[:, 0] * ring).sum()
            m_last = (ustar[:, nz - 1] * ring).sum()
            ustar[:, nz] = ustar[:, nz - 1] * m_in / m_last if abs(m_last) > 1e-12 else ustar[:, 0]
            imb = rho0 * ((ustar[:, 1:] - ustar[:, :-1]) * ring[:, None]
                          + vstar[1:, :] * 2 * np.pi * rf[1:, None] * dzc[None, :]
                          - vstar[:-1, :] * 2 * np.pi * rf[:-1, None] * dzc[None, :])
            aTp = np.zeros((nr, nz))
            aBp = np.zeros((nr, nz))
            aNp = np.zeros((nr, nz))
            aSp = np.zeros((nr, nz))
            aTp[:, :-1] = rho0 * du * ring[:, None]          # face j+1 (interior faces 1..nz-1)
            aBp[:, 1:] = rho0 * du * ring[:, None]
            aNp[:-1, :] = rho0 * dv * 2 * np.pi * rf[I, None] * dzc[None, :]
            aSp[1:, :] = aNp[:-1, :]
            aPp = aTp + aBp + aNp + aSp
            aPp[-1, -1] += 1e3 * aPp.max()                  # pin one cell (outlet corner)
            pc = self._solve5(aPp, aTp, aBp, aNp, aSp, -imb, nr, nz)
            ustar[:, J] += du * (pc[:, J - 1] - pc[:, J])
            vstar[I, :] += dv * (pc[I - 1, :] - pc[I, :])
            m_last = (ustar[:, nz - 1] * ring).sum()
            ustar[:, nz] = ustar[:, nz - 1] * m_in / m_last
            self.u, self.v = ustar, vstar
            self.p = p + c.alpha_p * pc
            res_hist.append(float(np.abs(imb).sum() / (rho0 * m_in)))
        return res_hist

    @staticmethod
    def _mat5(aP, aT, aB, aN, aS, ni, nj):
        n = ni * nj
        up = -aT.ravel()[:-1].copy()
        up[np.arange(1, n) % nj == 0] = 0.0
        lo = -aB.ravel()[1:].copy()
        lo[np.arange(1, n) % nj == 0] = 0.0
        return sp.diags([aP.ravel(), up, lo, -aN.ravel()[:-nj], -aS.ravel()[nj:]], [0, 1, -1, nj, -nj],
                        shape=(n, n), format="csr")

    @staticmethod
    def _solve5(aP, aT, aB, aN, aS, b, ni, nj):
        """Solve aP x = aT x(j+1) + aB x(j-1) + aN x(i+1) + aS x(i-1) + b on an
        (ni, nj) block, row-major (i*nj + j)."""
        n = ni * nj
        main = aP.ravel()
        up = -aT.ravel()[:-1].copy()
        up[np.arange(1, n) % nj == 0] = 0.0          # no wrap across i
        lo = -aB.ravel()[1:].copy()
        lo[np.arange(1, n) % nj == 0] = 0.0
        far_up = -aN.ravel()[:-nj]
        far_lo = -aS.ravel()[nj:]
        M = sp.diags([main, up, lo, far_up, far_lo], [0, 1, -1, nj, -nj], shape=(n, n), format="csc")
        return gridsolve.solve(M, b.ravel(), ni, nj).reshape(ni, nj)

    # ------------------------------------------------------------------ scalars
    def _scalar_operator(self, Fz_extra=None, molecular=True, Fr_extra=None, gam_mol=None):
        """Upwind/central FV coefficients for a cell scalar with the current
        flow (plus an optional drift: Fz_extra at the z-faces, Fr_extra at the
        interior r-faces). Returns (aP, aT, aB, aN, aS, inflow_coeff_at_inlet, kwall_unit)."""
        R, nr, nz = self.R, self.nr, self.nz
        rf, rc, dzc, ring = self.rf, self.rc, self.dzc, self.ring
        rho0 = self.rho_d          # scalars are per kg of dry air: the carrier is the dry-air flux
        u = self.u if Fz_extra is None else self.u + Fz_extra
        Fz = rho0 * u * ring[:, None]                         # (nr, nz+1), +z
        v = self.v
        if Fr_extra is not None:
            v = v.copy()
            v[1:-1] += Fr_extra[1:-1]                         # axis and wall faces stay closed
        Fr = rho0 * v * 2 * np.pi * rf[:, None] * dzc[None, :]   # (nr+1, nz), +r
        Dm = D_MOL if molecular else 0.0
        Gam = rho0 * (Dm + self.nut / SC_T)
        Gam_in = Gam                                          # the inlet face: as _boundary_flux accounts it
        if gam_mol is not None:                               # local molecular transport (kg/m s) per cell
            Gam = gam_mol + rho0 * self.nut / SC_T
        Gz = 0.5 * (Gam[:, 1:] + Gam[:, :-1])
        Dz = Gz * ring[:, None] / (self.zc[1:] - self.zc[:-1])[None, :]   # interior z-faces 1..nz-1
        Gr_ = 0.5 * (Gam[1:, :] + Gam[:-1, :])
        Dr = Gr_ * 2 * np.pi * rf[1:-1, None] * dzc[None, :] / (rc[1:] - rc[:-1])[:, None]   # r-faces 1..nr-1
        aT = np.zeros((nr, nz))
        aB = np.zeros((nr, nz))
        aN = np.zeros((nr, nz))
        aS = np.zeros((nr, nz))
        aP = np.zeros((nr, nz))
        # top faces (j+1): interior + outlet
        Ft = Fz[:, 1:]
        aT[:, :-1] = Dz + np.maximum(-Ft[:, :-1], 0)
        aP[:, :-1] += Dz + np.maximum(Ft[:, :-1], 0)
        aP[:, -1] += np.maximum(Ft[:, -1], 0)                 # outflow (zero gradient)
        # bottom faces (j): interior + inlet
        Fb = Fz[:, :-1]
        aB[:, 1:] = Dz + np.maximum(Fb[:, 1:], 0)
        aP[:, 1:] += Dz + np.maximum(-Fb[:, 1:], 0)
        D_in = Gam_in[:, 0] * ring / (0.5 * dzc[0])
        inlet = D_in + np.maximum(Fb[:, 0], 0)                # coefficient on the inlet value
        aP[:, 0] += D_in + np.maximum(-Fb[:, 0], 0)
        # radial faces
        Fo = Fr[1:-1, :]
        aN[:-1] = Dr + np.maximum(-Fo, 0)
        aP[:-1] += Dr + np.maximum(Fo, 0)
        aS[1:] = Dr + np.maximum(Fo, 0)
        aP[1:] += Dr + np.maximum(-Fo, 0)
        if gam_mol is None:
            kwall = 2 * np.pi * R * dzc * rho0 * D_MOL / (R - rc[-1])
        else:
            kwall = 2 * np.pi * R * dzc * gam_mol[-1] / (R - rc[-1])
        return aP, aT, aB, aN, aS, inlet, kwall, Fz

    def solve_scalars(self, sweeps=2):
        """w, h (with the spray's drop temperature and the wall film temperature
        when present, all in one implicit system), then fog and mist."""
        nr, nz, nb = self.nr, self.nz, self.nb
        rho0, vol = self.rho_d, self.vol
        aP0, aT, aB, aN, aS, inlet, kwall, Fz = self._scalar_operator()
        src = self.src
        ccn = self.inlet.ccn_per_m3
        for _ in range(sweeps):
            T = self.diagnose_T()
            rd = rho_dry(T, self.w)
            D = vapor_diffusivity(T)
            # ---- mist transport operators (settling drift, scavenging, deposition) per bin, lagged state
            mops = []
            scav_split = []   # per bin (KF, Kc_top) as kg air/s sink coefficients, when the fate split is on
            if nb:
                self._vs_face = []
                for k_ in range(nb):
                    a_k = self._mist_radius(k_)
                    vs = terminal_velocity(a_k)
                    if not self._g_default:          # Stokes-like: the axial settling scales with the axial g
                        vs = vs * (-self._gz / G)
                    vs_face = np.concatenate([vs[:, :1], 0.5 * (vs[:, 1:] + vs[:, :-1]), vs[:, -1:]], axis=1)
                    # in the sublayer the gas is slower than the settling speed; rather than pile up there
                    # against the updraft, drops keep drifting up at no less than 20% of the gas velocity
                    vs_face = np.where(self.u > 0, np.minimum(vs_face, 0.8 * self.u), vs_face)
                    self._vs_face.append(vs_face)
                    vph = self._phoretic_drift(a_k) if self.cfg.mist_phoresis else None
                    op = self._scalar_operator(Fz_extra=-vs_face, molecular=False, Fr_extra=vph)
                    fate_split = src is not None and self.cfg.mist_scavenge_fate
                    if fate_split:
                        ksc, KF, Kct = self._scavenge_rate(a_k, by_fate=True)
                        scav_split.append((rho0 * KF * vol[None], rho0 * Kct * vol[None]))
                    else:
                        ksc = self._scavenge_rate(a_k) if src is not None else np.zeros((nr, nz))
                    kdep_k = self._mist_deposition(a_k)
                    if vph is not None:
                        # phoretic flux through the wall face: deposition (a drift away from the wall brings
                        # nothing in -- there is no mist at the wall)
                        kdep_k[-1, :] += rho0 * np.maximum(vph[-1, :], 0.0) * 2 * np.pi * self.R * self.dzc
                    mops.append((op, rho0 * ksc * vol, kdep_k))   # kg air/s equivalent sinks
            # ---- mist exchange linearization (wet-bulb sensitivity)
            liq = []          # suspended liquids exchanging with the vapor, solved WITH w and h (see _coupled_solve)
            if nb:
                a_m = np.stack([self._mist_radius(k_) for k_ in range(nb)])
                vt = terminal_velocity(a_m)
                nu_, sh_ = transfer_numbers(a_m, vt, rd[None])
                Td = wet_bulb(a_m, 0.0, T[None], self.w[None], rd[None], nu_, sh_, iters=5)
                md, _ = drop_rates(a_m, 0.0, Td, T[None], self.w[None], rd[None], nu_, sh_)
                g = 2 * np.pi * a_m * sh_ * D[None] * rd[None]
                beta = latent(Td) * dp_sat_dT(Td) / (R_V * (Td + 273.15)) / rd[None] * g / (2 * np.pi * a_m * nu_ * K_G)
                ge = g / (1 + beta)
                ws_eff = self.w[None] - md / np.maximum(ge, 1e-300)       # md = ge (w - ws_eff)
                coef = rho0 * self.N * ge * vol[None]                       # kg/s per unit w
                # w_s's slope in the GAS temperature (md = ge (w - w_s) with the wet bulb moving with T)
                wsT = dp_sat_dT(Td) / (R_V * (Td + 273.15)) / rd[None]
                kf = self.fog_bin
                if kf is not None:
                    # the fog section: Maxwell-Mason with Fuchs corrections, kappa-Koehler equilibrium on its
                    # drops' mean dry radius and kappa (stonelab.ccn.fog_exchange)
                    from .ccn import fog_exchange
                    r_f, rd_f, kap_f = self._fog_state()
                    ge_f, ws_f, wsT_f = fog_exchange(r_f, rd_f, kap_f, T, alpha_c=self.cfg.ccn_alpha_c, D=D,
                                                     rho_a=rd * (1 + self.w))
                    coef[kf] = rho0 * self.N[kf] * ge_f * vol
                    ws_eff[kf], wsT[kf] = ws_f, wsT_f
                for k_ in range(nb):
                    (aPm, aTm, aBm, aNm, aSm, inm, _, _), ksc_v, kdep = mops[k_]
                    bM = np.zeros((nr, nz))
                    bM[:, 0] += inm * self.mist_N0[k_] * self.mist_m0[k_]
                    liq.append(dict(A=self._mat5(aPm + ksc_v + kdep, aTm, aBm, aNm, aSm, nr, nz), b=bM, c=coef[k_], wsT=wsT[k_],
                                    ws=ws_eff[k_], X=self.M[k_], in_h=False))
            # ---- fog (the original threshold model; with fog_model="kohler" the fog is the last mist section)
            Sat = self.w / w_sat(T)
            if self.fog_bin is not None:
                Sat = np.zeros_like(Sat)          # no threshold fog
            fog_on = (self.l > 1e-9) | (Sat > 1 + S_ACT)
            r_f = np.maximum((3 * rho0 * self.l / (4 * np.pi * RHO_L * ccn)) ** (1 / 3), R_FOG0)
            Tfg = wet_bulb(r_f, 0.0, T, self.w, rd, 2.0, 2.0, iters=4)
            mf, _ = drop_rates(r_f, 0.0, Tfg, T, self.w, rd, 2.0, 2.0)
            gf = 2 * np.pi * r_f * 2.0 * D * rd
            betaf = latent(Tfg) * dp_sat_dT(Tfg) / (R_V * (Tfg + 273.15)) / rd * gf / (2 * np.pi * r_f * 2.0 * K_G)
            gfe = gf / (1 + betaf)
            wsf = self.w - mf / np.maximum(gfe, 1e-300)
            fcoef = np.where(fog_on, ccn * gfe * vol, 0.0)       # ccn is per m^3: no carrier density
            wsTf = dp_sat_dT(Tfg) / (R_V * (Tfg + 273.15)) / rd
            if self.fog_bin is None:
                liq.append(dict(A=self._mat5(aP0, aT, aB, aN, aS, nr, nz), b=np.zeros((nr, nz)), c=fcoef, ws=wsf,
                                wsT=wsTf, X=self.l, in_h=True))
            # ---- vapor + enthalpy (+ drop temperature, + film temperature, + suspended liquid): one implicit system
            bw = np.zeros((nr, nz))
            bw[:, 0] += inlet * self.w_in
            bh = np.zeros((nr, nz))
            bh[:, 0] += inlet * self.h_in
            if self.fog_bin is not None:
                # CCN activation at the lagged supersaturation: vapour -> fog liquid at the critical radius, the same
                # kg/s out of w (and its liquid enthalpy out of h) as into the fog section's M
                am = self._activate(T)
                liq[self.fog_bin]["b"] = liq[self.fog_bin]["b"] + am
                bw -= am
                bh -= am * CP_L * T
            # mist caught by drops that then evaporate becomes vapour (lagged one sweep): the liquid's
            # enthalpy enters h, so its latent heat is taken from the gas
            sev = getattr(self, "_scav_evap", None)
            if sev is not None and nb and self.cfg.mist_scavenge_fate:
                bw += sev
                bh += sev * CP_L * T
                self._scav_evap_applied = float(sev.sum())
                self._scav_evap_applied_E = float((sev * CP_L * T).sum())
            else:
                self._scav_evap_applied = self._scav_evap_applied_E = 0.0
            QT = None
            if nb:
                # Mist is not in h, but its liquid follows the gas temperature: mist carried into a cell
                # from a warmer one gives that sensible heat to the gas there (and takes it from a colder
                # one). Without it, mist cooled or warmed with the gas changed its enthalpy (cp_l = 4.2
                # kJ/kgK, ~4x the air's per kg) with no counterpart in h: 100 g/m^3 is 0.1 kg/kg, so ~40 %
                # of the gas's own sensible change went missing. Implicit in the gas temperature: where
                # mist piles up (the sublayer of a cold wall, kg/kg) its heat capacity dwarfs the gas's,
                # and lagged it swung the near-wall T by tens of K per sweep.
                QT, bq = self._mist_heat_operator(mops)
                bh += bq
            if self.cfg.molecular_props == "local":
                opw, oph, Xh = self._local_operators(T)
                w_new, h_new, X_new, rates = self._coupled_solve(opw[0], bw, oph[0], bh, *opw[1:5], opw[6], liq=liq,
                                                                 T=T, QT=QT, nb_h=oph[1:5], kwall_h=oph[6], Xh=Xh)
            elif self.cfg.molecular_props == "constant":
                w_new, h_new, X_new, rates = self._coupled_solve(aP0, bw, aP0.copy(), bh, aT, aB, aN, aS, kwall, liq=liq,
                                                                 T=T, QT=QT)
            else:
                raise ValueError(f"molecular_props {self.cfg.molecular_props!r}: 'constant' or 'local'")
            w_new, h_new = self._bound_scalars(w_new, h_new)
            self.w = w_new
            if self.fog_bin is None:
                self.l = np.maximum(X_new[-1], 0.0)
            # ---- mist
            if nb:
                self.scav = np.zeros((nb, nr, nz))
                mist_cond = np.zeros((nr, nz))
                mist_dep = np.zeros(nz)
                for k_ in range(nb):
                    (aPm, aTm, aBm, aNm, aSm, inm, _, _), ksc_v, kdep = mops[k_]
                    bN = np.zeros((nr, nz))
                    bN[:, 0] += inm * self.mist_N0[k_]
                    if k_ == self.fog_bin:
                        bN += self._act_rate
                        # the fog drops' dry volume and kappa-volume move (settle, deposit, are scavenged) with them
                        Aop = (aPm + ksc_v + kdep, aTm, aBm, aNm, aSm)
                        self.fogV = np.maximum(self._solve5(*Aop, self._act_rate * self._act_v, nr, nz), 0.0)
                        self.fogKV = np.maximum(self._solve5(*Aop, self._act_rate * self._act_v * self._act_k, nr, nz), 0.0)
                    self.N[k_] = np.maximum(self._solve5(aPm + ksc_v + kdep, aTm, aBm, aNm, aSm, bN, nr, nz), 0.0)
                    Mn = np.maximum(X_new[k_], 0.0)
                    self.scav[k_] = ksc_v * Mn
                    mist_dep += (kdep * Mn).sum(axis=0)
                    mist_cond += rates[k_]
                    self.M[k_] = Mn
                    # drops evaporated below A_MIST_MIN are gone: their number goes with them (a bin
                    # holding its inlet number with no liquid kept a finite evaporation conductance --
                    # vapor from nothing -- and regrew from nothing next to a cold wall)
                    if k_ == self.fog_bin:
                        # fog drops sit on their haze branch below 0.1 um (a 20 nm CCN at S = 1: ~50 nm); the number
                        # removed with no liquid takes its dry volume along
                        Nc = np.minimum(self.N[k_], Mn / (RHO_L * 4 / 3 * np.pi * A_FOG_MIN ** 3))
                        keep = np.where(self.N[k_] > 0, Nc / np.maximum(self.N[k_], 1e-300), 1.0)
                        self.N[k_], self.fogV, self.fogKV = Nc, self.fogV * keep, self.fogKV * keep
                    else:
                        self.N[k_] = np.minimum(self.N[k_], Mn / (RHO_L * 4 / 3 * np.pi * A_MIST_MIN ** 3))
                self._mist_cond = mist_cond
                # deposited mist joins the wall film (at the near-wall gas temperature)
                self._mist_dep_own = mist_dep.copy()
                mist_dep_E = mist_dep * CP_L * self.T[-1, :]
                if scav_split:
                    # scavenged mist follows its collectors (cfg.mist_scavenge_fate): per fate, kg/s per cell
                    sF = np.zeros((N_FATES, nr, nz))
                    top_c = 0.0
                    for k_, (KF_v, Kct_v) in enumerate(scav_split):
                        Mn = self.M[k_]
                        sF += KF_v * Mn[None]
                        top_c = top_c + (Kct_v * Mn[None]).sum(axis=(1, 2))
                    self.scav_by_fate = sF
                    self.scav_top_cls = np.asarray(top_c, float)
                    # caught by drops that hit the wall: into the film at the capture height
                    wall = sF[FATES.index("wall")].sum(axis=0)
                    mist_dep = mist_dep + wall
                    mist_dep_E = mist_dep_E + (sF[FATES.index("wall")] * CP_L * self.T).sum(axis=0)
                    self._scav_evap = sF[FATES.index("evaporated")].copy()
                else:
                    self.scav_by_fate, self.scav_top_cls, self._scav_evap = None, None, None
                self._mist_dep = mist_dep
                self._mist_dep_E = mist_dep_E
            self.h = h_new
            self.diagnose_T()
        self._Fz = Fz

    def _local_operators(self, T):
        """(w operator, h operator, X) for molecular_props="local": vapor diffuses with rho_d(T, w) D_v(T),
        heat with k(T, x_v) / cp_m (h is per kg dry air, so Gamma_h grad h = k grad T + h_v Gamma_h grad w).
        The vapor's enthalpy then diffuses at Gamma_h instead of Gamma_w; X (nr*nz square, applied to w in
        the h rows) adds h_v (Gamma_w - Gamma_h) grad w back, face by face (conservative: what one cell
        loses its neighbour gains). The wall half-cell's share is added in _coupled_solve."""
        w = self.w
        rd = rho_dry(T, w)
        gw = rd * vapor_diffusivity(T)
        x_v = pv_from_w(w) / P_ATM
        TK = np.asarray(T, float) + 273.15
        k_mix = (1 - x_v) * 0.0241 * (TK / 273.15) ** 0.9 + x_v * (1.0e-4 * TK - 0.0124)
        gh = k_mix / (CP_A + w * CP_V)
        opw = self._scalar_operator(gam_mol=gw)
        oph = self._scalar_operator(gam_mol=gh)
        nr, nz = self.nr, self.nz
        hv = L0 + CP_V * np.asarray(T, float)
        idx = np.arange(nr * nz).reshape(nr, nz)
        rows, cols, vals = [], [], []
        def link(P, N, c):
            rows.extend([P, P, N, N]); cols.extend([P, N, N, P]); vals.extend([c, -c, c, -c])
        dN = (opw[3] - oph[3])[:-1]                            # radial faces i | i+1: the diffusive parts differ
        cN = 0.5 * (hv[:-1] + hv[1:]) * dN
        link(idx[:-1].ravel(), idx[1:].ravel(), cN.ravel())
        dT = (opw[1] - oph[1])[:, :-1]                         # axial faces j | j+1
        cT = 0.5 * (hv[:, :-1] + hv[:, 1:]) * dT
        link(idx[:, :-1].ravel(), idx[:, 1:].ravel(), cT.ravel())
        Xh = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                           shape=(nr * nz, nr * nz)).tocsr()
        self._hv_wall = hv[-1]
        return opw, oph, Xh

    def _fog_diagnostics(self, ks, G_ls, mist_out_b):
        """CCN fog (fog_model="kohler"): activation, and the fog section at the corona handoff (z = Ls) and outlet."""
        kf = self.fog_bin
        r_f, rd_f, kap = self._fog_state()
        S = self.w / w_sat(self.T)
        vol = self.vol[:, :ks]
        Nf = self.N[kf][:, ks - 1]
        nflux = np.maximum(G_ls, 0.0) * Nf                    # drops/s per ring crossing Ls
        a = r_f[:, ks - 1]
        tot = float(nflux.sum())
        return dict(activated_per_s=float(self._act_rate.sum()),
                    activated_mass_kg_s=float(self._act_mass.sum()),
                    handoff_number_per_s=tot,
                    handoff_mass_kg_s=float((np.maximum(G_ls, 0.0) * self.M[kf][:, ks - 1]).sum()),
                    handoff_r_mean=float((nflux * a).sum() / tot) if tot > 0 else 0.0,
                    handoff_r_ring=a.tolist(), handoff_nflux_ring=nflux.tolist(),
                    handoff_rd_mean=float((nflux * rd_f[:, ks - 1]).sum() / tot) if tot > 0 else 0.0,
                    outlet_mass_kg_s=float(mist_out_b[kf]),
                    ccn_interstitial_frac_handoff=float((np.maximum(G_ls, 0) * self.Nccn[:, ks - 1]).sum()
                                                        / max((np.maximum(G_ls, 0)).sum() * self.ccn_N0, 1e-300)),
                    S_max_spray=float(S[:, :ks].max()), vf_supersat_spray=float(vol[S[:, :ks] > 1].sum() / vol.sum()))

    def _fog_state(self):
        """Fog section per cell: (mean wet radius, mean dry radius, mean kappa); empty cells get a nominal haze drop."""
        kf = self.fog_bin
        N = self.N[kf]
        has = N > 1e-300
        vd = np.where(has, self.fogV / np.maximum(N, 1e-300), 4 / 3 * np.pi * (0.05e-6) ** 3)
        rd_f = np.maximum((vd / (4 / 3 * np.pi)) ** (1 / 3), 1e-9)
        kap = np.where(self.fogV > 0, self.fogKV / np.maximum(self.fogV, 1e-300), 0.3)
        kap = np.clip(kap, 1e-3, 2.0)
        r_f = np.maximum(self._mist_radius(kf), rd_f * 1.001)
        return r_f, rd_f, kap

    def _activate(self, T):
        """Interstitial CCN (transported with the gas, turbulent diffusion only) activated where the supersaturation
        (lagged; cfg.fog_subgrid="mixing_line": the drops' boundary-layer peak where there is spray) exceeds their
        kappa-Koehler critical value. The CCN with the lowest critical supersaturation go first: in a cell at s the
        number that may remain is N_tot (1 - F(s)), and the excess relaxes to it within cfg.ccn_tau_act. Sets the
        activation rate (1/s per cell) and the activated drops' mean dry volume and kappa for the fog section;
        returns the vapour (kg/s per cell) condensed into them at their critical radius."""
        from .ccn import activated, kelvin_A, mixing_line_peak
        c = self.cfg
        nr, nz = self.nr, self.nz
        s = self.w / w_sat(T) - 1
        if c.fog_subgrid == "mixing_line":
            Td = getattr(self, "_Td_euler", None)
            if self.src is not None and Td is not None and "Cap" in self.src:
                sp_on = self.src["Cap"] > 0
                s_bl = mixing_line_peak(Td, w_sat(Td), T, self.w) - 1
                s = np.where(sp_on, np.maximum(s, s_bl), s)
        elif c.fog_subgrid != "none":
            raise ValueError(f"CFDConfig.fog_subgrid {c.fog_subgrid!r}: 'none' or 'mixing_line'")
        Na, Va, KVa = activated(self.ccn_modes, s, T)
        Na, Va, KVa = Na / self.rho_d, Va / self.rho_d, KVa / self.rho_d       # per kg dry air
        # liquid each activated drop starts with: its critical radius, mode by mode (number-weighted), capped at
        # R_ACT_MAX -- a large CCN's critical radius (r_c ~ rd^1.5: tens of um for a 1 um salt core) is never reached
        # in the time it takes to activate; it joins at a kinetically limited size and grows from there
        A = kelvin_A(T)
        mw_num = np.zeros_like(s)
        for m in self.ccn_modes:
            n1, v1, _ = activated((m,), s, T)
            rd1 = (np.where(n1 > 0, v1 / np.maximum(n1, 1e-300), 0.0) / (4 / 3 * np.pi)) ** (1 / 3)
            rc1 = np.minimum(np.sqrt(3 * m.kappa * rd1 ** 3 / A), np.maximum(R_ACT_MAX, 1.001 * rd1))
            mw_num = mw_num + n1 * RHO_L * 4 / 3 * np.pi * np.maximum(rc1 ** 3 - rd1 ** 3, 0.0)
        m_w = np.where(Na > 0, mw_num / self.rho_d / np.maximum(Na, 1e-300), 0.0)
        floor = self.ccn_N0 - Na
        on = (s > 0) & (self.Nccn > floor)
        Ka = np.where(on, self.rho_d * self.vol / max(c.ccn_tau_act, 1e-9), 0.0)
        aP, aT, aB, aN, aS, inl, _, _ = self._scalar_operator(molecular=False)
        b = Ka * floor
        b[:, 0] += inl * self.ccn_N0
        Ni = self._solve5(aP + Ka, aT, aB, aN, aS, b, nr, nz)
        rate = np.maximum(Ka * (Ni - floor), 0.0)
        self.Nccn = np.maximum(Ni, 0.0)
        v = np.where(Na > 0, Va / np.maximum(Na, 1e-300), 0.0)
        kap = np.where(Va > 0, KVa / np.maximum(Va, 1e-300), 0.3)
        self._act_rate, self._act_v, self._act_k = rate, v, kap
        self._act_mass = rate * m_w
        return self._act_mass

    def _mist_radius(self, k):
        """Mean drop radius of mist bin k per cell (m)."""
        a = np.maximum((self.M[k] / np.maximum(self.N[k], 1e-300) / (RHO_L * 4 / 3 * np.pi)) ** (1 / 3), 1e-8)
        if k == self.fog_bin:
            # liquid without drops (round-off where no fog has arrived, or the number capped away) must not read as
            # one giant drop: the fog section's drops stay below 50 um
            a = np.minimum(a, 50e-6)
        return a

    def _mist_heat_operator(self, mops):
        """(Q, b): the heat the mist gives the gas, W per cell, = b - Q @ T. Each cell receives
        cp_l sum_nb a_nb M_nb (T_nb - T) -- the liquid transported in from each neighbour (the FV links
        of that bin's mist operator, lagged M) arriving at the neighbour's temperature and taking this
        cell's -- plus the inlet stream's mist at T_in."""
        nr, nz = self.nr, self.nz
        cT, cB, cN, cS, dg = (np.zeros((nr, nz)) for _ in range(5))
        b = np.zeros((nr, nz))
        for k, ((_, aT, aB, aN, aS, inm, _, _), _, _) in enumerate(mops):
            M = self.M[k]
            cT[:, :-1] += aT[:, :-1] * M[:, 1:]
            cB[:, 1:] += aB[:, 1:] * M[:, :-1]
            cN[:-1] += aN[:-1] * M[1:]
            cS[1:] += aS[1:] * M[:-1]
            m_in = inm * self.mist_N0[k] * self.mist_m0[k]
            dg[:, 0] += m_in
            b[:, 0] += CP_L * m_in * self.T_in
        dg += cT + cB + cN + cS
        return self._mat5(CP_L * dg, CP_L * cT, CP_L * cB, CP_L * cN, CP_L * cS, nr, nz), b

    def _boundary_flux(self, X, X_in, extra=None, molecular=True):
        """(in, back, out) kg/s per ring of a cell scalar X (per kg dry air) through the inlet and outlet faces,
        exactly as the FV operator moves it: advection plus the inlet's half-cell diffusion (which
        also carries X out through the inlet where the first cell holds more than the inlet stream),
        and outflow only at the outlet (zero gradient: an inflowing outlet ring brings nothing).
        in: from the inlet stream (X_in); back: out through the inlet face (the first cell's X)."""
        rd, ring = self.rho_d, self.ring
        u = self.u if extra is None else self.u + extra
        Gam = rd * ((D_MOL if molecular else 0.0) + self.nut[:, 0] / SC_T)
        D_in = Gam * ring / (0.5 * self.dzc[0])
        Fb, Ft = rd * u[:, 0] * ring, rd * u[:, -1] * ring
        return (D_in + np.maximum(Fb, 0)) * X_in, (D_in + np.maximum(-Fb, 0)) * X[:, 0], np.maximum(Ft, 0) * X[:, -1]

    def _scalar_envelope(self):
        """(T_lo, T_hi, w_lo, w_hi): the states the gas can physically reach. Every stream that
        enters -- inlet air and mist, spray, a cooled wall at T_amb -- lies inside [T_lo, T_hi],
        and adiabatic mixing with phase change keeps the gas there; vapor cannot drop below
        saturation at the coldest of them nor rise above saturation at the warmest."""
        c = self.cfg
        Ts = [self.T_in] + [j.T_C for j in self.inj if j.flow_kg_s > 0] + ([c.T_amb] if c.wall_U > 0 else [])
        # Liquid evaporating into the gas cools it below every stream temperature, down to the inlet
        # air's adiabatic-saturation (wet-bulb) temperature. Leaving that out clamped an unsaturated,
        # mist-laden inlet at T_in - 0.5 in every cell where the inlet mist evaporated (and rewrote
        # h there: energy created), which then drove the mist/fog/wall iteration into a limit cycle
        # (Fu 2022 probe: 70 C, RH 67 %, 1 g/m^3 mist -- water closure -35 %, S = 9.8, 'oscillating').
        Ts.append(self._adiabatic_saturation_T())
        T_lo, T_hi = min(Ts) - 0.5, max(Ts) + 0.5
        l_in = float(self.M[:, 0, 0].sum()) if self.nb else 0.0
        w_lo = 0.5 * min(self.w_in, float(w_sat(T_lo)))
        w_hi = 1.1 * max(self.w_in + l_in, float(w_sat(T_hi)))
        return T_lo, T_hi, w_lo, w_hi

    def _adiabatic_saturation_T(self):
        """Temperature (C) at which the inlet air, evaporating water at its own temperature, saturates
        (h conserved): the coldest state evaporation alone can bring the gas to."""
        Ti, wi = self.T_in, self.w_in
        if wi >= float(w_sat(Ti)):
            return Ti
        h0 = h_moist(Ti, wi)
        lo, hi = -40.0, Ti
        for _ in range(60):
            Tm = 0.5 * (lo + hi)
            ws = float(w_sat(Tm))
            # saturated at Tm, the added water (ws - wi) entering as liquid at Tm
            if h_moist(Tm, ws) - (ws - wi) * CP_L * Tm > h0:
                hi = Tm
            else:
                lo = Tm
        return 0.5 * (lo + hi)

    def _bound_scalars(self, w, h):
        """The coupled (w, h, drop T) solve, held inside the physical envelope. Away from the
        fixed point its linearizations (w_sat's tangent at the traced drop temperature, the
        defect sources evaluated on the previous gas state) can carry the gas far outside it:
        measured on a dense rain curtain, w < 0 in a third of the cells and T = -270000 C two
        outer iterations later, which the next trace turned into NaN sources (the 'spray-stage
        non-finite' failures, and singular/fallback factorizations on the way). A converged
        state is inside the envelope, so this changes only the path; the count is reported
        (diag['convergence']['bounded_cells']) and should be 0 at the end."""
        T_lo, T_hi, w_lo, w_hi = self._scalar_envelope()
        lq = self.liquid_in_h()
        T = (h - w * L0) / (CP_A + w * CP_V + lq * CP_L)
        bad = ~np.isfinite(T) | ~np.isfinite(w) | (T < T_lo) | (T > T_hi) | (w < w_lo) | (w > w_hi)
        self._n_bounded = getattr(self, "_n_bounded", 0) + int(bad.sum())
        if not bad.any():
            return w, h
        wb = np.clip(np.where(np.isfinite(w), w, self.w), w_lo, w_hi)
        Tb = np.clip(np.where(np.isfinite(T), T, self.T), T_lo, T_hi)
        return np.where(bad, wb, w), np.where(bad, h_moist(Tb, wb, lq), h)

    def _coupled_solve(self, aPw, bw, aPh, bh, aT, aB, aN, aS, kwall, liq=(), T=None, QT=None, nb_h=None,
                       kwall_h=None, Xh=None):
        """Gas vapor w and enthalpy h, the spray's Eulerian drop temperature
        (if there is spray) and the wall-film temperature (where the wall is
        wet or cooled), solved as one sparse system.

        Spray -- defect correction: the Eulerian drop model (capacity flux moved
        cell to cell exactly as the traced parcels moved it, conductances from
        the trace) gives the spray's GLOBAL linear response to the gas -- spray
        not warmed near the nozzle warms further along its path -- which a
        cell-local Patankar term cannot (it converged at ~G/(G+B) per outer
        iteration in the dense core: 60+ iterations). The Lagrangian trace stays
        the source of truth: S = S_E(x) + [S_L(x*) - S_E(x*)], so at the fixed
        point x = x* the applied source is exactly the traced one.

        Film -- each wall cell's film temperature from its energy balance
        (film enthalpy from above, deposited spray, gas-side flux through the
        sublayer, loss to ambient), implicit with the gas: computing the film
        from the lagged first-cell state is ill-conditioned (the sublayer
        conductance pins that cell to the wall state; measured: 4-10% water
        closure errors).

        Suspended liquid -- each entry of `liq` (mist bins, fog) is one more
        unknown per cell, exchanging X = c (w - w_s) with the vapor (c: the drops'
        conductance, w_s: their wet-bulb surface state). Where it evaporates, the
        rate is taken proportional to the liquid there (product rule about the
        lagged state x*: X = c (w - w*) + (X*/L*) L), so no more evaporates than
        is present. The same X leaves the vapor row and enters the liquid row:
        water is conserved by the linear system itself. (Solved one after the other,
        the vapor equation relaxed every cell toward the drops' wet-bulb state
        whatever liquid it held, and the liquid solve, limited at zero, lost less
        than the vapor gained: an unsaturated inlet with 1 g/m^3 of mist made
        +60 g/kg of vapor in one sweep.) Mist is not part of h: the liquid enthalpy
        cp_l T X it takes from h is in the h row. Returns w, h, the liquids, and the
        exchange rates X (kg/s into each liquid, per cell)."""
        src = self.src
        nr, nz = self.nr, self.nz
        n = nr * nz
        D = sp.diags
        Mw = self._mat5(aPw, aT, aB, aN, aS, nr, nz).tolil()
        Mh = self._mat5(aPh, *(nb_h if nb_h is not None else (aT, aB, aN, aS)), nr, nz).tolil()
        kwall_h = kwall if kwall_h is None else kwall_h
        rw, rh = bw.ravel().copy(), bh.ravel().copy()
        cpm_cell = (CP_A + self.w * CP_V + self.liquid_in_h() * CP_L).ravel()
        blocks_extra = []          # (name, size)
        # ---------------- film / wall
        fs = self.film_state
        U, Ta = self.cfg.wall_U, self.cfg.T_amb
        perim = 2 * np.pi * self.R * self.dzc
        wet = fs["wet"]
        act_h = wet | (U > 0)
        widx = (nr - 1) * nz + np.arange(nz)           # wall-adjacent gas cells
        Tf_ref = fs["T"]
        w_N, h_N = self.w[-1, :], self.h[-1, :]
        Uc = U                                          # coolant-side conductance seen by the film surface
        if self.cfg.film_resistance and U > 0:
            # the film's own conduction in series (lagged film flow): Tf is the film SURFACE temperature
            g_f = float(np.sqrt(self._gx ** 2 + self._gy ** 2 + self._gz ** 2))
            hf, _, _ = film_conductance(fs["Gout"], 2 * np.pi * self.R, Tf_ref, g=max(g_f, 1e-6))
            Uc = np.where(np.isfinite(hf), 1.0 / (1.0 / U + 1.0 / np.where(np.isfinite(hf), hf, 1.0)), U)
        ws_f = w_sat(Tf_ref)
        wsp_f = dp_sat_dT(Tf_ref) * 0.622 * P_ATM / (P_ATM - p_sat(Tf_ref)) ** 2
        ww_ref = np.where(wet, ws_f, w_N)               # wall vapor state: saturated if wet, no flux if dry
        wwp = np.where(wet, wsp_f, 0.0)
        hw_ref = h_moist(Tf_ref, ww_ref)
        hwp = CP_A + ww_ref * CP_V + (L0 + CP_V * Tf_ref) * wwp
        fwet = np.ones(nz)
        if self.cfg.film_min_wetting > 0:
            fwet = np.clip(fs["Gout"] / (self.cfg.film_min_wetting * 2 * np.pi * self.R), 0.05, 1.0)
        # dry-out: an evaporating film cannot give off more than reaches it (film from above + deposit).
        # A trace of deposited mist on an adiabatic wall used to wet the whole cell, evaporate at the
        # full wet-wall rate (the film march then clipped the film at zero: vapor from nothing), and
        # drive that film's energy row toward zero -- a near-singular system (w = -2e10 at the outlet).
        dem = kwall * fwet * (w_N - ws_f)                         # kg/s into the film if wet (lagged)
        sup = fs["Gin"] + self._dep_m + getattr(self, "_mist_dep", np.zeros(nz))
        fwet = fwet * np.where(wet & (dem < 0), np.clip(sup / np.maximum(-dem, 1e-300), 0.0, 1.0), 1.0)
        kw_w = np.where(wet, kwall * fwet, 0.0)
        kw_h = np.where(act_h, kwall_h * np.where(wet, fwet, 1.0), 0.0)
        # local molecular properties: the vapor's enthalpy crosses the wall half-cell at the vapor's
        # conductance kw_w, not kw_h -- E = kw_h (h_N - h_w) + c_x (w_N - w_w)
        c_x = np.where(wet, self._hv_wall * (kw_w - kw_h), 0.0) if Xh is not None else np.zeros(nz)
        for k in range(nz):
            Mw[widx[k], widx[k]] += kw_w[k]
            Mh[widx[k], widx[k]] += kw_h[k]
        rw[widx] += kw_w * (ww_ref - wwp * Tf_ref)
        rh[widx] += kw_h * (hw_ref - hwp * Tf_ref)
        if Xh is not None:
            rh[widx] += c_x * (ww_ref - wwp * Tf_ref)
        # film rows (nz). Energy of cell k: Gin cp T_{k+1} + depE + kw_h (h_N - h_w(T_k)) - U P (T_k - Ta)
        # = Gout cp T_k, with Gout = Gin + dep + vap and vap = kw_w (w_N - w_w(T_k)) LIVE in the system: the
        # product vap * T_k is linearized (product rule) about the lagged state. With Gout lagged instead,
        # a film that is evaporating away amplified T_{k+1} by Gin/Gout (measured: film T = -62 C).
        mdep_ = getattr(self, "_mist_dep", np.zeros(nz))
        dep = self._dep_m + mdep_
        Gin = fs["Gin"]
        vap_s = kw_w * (w_N - ww_ref)
        on = act_h | (fs["Gout"] > 0) | (dep > 0)
        akk = (Gin + dep) * CP_L + kw_h * hwp + Uc * perim + CP_L * vap_s - CP_L * Tf_ref * kw_w * wwp + c_x * wwp
        on = on & (akk > 1e-9)           # a cell with no film yet (lagged flows) gets one next iteration
        Kff = D(np.where(on, akk, 1.0)).tolil()
        for k in range(nz - 1):
            if on[k] and on[k + 1] and Gin[k] > 0:
                Kff[k, k + 1] = -Gin[k] * CP_L
        depE = self._dep_E + getattr(self, "_mist_dep_E", 0.0)
        rf_ = np.where(on, depE + Uc * perim * Ta - kw_h * (hw_ref - hwp * Tf_ref)
                       + CP_L * Tf_ref * kw_w * (ww_ref - wwp * Tf_ref) + CP_L * vap_s * Tf_ref
                       - c_x * (ww_ref - wwp * Tf_ref), self.T[-1, :])
        Kfh = sp.lil_matrix((nz, n))
        Kfw = sp.lil_matrix((nz, n))
        Kwf = sp.lil_matrix((n, nz))
        Khf = sp.lil_matrix((n, nz))
        for k in range(nz):
            if on[k]:
                Kfh[k, widx[k]] = -kw_h[k]
                Kfw[k, widx[k]] = CP_L * Tf_ref[k] * kw_w[k] - c_x[k]
            Kwf[widx[k], k] = -kw_w[k] * wwp[k]
            Khf[widx[k], k] = -kw_h[k] * hwp[k] - c_x[k] * wwp[k]
        # ---------------- spray drops (defect-corrected Eulerian response)
        spray = src is not None and "phi" in src and self.cfg.coupling == "defect"
        if spray:
            A, B = src["Au"].ravel(), src["Bu"].ravel()
            Cap = src["Cap"].ravel()
            cpm = (CP_A + src["w_star"] * CP_V + self.liquid_in_h() * CP_L).ravel()
            Tg_s = (src["h_star"].ravel() - src["w_star"].ravel() * L0) / cpm
            Td_ref = np.where(Cap > 0, src["CapT"].ravel() / np.maximum(Cap, 1e-300), Tg_s)
            ws_ref = w_sat(Td_ref)
            wsp = dp_sat_dT(Td_ref) * 0.622 * P_ATM / (P_ATM - p_sat(Td_ref)) ** 2
            hv = L0 + CP_V * Tg_s
            Lat = latent(Td_ref)
            phi = src["phi"]
            outtot = np.asarray(phi.sum(axis=1)).ravel() + src["out"].ravel()
            has = (outtot + B) > 1e-12
            diagD = np.where(has, outtot + B + Lat * A * wsp, 1.0)
            Ddrop = D(diagD) - D(has.astype(float)) @ phi.T.tocsr()
            cst = Lat * A * (ws_ref - wsp * Td_ref)
            rhs_d = np.where(has, src["injT"].ravel() - cst, Td_ref)
            w_s, h_s = src["w_star"].ravel(), src["h_star"].ravel()
            Td_E = gridsolve.solve(Ddrop.tocsc(), rhs_d + np.where(has, B * Tg_s + Lat * A * w_s, 0.0), nr, nz)
            Sv_E = A * (ws_ref + wsp * (Td_E - Td_ref) - w_s)
            Sh_E = B * (Td_E - Tg_s) + hv * Sv_E
            dfw = src["Sw"].ravel() - Sv_E
            dfh = src["Sh"].ravel() - Sh_E
            hasf = has.astype(float)
            Mw = Mw.tocsr() + D(A)
            Mh = Mh.tocsr() + D(B / cpm)
            Khw = D(-B * L0 / cpm + hv * A)
            Kwt = D(-A * wsp)
            Kht = D(-B - hv * A * wsp)
            Ktw = D(hasf * (B * L0 / cpm - Lat * A))
            Kth = D(hasf * (-B / cpm))
            rw = rw + A * (ws_ref - wsp * Td_ref) + dfw
            rh = rh + hv * A * (ws_ref - wsp * Td_ref) + dfh
        else:
            Mw, Mh, Khw = Mw.tocsr(), Mh.tocsr(), None
        if Xh is not None:
            Xw = Xh + D(np.bincount(widx, c_x, n))       # interior faces + the wall half-cell
            Khw = Xw if Khw is None else Khw + Xw
        # ---------------- suspended liquid (mist bins, fog): exchange with the vapor
        nl = len(liq)
        KwL, KhL, KLw, KLh, KLL, rL, Lex = [], [], [], [], [], [], []
        Kwh = None
        if nl:
            w0, h0 = self.w.ravel(), self.h.ravel()
            Tg = (self.T if T is None else T).ravel()
            cpT = CP_L * Tg
            dw, dwh, dhw, dhh = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
            for L in liq:
                c_, ws_, X0 = L["c"].ravel(), L["ws"].ravel(), L["X"].ravel()
                A_L = L["A"].tocsr()
                # X = c (w - w_s(T)), T = (h - w L0) / cpm: sensitivities to w and h at the lagged state. The
                # drops' wet bulb follows the gas temperature; with w_s held at its lagged value, 10 g/m^3 of
                # mist evaporated as if the gas stayed at 70 C while it cooled to 6 C (and T = 420 C next).
                sT = L["wsT"].ravel() * c_ / cpm_cell
                cw = c_ + sT * (L0 + CP_V * Tg)
                ch = -sT
                f0 = c_ * (w0 - ws_)
                ev = (f0 < 0) & (c_ > 0)
                # X* / L*; where nothing is there yet, a rate that takes whatever arrives
                cap = 1e6 * np.abs(A_L.diagonal())
                lam = np.where(ev, np.maximum(f0 / np.maximum(X0, 1e-300), -cap), 0.0)
                x0 = np.where(ev, 0.0, f0) - cw * w0 - ch * h0          # X = cw w + ch h + lam L + x0
                dw += cw
                dwh += ch
                rw = rw - x0
                KwL.append(D(lam))
                KLw.append(D(-cw))
                KLh.append(D(-ch))
                KLL.append(A_L - D(lam))
                rL.append(L["b"].ravel() + x0)
                if L["in_h"]:
                    KhL.append(None)
                else:
                    dhw += cpT * cw
                    dhh += cpT * ch
                    rh = rh - cpT * x0
                    KhL.append(D(cpT * lam))
                Lex.append((cw, ch, lam, x0))
            Mw = Mw + D(dw)
            Mh = Mh + D(dhh)
            Kwh = D(dwh)
            Khw = D(dhw) if Khw is None else Khw + D(dhw)
        if QT is not None:
            # the mist's sensible heat, implicit in T = (h - w L0) / cpm (h row: + QT T)
            QT = QT.tocsr()
            Mh = Mh + QT @ D(1.0 / cpm_cell)
            Kq = QT @ D(-L0 / cpm_cell)
            Khw = Kq if Khw is None else Khw + Kq
        if spray:
            rows = [[Mw, Kwh, Kwt] + KwL + [Kwf], [Khw, Mh, Kht] + KhL + [Khf],
                    [Ktw, Kth, Ddrop] + [None] * nl + [None]]
            rows += [[KLw[j], KLh[j], None] + [KLL[j] if i == j else None for i in range(nl)] + [None] for j in range(nl)]
            rows += [[Kfw, Kfh, None] + [None] * nl + [Kff]]
            rhs = np.concatenate([rw, rh, rhs_d] + rL + [rf_])
        else:
            rows = [[Mw, Kwh] + KwL + [Kwf], [Khw, Mh] + KhL + [Khf]]
            rows += [[KLw[j], KLh[j]] + [KLL[j] if i == j else None for i in range(nl)] + [None] for j in range(nl)]
            rows += [[Kfw, Kfh] + [None] * nl + [Kff]]
            rhs = np.concatenate([rw, rh] + rL + [rf_])
        K = sp.bmat(rows, format="csc")
        # unknowns: w, h (, drop T), the suspended liquids per cell, then the wall film along the last row
        npc = (3 if spray else 2)
        x = gridsolve.solve(K, rhs, nr, nz, per_cell=npc + nl, film=True)
        wn, hn = x[:n], x[n:2 * n]
        Tf = x[-nz:]
        Xn = [x[(npc + j) * n:(npc + j + 1) * n] for j in range(nl)]
        rates = [(cw * wn + ch * hn + lam * Xj + x0).reshape(nr, nz) for (cw, ch, lam, x0), Xj in zip(Lex, Xn)]
        Xn = [Xj.reshape(nr, nz) for Xj in Xn]
        if spray:
            Tdn = x[2 * n:3 * n]
            self._Td_euler = Tdn.reshape(nr, nz)
            Tgn = (hn - wn * L0) / cpm
            Sv = A * (ws_ref + wsp * (Tdn - Td_ref) - wn) + dfw
            self._Sh_applied = float((B * (Tdn - Tgn) + hv * (Sv - dfw) + dfh).sum())
            self._Sw_applied = float(Sv.sum())
        # ---------------- wall fluxes (the linearized ones the system used) and the film's mass march
        ww = ww_ref + wwp * (Tf - Tf_ref)
        hw = hw_ref + hwp * (Tf - Tf_ref)
        self.wall_vap = kw_w * (wn[widx] - ww)          # kg/s into the film
        self.wall_E = kw_h * (hn[widx] - hw) + c_x * (wn[widx] - ww)     # W into the film
        Gam = 0.0
        mdep = getattr(self, "_mist_dep", np.zeros(nz))
        Gin_new, Gout_new = np.zeros(nz), np.zeros(nz)
        for k in range(nz - 1, -1, -1):
            Gin_new[k] = Gam
            Gam = max(Gam + self._dep_m[k] + mdep[k] + self.wall_vap[k], 0.0)
            Gout_new[k] = Gam
        Tf = np.where(on, Tf, self.T[-1, :])
        # wet where film flows, or where a cooled dry wall has dropped below the local dew point
        wet_new = (Gout_new > 1e-12) | ((U > 0) & (w_sat(Tf) < wn[widx]))
        self.film_state = dict(T=Tf, wet=wet_new, Gin=Gin_new, Gout=Gout_new,
                               drain=Gout_new[0], drain_E=Gout_new[0] * CP_L * Tf[0],
                               ambient_loss_W=float((np.where(on, Uc * perim * (Tf - Ta), 0.0)).sum()))
        if liq is None or not len(liq):
            return wn.reshape(nr, nz), hn.reshape(nr, nz)
        return wn.reshape(nr, nz), hn.reshape(nr, nz), Xn, rates

    def _mist_deposition(self, a):
        """Wall deposition of mist of radius field a, as a sink coefficient
        (kg dry air/s; sink = coef * M). Two parts:
          interception -- a drop whose centre is within one radius of the wall
            touches it. The sublayer cells are thinner than the drops (30 um vs
            15-100 um); without this, mist sits there for hundreds of seconds at
            ~0.02 m/s and, next to a cold wall or film, grows without bound.
          turbulent deposition -- Wood (1981): v_d+ = 4.5e-4 tau+^2, capped at
            0.13, tau+ = tau_p u*^2 / nu (diffusional regime negligible > 1 um)."""
        nr, nz = self.nr, self.nz
        R = self.R
        coef = np.zeros((nr, nz))
        # interception: fraction of each cell within one drop radius of the wall
        f_int = np.clip((self.rf[1:, None] - (R - a)) / self.drc[:, None], 0.0, 1.0)
        coef += self.rho_d * self.vol * f_int * 100.0               # ~10 ms to touch the wall
        # turbulent deposition at the wall cell
        a_w = a[-1, :]
        tau_p = RHO_L * (2 * a_w) ** 2 * cunningham(a_w) / (18 * MU_G)
        tp = tau_p * self._u_star ** 2 / NU_G
        vd = np.minimum(4.5e-4 * tp ** 2, 0.13) * self._u_star
        coef[-1, :] += self.rho_d * vd * 2 * np.pi * R * self.dzc
        if self._gt > 0:
            # transverse settling (horizontal duct) onto the lower wall of a well-mixed cross-section:
            # c v_t 2R per unit length = a volumetric sink v_t 2 / (pi R) in every cell
            vt = terminal_velocity(a) * (self._gt / G)
            coef += self.rho_d * self.vol * vt * 2 / (np.pi * R)
        return coef

    def _phoretic_drift(self, a, k_p=0.6):
        """Radial phoretic drift of mist of radius field a (nr, nz) and thermal conductivity k_p (W/mK,
        water), m/s on the r-faces (nr + 1, nz), +r
        toward the wall; zero on the axis. Two parts, both from the solved (lagged) fields:
          thermophoresis  v = -K_th nu grad(T) / T, Talbot, Cheng, Schefer & Willis (1980):
                          K_th = 2 Cs Cc (k_g/k_p + Ct Kn) / ((1 + 3 Cm Kn)(1 + 2 k_g/k_p + 2 Ct Kn)),
                          Cs 1.17, Ct 2.18, Cm 1.14, Kn = lambda / a; on the molecular gradient of the mean
                          temperature (the eddies carry no thermophoretic force of their own).
          diffusiophoresis + Stefan flow toward a condensing wall, Waldmann & Schmitt (1966):
                          v = sqrt(M_v) / (x_v sqrt(M_v) + x_a sqrt(M_a)) * N_v / c, N_v the vapor's molar
                          flux through the face (the solver's own: molecular + turbulent in the gas, the
                          film's condensation at the wall), c the molar density. The incompressible gas
                          solve has an impermeable wall, so the net drift of the gas toward a wall that
                          condenses vapor (the air staying put) is missing from u; this restores it.
        Waldmann's form is the free-molecule result; mist drops are well above the mean free path, where
        the drift is less certain: carried with the mass-average Stefan velocity alone it would be 0.8x
        this, with the molar-average one 1.27x (x_v << 1) -- a +-25 % uncertainty on this part.
        Both vanish with the gradients (uniform T and w: no drift, the mist stays well mixed)."""
        nr, nz, R = self.nr, self.nz, self.R
        rc, rf = self.rc, self.rf
        T = self.T
        TK = T + 273.15
        w = self.w
        Tf = self.film_state["T"]
        # face values: interior faces 1..nr-1 and the wall face nr
        dr = np.concatenate([np.diff(rc), [R - rc[-1]]])[:, None]
        T_nb = np.concatenate([T[1:], Tf[None, :]], axis=0)
        TKf = 0.5 * (TK + T_nb + 273.15)
        gT = (T_nb - T) / dr
        nu = MU_G / (rho_dry(T, w) * (1 + w))
        lam = MU_G / P_ATM * np.sqrt(np.pi * R_U * TK / (2 * 0.02897))
        a_f = np.concatenate([0.5 * (a[1:] + a[:-1]), a[-1:]], axis=0)
        nu_f = np.concatenate([0.5 * (nu[1:] + nu[:-1]), nu[-1:]], axis=0)
        lam_f = np.concatenate([0.5 * (lam[1:] + lam[:-1]), lam[-1:]], axis=0)
        kn = lam_f / a_f
        kr = K_G / k_p                                  # gas / particle conductivity
        Kth = 2 * 1.17 * cunningham(a_f) * (kr + 2.18 * kn) / ((1 + 3 * 1.14 * kn) * (1 + 2 * kr + 4.36 * kn))
        v_th = -Kth * nu_f * gT / TKf
        # vapor mass flux through each face, kg/(m^2 s), +r: the w operator's (molecular + turbulent) inside,
        # the film's condensation at the wall
        if self.cfg.molecular_props == "local":    # the same molecular part the w operator uses
            Gam = rho_dry(T, w) * vapor_diffusivity(T) + self.rho_d * self.nut / SC_T
        else:
            Gam = self.rho_d * (D_MOL + self.nut / SC_T)
        jv = np.zeros((nr, nz))
        jv[:-1] = -0.5 * (Gam[1:] + Gam[:-1]) * (w[1:] - w[:-1]) / dr[:-1]
        wv = getattr(self, "wall_vap", None)
        if wv is not None and np.size(wv) == nz:
            jv[-1] = np.asarray(wv) / (2 * np.pi * R * self.dzc)
        w_f = np.concatenate([0.5 * (w[1:] + w[:-1]), w[-1:]], axis=0)
        xv = (w_f / 0.622) / (1 + w_f / 0.622)
        Mv, Ma = M_W, 0.02897
        Wf = np.sqrt(Mv) / (xv * np.sqrt(Mv) + (1 - xv) * np.sqrt(Ma))
        v_dp = Wf * jv * R_U * TKf / (P_ATM * Mv)
        out = np.zeros((nr + 1, nz))
        out[1:] = v_th + v_dp
        self._phor_parts = dict(v_th=v_th, v_dp=v_dp)
        return out

    def _scavenge_rate(self, a_m, by_fate=False):
        """1/s loss rate of mist of radius field a_m to spray collectors. by_fate: also (KF, Kc_top) --
        that rate split by the fate its collectors meet (N_FATES, nr, nz; FATES order) and, per
        collector class, the part whose collectors leave through the top (n_cls, nr, nz)."""
        src = self.src
        K = np.zeros_like(a_m)
        n_cls = src["coll_n"].shape[0]
        vF = src.get("coll_vF") if by_fate else None
        KF = np.zeros((N_FATES,) + a_m.shape) if by_fate else None
        Kc_top = np.zeros((n_cls,) + a_m.shape) if by_fate else None
        for c in range(n_cls):
            n_c = src["coll_n"][c]
            if not np.any(n_c > 0):
                continue
            vr = np.maximum(np.where(n_c > 0, src["coll_v"][c] / np.maximum(n_c, 1e-300), 0.0), 1e-3)
            q2 = np.where(n_c > 0, src["coll_q2"][c] / np.maximum(n_c, 1e-300), 0.0)
            a_c = src["coll_a"][c]
            stk = RHO_L * (2 * a_m) ** 2 * vr / (18 * MU_G * 2 * a_c)
            e_imp = (stk / (stk + 0.25)) ** 2
            kim = q2 * a_m ** 2 * cunningham(a_m) / (3 * np.pi ** 2 * EPS0 * MU_G * (2 * a_c) ** 5 * vr)
            e = np.minimum(e_imp + np.minimum((15 * np.pi / 8 * kim) ** 0.4, 1.0), 1.0)
            Kc = n_c * e * np.pi * (a_c + a_m) ** 2 * vr
            K += Kc
            if by_fate:
                if vF is not None:
                    tot = vF[:, c].sum(axis=0)
                    f = np.where(tot > 0, vF[:, c] / np.maximum(tot, 1e-300), 0.0)
                    f[3] += np.where(tot > 0, 0.0, 1.0)
                else:
                    f = np.zeros((N_FATES,) + a_m.shape)
                    f[3] = 1.0
                KF += f * Kc[None]
                Kc_top[c] = f[0] * Kc
        return (K, KF, Kc_top) if by_fate else K

    # ------------------------------------------------------------------ wall film
    # ------------------------------------------------------------------ spray
    def _spawn(self, rng):
        P = {k: [] for k in ("x", "y", "z", "vx", "vy", "vz", "a", "T", "q", "wt", "cls", "m0")}
        for ji, j in enumerate(self.inj):
            if j.flow_kg_s <= 0:
                continue
            for b, d in enumerate(self.spray_d0[ji]):
                n = self.cfg.n_per_bin
                a = d / 2
                m0 = RHO_L * 4 / 3 * np.pi * a ** 3
                ct = 1 - rng.random(n) * (1 - np.cos(np.radians(j.cone_half_angle_deg)))
                st = np.sqrt(1 - ct ** 2)
                ph = 2 * np.pi * rng.random(n)
                loc = np.stack([st * np.cos(ph), st * np.sin(ph), -ct])
                al = np.radians(j.axis_angle_deg)
                rot = np.array([[np.cos(al), 0, -np.sin(al)], [0, 1, 0], [np.sin(al), 0, np.cos(al)]])
                dv = rot @ loc
                P["x"].append(np.full(n, float(j.r_ring)))
                P["y"].append(np.zeros(n))
                P["z"].append(np.full(n, float(j.z)))
                for key, comp in zip(("vx", "vy", "vz"), dv):
                    P[key].append(float(j.v0) * comp)
                P["a"].append(np.full(n, a))
                P["T"].append(np.full(n, float(j.T_C)))
                P["q"].append(np.full(n, j.polarity * j.q_frac_rayleigh * rayleigh_charge(a, j.T_C)))
                P["wt"].append(np.full(n, (j.flow_kg_s / self.ns) / m0 / n))
                P["cls"].append(np.full(n, ji * self.ns + b))
                P["m0"].append(np.full(n, m0))
        if not P["x"]:
            return None
        return {k: np.concatenate(v).astype(np.intp if k == "cls" else float) for k, v in P.items()}

    def gauss_field(self, rhoq):
        enc = np.concatenate([np.zeros((1, self.nz)), np.cumsum(rhoq * self.ring[:, None], axis=0)], axis=0)
        return np.where(self.rf[:, None] > 0, enc / (2 * np.pi * EPS0 * np.maximum(self.rf[:, None], 1e-12)), 0.0)

    def trace(self, rng, Er_face, record=0):
        """The spray parcels through the current gas field (see trace_reference, which
        states the physics). Runs the compiled kernel (wasm-compute-kit's
        spray_trace.rs, natively or as wasm, parcels in parallel chunks where it can)
        unless paths are recorded, the kernel is unavailable, or
        STONELAB_PARTICLES=python. Same outputs; the kernel draws its own random
        numbers (one stream per parcel, seeded from `rng`), so paths differ."""
        if self.cfg.drop_model not in ("ranz", "as_conduction"):
            raise ValueError(f"drop_model {self.cfg.drop_model!r}: 'ranz' or 'as_conduction'")
        # the compiled kernel has gravity -G along z built in: any other gravity runs the reference trace
        k = None if (record or not self._g_default) else _spray_kernel()
        if k is None:
            return self.trace_reference(rng, Er_face, record)
        nr, nz, R, c = self.nr, self.nz, self.R, self.cfg
        ncell = nr * nz
        P = self._spawn(rng)
        n_cls = len(self.inj) * self.ns
        keys = ("Sw", "Aw", "Sh", "Bh", "Fz", "Fr", "Cz", "Cr", "rhoq", "liq", "Au", "Bu", "Cap", "CapT", "inj", "injT", "out")
        acc = {kk: np.zeros(ncell) for kk in keys}
        fates = dict(top=0.0, bottom=0.0, wall=0.0, hover=0.0, evaporated=0.0, top_E=0.0, bottom_E=0.0, hover_E=0.0,
                     evaporated_E=0.0)
        fates["spray_in"] = float(sum(j.flow_kg_s for j in self.inj))
        fates["spray_in_E"] = float(sum(j.flow_kg_s * CP_L * j.T_C for j in self.inj))
        self.paths = []
        if P is None:
            fates["steps"] = 0
            coll = {kk: np.zeros((n_cls, nr, nz)) for kk in ("n", "v", "q2")}
            coll["vF"] = np.zeros((N_FATES, n_cls, nr, nz))
            return acc, coll, np.zeros(nz), np.zeros(nz), fates, np.zeros(n_cls), None
        uc, vc = self.cell_velocity()
        T_f, w_f = self.T, self.w
        Dt_f = self.nut / SC_T
        gas = dict(T=T_f, w=w_f, rho_dry=rho_dry(T_f, w_f), u=uc, v=vc, D=Dt_f,
                   dDdr=np.gradient(Dt_f, self.rc, axis=0), dDdz=np.gradient(Dt_f, self.zc, axis=1),
                   urms=self._urms(uc))
        r0 = np.hypot(P["x"], P["y"])
        c0 = np.clip(np.searchsorted(self.rf, r0) - 1, 0, nr - 1) * nz + np.clip(np.searchsorted(self.zf, P["z"]) - 1, 0, nz - 1)
        wtm = P["wt"] * P["m0"] * CP_L
        acc["inj"] += np.bincount(c0, wtm, ncell)
        acc["injT"] += np.bincount(c0, wtm * P["T"], ncell)
        # fate tagging (cfg.mist_scavenge_fate): each parcel's class is offset by the fate it met in the
        # previous trace (same seed, same parcels: the outer iteration's common random numbers), so the
        # collection fields come out per fate at no extra cost; folded back below
        tag = self._fate_tag(len(P["x"]))
        Pk = P if tag is None else dict(P, cls=tag * n_cls + P["cls"])
        out = k.spray_trace(self.rf, self.zf, self.drc, self.dzc, gas, Er_face, Pk, R=R, Ls=self.Ls, L=self.L,
                            dt_max=c.dt_max, cfl=c.cfl, t_max=c.t_max, max_steps=c.max_steps,
                            n_cls=n_cls if tag is None else N_FATES * n_cls,
                            seed=int(rng.integers(0, 2 ** 63)),
                            **({"drop_model": 1} if c.drop_model == "as_conduction" else {}))
        self._last_state = np.asarray(out["state"]).copy()
        for kk, v in out["acc"].items():
            acc[kk] += v
        for kk in fates:
            if kk in out["fates"]:
                fates[kk] += out["fates"][kk]
        fates["steps"] = out["steps"]
        top = out["state"] == k.TOP
        cr = out["cross"]
        hand = dict(r=cr[0][top], a=cr[1][top], q=cr[2][top], T=cr[3][top], vr=cr[4][top], vz=cr[5][top],
                    wt=P["wt"][top], cls=P["cls"][top])
        tf, tt, tv = self._transfers(*out["trans"])
        phi = sp.coo_matrix((tv, (tf, tt)), shape=(ncell, ncell)).tocsr()
        acc = {kk: v.reshape(nr, nz) for kk, v in acc.items()}
        acc["phi"] = phi
        acc["rhoq"] = acc["rhoq"] / self.vol
        nt = 1 if tag is None else N_FATES
        coll = {kk: out["coll"][i].reshape(nt, n_cls, nr, nz) / self.vol[None, None] for i, kk in enumerate(("n", "v", "q2"))}
        top_cls = np.asarray(out["top_cls"]).reshape(nt, n_cls).sum(axis=0)
        coll = self._fold_fates(coll, fates, tagged=tag is not None)
        return acc, coll, out["dep"][0], out["dep"][1], fates, top_cls, hand

    def trace_reference(self, rng, Er_face, record=0, P0=None, window=None):
        """The spray parcels through the current gas field, to their fates (steady: each parcel's
        whole life, sources as rates). With `window` (s) and parcel state `P0`, a time-accurate
        step instead (solve_transient): every parcel in P0 -- the batch injected this step plus the
        survivors of earlier steps -- advances exactly `window` seconds; sources and fates are the
        window's rates (same accumulation: a batch of one window's injection weighs wt * window
        drops, so wt * dt sums to rates), and the parcels still in flight are left in
        self._carry for the next step. Their capacity enters and leaves each window's
        drop-temperature network as injection at the start cell and outflow at the end cell."""
        nr, nz, R, c = self.nr, self.nz, self.R, self.cfg
        ncell = nr * nz
        P = self._spawn(rng) if P0 is None else P0
        n_cls = len(self.inj) * self.ns
        keys = ("Sw", "Aw", "Sh", "Bh", "Fz", "Fr", "Cz", "Cr", "rhoq", "liq", "Au", "Bu", "Cap", "CapT", "inj", "injT", "out")
        acc = {k: np.zeros(ncell) for k in keys}
        tag = self._fate_tag(len(P["x"])) if (P is not None and window is None) else None
        nt = 1 if tag is None else N_FATES
        coll = {k: np.zeros(nt * n_cls * ncell) for k in ("n", "v", "q2")}
        dep_m, dep_E = np.zeros(nz), np.zeros(nz)
        fates = dict(top=0.0, bottom=0.0, wall=0.0, hover=0.0, evaporated=0.0, top_E=0.0, bottom_E=0.0, hover_E=0.0,
                     evaporated_E=0.0)
        top_by_cls = np.zeros(n_cls)
        cross = {k: [] for k in ("r", "a", "q", "T", "vr", "vz", "wt", "cls")}
        fates["spray_in"] = float(sum(j.flow_kg_s for j in self.inj))
        fates["spray_in_E"] = float(sum(j.flow_kg_s * CP_L * j.T_C for j in self.inj))
        if P is None:
            fates["steps"] = 0
            coll = {k: v.reshape(n_cls, nr, nz) for k, v in coll.items()}
            coll["vF"] = np.zeros((N_FATES, n_cls, nr, nz))
            return acc, coll, dep_m, dep_E, fates, top_by_cls, None
        uc, vc = self.cell_velocity()
        T_f, w_f = self.T, self.w
        rd_f = rho_dry(T_f, w_f)
        Dt_f = self.nut / SC_T
        dDdr_f = np.gradient(Dt_f, self.rc, axis=0)
        dDdz_f = np.gradient(Dt_f, self.zc, axis=1)
        urms_f = self._urms(uc)
        x, y, z = P["x"], P["y"], P["z"]
        vx, vy, vz = P["vx"], P["vy"], P["vz"]
        a, Td, q, wt, cls, m0 = P["a"].copy(), P["T"].copy(), P["q"].copy(), P["wt"], P["cls"], P["m0"]
        cls_c = cls if tag is None else tag * n_cls + cls     # collection class, fate-tagged (see trace)
        state = np.zeros(len(P["x"]), np.int32)
        # Eulerian drop-capacity transport for the defect-corrected coupling: capacity flux (W/K)
        # injected per cell, moving cell -> cell, and leaving the domain from each cell
        r0 = np.hypot(x, y)
        c0 = np.clip(np.searchsorted(self.rf, r0) - 1, 0, nr - 1) * nz + np.clip(np.searchsorted(self.zf, z) - 1, 0, nz - 1)
        m_start = m0 if window is None else RHO_L * 4 / 3 * np.pi * a ** 3
        acc["inj"] += np.bincount(c0, wt * m_start * CP_L, ncell)
        acc["injT"] += np.bincount(c0, wt * m_start * CP_L * Td, ncell)
        tr_r, tr_c, tr_v = [], [], []
        m = RHO_L * 4 / 3 * np.pi * a ** 3
        t = np.zeros(len(x)) if "t" not in P else P["t"].copy()       # parcel age
        alive = np.ones(len(x), bool)
        Teq_prev = Td.copy() - 1.0 if "Teq" not in P else P["Teq"].copy()
        cell_prev = np.full(len(x), -1) if "cellp" not in P else P["cellp"].copy()
        t_in = np.zeros(len(x)) if "tin" not in P else P["tin"].copy()   # time spent in the current gas cell
        tw = np.zeros(len(x))                         # time advanced in this window (window mode)
        parked = np.zeros(len(x), bool)
        def _vr(x, y, vx, vy):
            r_ = np.hypot(x, y)
            return np.where(r_ > 0, (x * vx + y * vy) / np.where(r_ > 0, r_, 1.0), 0.0)
        cr = np.stack([np.hypot(x, y), a, q, Td, _vr(x, y, vx, vy), vz], axis=1) if "cr" not in P else P["cr"].copy()
        hr = self.drc
        as_drop = c.drop_model == "as_conduction"
        chi_ = 1.0
        dzc = self.dzc
        steps = 0
        # optional path record (visualization): every k-th parcel's (x, y, z) at each step
        rec_idx = np.arange(0, len(x), max(1, len(x) // record)) if record else np.zeros(0, int)
        self.paths = [[(x[k], y[k], z[k])] for k in rec_idx]
        while alive.any() and steps < c.max_steps:
            i = np.flatnonzero(alive)
            xi, yi, zi = x[i], y[i], z[i]
            r = np.hypot(xi, yi)
            ir = np.clip(np.searchsorted(self.rf, r) - 1, 0, nr - 1)
            iz = np.clip(np.searchsorted(self.zf, zi) - 1, 0, nz - 1)
            Tg, wg, rg = T_f[ir, iz], w_f[ir, iz], rd_f[ir, iz]
            rho_g = rg * (1 + wg)
            ugz, ugr = uc[ir, iz], vc[ir, iz]
            cx = np.where(r > 1e-12, xi / np.maximum(r, 1e-12), 1.0)
            cy = np.where(r > 1e-12, yi / np.maximum(r, 1e-12), 0.0)
            ai, mi = a[i], m[i]
            rx, ry, rz = vx[i] - ugr * cx, vy[i] - ugr * cy, vz[i] - ugz
            vrel = np.sqrt(rx ** 2 + ry ** 2 + rz ** 2)
            re = rho_g * vrel * 2 * ai / MU_G
            tau = RHO_L * (2 * ai) ** 2 / (18 * MU_G * (1 + 0.15 * re ** 0.687))
            Er = self._Er_at(Er_face, r, iz)
            gap = np.maximum(R - r, ai)
            ar = (q[i] * Er + q[i] ** 2 / (16 * np.pi * EPS0 * gap ** 2)) / mi
            Dg = Dt_f[ir, iz] / np.sqrt(1 + (CSANADY_BETA * vrel / urms_f[ir, iz]) ** 2)
            vmag = np.sqrt(vx[i] ** 2 + vy[i] ** 2 + vz[i] ** 2) + 1e-6
            h_loc = np.minimum(dzc[iz], np.maximum(hr[ir], 1e-3))   # thin sublayer cells do not set the drop step
            dt = np.minimum(c.dt_max, c.cfl * h_loc / vmag)
            dt = np.minimum(dt, 0.25 * np.maximum(hr[ir], 2e-4) ** 2 / np.maximum(2 * Dg, 1e-12))
            if window is not None:
                dt = np.minimum(dt, window - tw[i])
            nu_, sh_ = transfer_numbers(ai, vrel, rho_g)
            if as_drop:      # Abramzon-Sirignano film + Stefan flow: effective nu, sh; chi for the liquid side
                nu_, sh_, chi_ = film_as(ai, q[i], vrel, rho_g, Td[i], Tg, wg, nu_, sh_)
            Teq = wet_bulb(ai, q[i], Tg, wg, rg, nu_, sh_, iters=2, T0=Teq_prev[i])
            Teq_prev[i] = Teq
            dpdT = dp_sat_dT(Td[i]) / (R_V * (Td[i] + 273.15))
            Gd = 2 * np.pi * ai * (nu_ * K_G + latent(Td[i]) * sh_ * vapor_diffusivity(Tg) * dpdT)   # W/K, gas side
            tauT = np.maximum(mi * CP_L / Gd, 1e-9)
            # finite conductivity: the mean temperature lags by (1 + lag), the surface (which sets the
            # rates) sits between the mean and the wet bulb
            lag = conduction_lag(Gd / (4 * np.pi * ai * chi_ * k_liquid(Td[i]))) if as_drop else 0.0
            tauT = tauT * (1 + lag)
            eT = np.exp(-dt / tauT)
            T_avg = Teq + (Td[i] - Teq) * tauT / dt * (1 - eT)
            T_s = (T_avg + lag * Teq) / (1 + lag) if as_drop else T_avg
            md, qc = drop_rates(ai, q[i], T_s, Tg, wg, rg, nu_, sh_)
            lim = (md < 0) & (-md * dt > 0.2 * mi)
            if lim.any():
                dt = np.where(lim, 0.2 * mi / np.maximum(-md, 1e-300), dt)
                eT = np.exp(-dt / tauT)
                T_avg = np.where(lim, Teq + (Td[i] - Teq) * tauT / dt * (1 - eT), T_avg)
                T_s = (T_avg + lag * Teq) / (1 + lag) if as_drop else T_avg
                md, qc = drop_rates(ai, q[i], T_s, Tg, wg, rg, nu_, sh_)
            # vapor enthalpy: at the gas temperature (the Ranz path's far-field form) or, with the
            # Stefan-corrected surface conduction, at the surface where it condenses
            Tx = T_s if as_drop else np.where(md > 0, Tg, T_avg)
            m_new = np.maximum(mi + md * dt, 1e-30)
            dH = (qc + md * (L0 + CP_V * Tx)) * dt                 # enthalpy into the drop
            T_new = (mi * CP_L * Td[i] + dH) / (m_new * CP_L)
            # A step many tau_T long (small drops: tau_T ~ 1e-4 s against dt ~ 1e-2 s) multiplies
            # any error in the 2-iteration wet bulb by dt / tau_T in this flux-based update; a 1 K
            # error became a -36 C drop, then +155, -2157 ... and NaN sources (measured: 10 um
            # drops in a cold spray). A drop ends a step between where it started and the wet
            # bulb it approaches (or the gas temperature): outside that, take the exponential
            # integrator's endpoint and the enthalpy that puts the drop there (energy conserved).
            lo_T = np.minimum(np.minimum(Td[i], Teq), Tg)
            hi_T = np.maximum(np.maximum(Td[i], Teq), Tg)
            bad_T = (T_new < lo_T) | (T_new > hi_T)
            if bad_T.any():
                T_new = np.where(bad_T, Teq + (Td[i] - Teq) * eT, T_new)
                dH = np.where(bad_T, m_new * CP_L * T_new - mi * CP_L * Td[i], dH)
            cell = ir * nz + iz
            wdt = wt[i] * dt
            # drop-side sources into the gas + their wet-bulb linearization
            gv = 2 * np.pi * ai * sh_ * vapor_diffusivity(Tg) * rg / (1 + lag)    # in series with the liquid
            gh = 2 * np.pi * ai * nu_ * K_G / (1 + lag)
            beta = latent(T_avg) * dp_sat_dT(T_avg) / (R_V * (T_avg + 273.15)) / rg * gv / gh
            acc["Sw"] += np.bincount(cell, -wt[i] * md * dt, ncell)
            acc["Sh"] += np.bincount(cell, -wt[i] * dH, ncell)
            # Linearization of the drop-side source in the gas state. Conductance x dt is right while
            # the drop's state barely changes over the step; once dt ~ tau_T the drop's response
            # saturates at its heat capacity (it simply reaches the new wet-bulb state), and the
            # conductance would over-damp the outer iteration by ~(dt/tau_T). Only the convergence
            # rate depends on this: at the fixed point the Patankar correction vanishes.
            # per-PASSAGE response: summed over the steps a drop spends in one cell this is
            # m cp (1 - exp(-t_cell / tau_T)), the most a cell-wide gas perturbation can move it
            cell_ = ir * nz + iz
            newc = cell_ != cell_prev[i]
            tin = np.where(newc, 0.0, t_in[i])
            pas = np.exp(-tin / tauT) - np.exp(-(tin + dt) / tauT)
            cap = wt[i] * mi * CP_L * pas                                        # W/K
            ws_T = dp_sat_dT(T_avg) * 0.622 * P_ATM / (P_ATM - p_sat(T_avg)) ** 2   # d w_sat / dT
            acc["Aw"] += np.bincount(cell, np.minimum(wdt * gv / (1 + beta), cap / (latent(T_avg) * ws_T)), ncell)
            acc["Bh"] += np.bincount(cell, np.minimum(wdt * gh * beta / (1 + beta), cap), ncell)
            acc["rhoq"] += np.bincount(cell, wdt * q[i], ncell)
            acc["liq"] += np.bincount(cell, wdt * mi, ncell)
            acc["Au"] += np.bincount(cell, wdt * gv, ncell)
            acc["Bu"] += np.bincount(cell, wdt * gh, ncell)
            acc["Cap"] += np.bincount(cell, wdt * mi * CP_L, ncell)
            acc["CapT"] += np.bincount(cell, wdt * mi * CP_L * T_avg, ncell)
            fi = cls_c[i] * ncell + cell
            coll["n"] += np.bincount(fi, wdt, nt * n_cls * ncell)
            coll["v"] += np.bincount(fi, wdt * vrel, nt * n_cls * ncell)
            coll["q2"] += np.bincount(fi, wdt * q[i] ** 2, nt * n_cls * ncell)
            # motion: exponential relaxation to the local gas velocity + tau * body accel
            e = np.exp(-dt / tau)
            g1 = tau * (1 - e)
            if self._g_default:
                veq = (ugr * cx + ar * cx * tau, ugr * cy + ar * cy * tau, ugz - G * tau)
            else:
                gx_, gy_, gz_ = self._gx, self._gy, self._gz
                veq = (ugr * cx + (ar * cx + gx_) * tau, ugr * cy + (ar * cy + gy_) * tau, ugz + gz_ * tau)
            vold = (vx[i], vy[i], vz[i])
            dx = [ve * dt + (vo - ve) * g1 for ve, vo in zip(veq, vold)]
            vnew = [ve + (vo - ve) * e for ve, vo in zip(veq, vold)]
            # drag impulse on the gas = -(drop momentum change - body impulse)
            if self._g_default:
                Iz = -wt[i] * mi * ((vnew[2] - vold[2]) + G * dt)
                Ix = -wt[i] * mi * ((vnew[0] - vold[0]) - ar * cx * dt)
                Iy = -wt[i] * mi * ((vnew[1] - vold[1]) - ar * cy * dt)
            else:
                Iz = -wt[i] * mi * ((vnew[2] - vold[2]) - gz_ * dt)
                Ix = -wt[i] * mi * ((vnew[0] - vold[0]) - (ar * cx + gx_) * dt)
                Iy = -wt[i] * mi * ((vnew[1] - vold[1]) - (ar * cy + gy_) * dt)
            acc["Fz"] += np.bincount(cell, Iz, ncell)
            acc["Fr"] += np.bincount(cell, Ix * cx + Iy * cy, ncell)
            Cd = wt[i] * mi * (np.exp(-tin / tau) - np.exp(-(tin + dt) / tau))   # drag linearization, per passage
            cell_prev[i] = cell_
            t_in[i] = tin + dt
            acc["Cz"] += np.bincount(cell, Cd, ncell)
            acc["Cr"] += np.bincount(cell, Cd, ncell)
            # turbulent dispersion (Ito drift grad D)
            sdev = np.sqrt(2 * Dg * dt)
            ddr = dDdr_f[ir, iz] * dt
            xn = xi + dx[0] + ddr * cx + sdev * rng.standard_normal(len(i))
            yn = yi + dx[1] + ddr * cy + sdev * rng.standard_normal(len(i))
            zn = zi + dx[2] + dDdz_f[ir, iz] * dt + sdev * rng.standard_normal(len(i))
            x[i], y[i], z[i] = xn, yn, zn
            vx[i], vy[i], vz[i] = vnew
            for n_, k in enumerate(rec_idx):
                if alive[k]:
                    self.paths[n_].append((x[k], y[k], z[k]))
            a[i] = (m_new / (RHO_L * 4 / 3 * np.pi)) ** (1 / 3)
            m[i] = m_new
            Td[i] = T_new
            q[i] = np.sign(q[i]) * np.minimum(np.abs(q[i]), rayleigh_charge(a[i], T_new))
            t[i] += dt
            tw[i] += dt
            up = (zi < self.Ls) & (zn >= self.Ls)
            if up.any():
                iu = i[up]
                cr[iu] = np.stack([np.hypot(xn[up], yn[up]), a[iu], q[iu], Td[iu],
                                    _vr(xn[up], yn[up], vx[iu], vy[iu]), vz[iu]], axis=1)
            rn = np.hypot(xn, yn)
            hit = rn >= R
            top = (zn >= self.L) & ~hit
            bot = (zn < 0) & ~hit
            evap = (m_new < 1e-6 * m0[i]) & ~hit & ~top & ~bot
            hov = (t[i] > c.t_max) & ~hit & ~top & ~bot & ~evap
            if hit.any():
                ih = i[hit]
                izh = np.clip(np.searchsorted(self.zf, np.clip(zn[hit], 0, self.L)) - 1, 0, nz - 1)
                dep_m += np.bincount(izh, wt[ih] * m[ih], nz)
                dep_E += np.bincount(izh, wt[ih] * m[ih] * CP_L * Td[ih], nz)
                fates["wall"] += float((wt[ih] * m[ih]).sum())
                state[ih] = 3
            for msk, key in ((top, "top"), (bot, "bottom"), (hov, "hover"), (evap, "evaporated")):
                if msk.any():
                    ii = i[msk]
                    state[ii] = {"top": 1, "bottom": 2, "hover": 4, "evaporated": 5}[key]
                    fates[key] += float((wt[ii] * m[ii]).sum())
                    fates[key + "_E"] += float((wt[ii] * m[ii] * CP_L * Td[ii]).sum())
                    if key == "top":
                        top_by_cls += np.bincount(cls[ii], wt[ii] * m[ii], n_cls)
                        for kk, col in zip(("r", "a", "q", "T", "vr", "vz"), range(6)):
                            cross[kk].append(cr[ii, col])
                        cross["wt"].append(wt[ii])
                        cross["cls"].append(cls[ii])
            dead = hit | top | bot | evap | hov
            capf = wt[i] * m_new * CP_L
            if dead.any():
                acc["out"] += np.bincount(cell_[dead], capf[dead], ncell)
            live = ~dead
            if live.any():
                cn = np.clip(np.searchsorted(self.rf, rn[live]) - 1, 0, nr - 1) * nz + \
                    np.clip(np.searchsorted(self.zf, zn[live]) - 1, 0, nz - 1)
                mv = cn != cell_[live]
                if mv.any():
                    tr_r.append(cell_[live][mv])
                    tr_c.append(cn[mv])
                    tr_v.append(capf[live][mv])
            alive[i[dead]] = False
            if window is not None:
                done = live & (tw[i] >= window * (1 - 1e-12))
                parked[i[done]] = True
                alive[i[done]] = False
            steps += 1
        if window is not None:
            # parcels still in flight at the end of the window: their capacity leaves this
            # window's network from the cell they are in, and they carry on next step
            alive |= parked
            ii = np.flatnonzero(parked)
            ci = np.clip(np.searchsorted(self.rf, np.hypot(x[ii], y[ii])) - 1, 0, nr - 1) * nz + \
                np.clip(np.searchsorted(self.zf, z[ii]) - 1, 0, nz - 1)
            acc["out"] += np.bincount(ci, wt[ii] * m[ii] * CP_L, ncell)
            self._carry = dict(x=x[ii], y=y[ii], z=z[ii], vx=vx[ii], vy=vy[ii], vz=vz[ii], a=a[ii], T=Td[ii], q=q[ii],
                               wt=wt[ii], cls=cls[ii], m0=m0[ii], t=t[ii], Teq=Teq_prev[ii], cellp=cell_prev[ii],
                               tin=t_in[ii], cr=cr[ii])
            alive[:] = False
        if alive.any():
            ii = np.flatnonzero(alive)
            fates["hover"] += float((wt[ii] * m[ii]).sum())
            fates["hover_E"] += float((wt[ii] * m[ii] * CP_L * Td[ii]).sum())
            ci = np.clip(np.searchsorted(self.rf, np.hypot(x[ii], y[ii])) - 1, 0, nr - 1) * nz + \
                np.clip(np.searchsorted(self.zf, z[ii]) - 1, 0, nz - 1)
            acc["out"] += np.bincount(ci, wt[ii] * m[ii] * CP_L, ncell)
        fates["steps"] = steps
        tf, tt, tv = self._transfers(np.concatenate(tr_r) if tr_r else np.zeros(0, int),
                                     np.concatenate(tr_c) if tr_c else np.zeros(0, int),
                                     np.concatenate(tr_v) if tr_v else np.zeros(0))
        phi = sp.coo_matrix((tv, (tf, tt)), shape=(ncell, ncell)).tocsr()
        acc = {k: v.reshape(nr, nz) for k, v in acc.items()}
        acc["phi"] = phi
        acc["rhoq"] = acc["rhoq"] / self.vol
        state[state == 0] = 4                        # still in flight: hover (or carried on, in a window)
        if window is None:
            self._last_state = state
        coll = {k: v.reshape(nt, n_cls, nr, nz) / self.vol[None, None] for k, v in coll.items()}
        coll = self._fold_fates(coll, fates, tagged=tag is not None)
        hand = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cross.items()}
        return acc, coll, dep_m, dep_E, fates, top_by_cls, hand

    def _transfers(self, f, t, v):
        """The trace's cell-to-cell capacity transfers (from cell, to cell, W/K), as given or, with
        cfg.adjacent_transfers, each one that jumps more than one cell in r or z split into a chain of
        moves to a neighbouring cell (diagonal neighbours included) along the straight line: the same flux
        leaves the start cell and arrives at the end cell, the cells between pass it on."""
        f, t, v = np.asarray(f, np.intp), np.asarray(t, np.intp), np.asarray(v, float)
        if not self.cfg.adjacent_transfers or len(f) == 0:
            return f, t, v
        nz = self.nz
        i0, j0, i1, j1 = f // nz, f % nz, t // nz, t % nz
        k = np.maximum(np.abs(i1 - i0), np.abs(j1 - j0))
        far = k > 1
        if not far.any():
            return f, t, v
        K = k[far]
        g = np.repeat(np.arange(len(K)), K)                       # one row per one-cell move
        s = np.arange(len(g)) - np.repeat(np.cumsum(K) - K, K)    # move index within its chain
        a0, b0 = i0[far][g], j0[far][g]
        di, dj, Kg = (i1 - i0)[far][g], (j1 - j0)[far][g], K[g]
        pt = lambda q: ((a0 + np.rint(di * q / Kg)).astype(np.intp) * nz   # noqa: E731
                        + (b0 + np.rint(dj * q / Kg)).astype(np.intp))
        return (np.concatenate([f[~far], pt(s)]), np.concatenate([t[~far], pt(s + 1)]),
                np.concatenate([v[~far], v[far][g]]))

    def _fate_tag(self, n):
        """Per-parcel fate index (0..4, FATES) from the previous trace, or None (no previous trace of
        these n parcels, or cfg.mist_scavenge_fate off)."""
        st = getattr(self, "_last_state", None)
        if not self.cfg.mist_scavenge_fate or st is None or len(st) != n:
            return None
        return np.clip(np.where(st > 0, st, 4) - 1, 0, N_FATES - 1).astype(np.intp)

    def _fold_fates(self, coll, fates, tagged):
        """coll arrays (nt, n_cls, nr, nz) -> (n_cls, nr, nz), plus coll['vF'] (N_FATES, n_cls, nr, nz): the
        relative-speed-weighted collector residence by the collector's fate (the weight the scavenging rate
        of _scavenge_rate is linear in). Untagged (first trace, transient windows): every cell and class
        split by the trace's overall fate fractions."""
        out = {k: v.sum(axis=0) for k, v in coll.items()}
        if tagged:
            out["vF"] = coll["v"]
        else:
            fm = np.array([max(fates.get(f, 0.0), 0.0) for f in FATES])
            fm = fm / fm.sum() if fm.sum() > 0 else np.eye(N_FATES)[3]
            out["vF"] = fm[:, None, None, None] * out["v"][None]
        return out

    def _Er_at(self, Er_face, r, iz):
        j = np.clip(np.searchsorted(self.rf, r) - 1, 0, self.nr - 1)
        r0, r1 = self.rf[j], self.rf[j + 1]
        f = np.clip((r - r0) / np.maximum(r1 - r0, 1e-12), 0, 1)
        return Er_face[j, iz] * (1 - f) + Er_face[j + 1, iz] * f

    # ------------------------------------------------------------------ driver
    @runstore.hook("spray_cfd")
    def solve(self, verbose=False):
        c = self.cfg
        nr, nz = self.nr, self.nz
        has_spray = any(j.flow_kg_s > 0 for j in self.inj)
        n_cls = len(self.inj) * self.ns
        coll_a = np.concatenate([d / 2 for d in self.spray_d0]) if self.spray_d0 else np.zeros(0)
        film_out = dict(drain=0.0, drain_E=0.0, ambient_loss_W=0.0)
        fates, top_cls, hand_sp = None, np.zeros(n_cls), None
        dep_m = dep_E = np.zeros(nz)
        hist, flow_res = [], []
        w_prev = None
        n_outer = c.outer_iters if (has_spray or c.wall_U > 0 or self.nb) else 2
        rng_seed = c.seed
        if has_spray and c.warm_start:
            self._warm_start()
        AX, AG = [], []            # Anderson history: iterates and their images
        f_prev_norm = None
        dp_hist, fz_hist, hov_hist, bounded_hist = [], [], [], []
        converged = False
        avg_from = c.src_average if c.src_average > 0 else None
        gaps = []                  # per outer iteration from the 2nd trace on: (Fz, Sh) relative trace-vs-source gap
        for it in range(n_outer):
            self._n_bounded = 0
            x_in = np.concatenate([self.h.ravel() / 2500.0, self.w.ravel() * 1e3])
            if has_spray:
                Er = self.gauss_field(self.src["rhoq"]) if self.src is not None else np.zeros((nr + 1, nz))
                acc, coll, dep_m, dep_E, fates, top_cls, hand_sp = self.trace(np.random.default_rng(rng_seed), Er)
                new = dict(acc)
                new.update(coll_n=coll["n"], coll_v=coll["v"], coll_q2=coll["q2"], coll_vF=coll["vF"])
                # The Patankar reference state is the one the trace SAW; it is never relaxed (relaxing it
                # pairs a source with a state it was not evaluated at, and the correction then pins the
                # gas to its own past: measured ~1%/iteration progress).
                ref = dict(w_star=self.w.copy(), h_star=self.h.copy(), u_star=self.u.copy(), v_star=self.v.copy())
                om = 1.0
                if self.src is None:
                    self.src = new
                else:
                    om = c.relax_src
                    # fresh trace vs the sources it updates: at a fixed point (or around the mean of a
                    # noise floor) the gap has no systematic sign; a drift or a cycle gives it one
                    gaps.append(((new["Fz"].sum() - self.src["Fz"].sum()) / max(abs(self.src["Fz"].sum()), 1e-9),
                                 (new["Sh"].sum() - self.src["Sh"].sum()) / max(abs(self.src["Sh"].sum()), 1.0)))
                    if avg_from is not None and it >= avg_from:
                        om = min(om, 1.0 / (it - avg_from + 2))
                    for k_ in new:
                        self.src[k_] = om * new[k_] + (1 - om) * self.src[k_]
                self.src.update(ref)
                self.src["coll_a"] = coll_a
                # The spray's fates, top flow by class and wall deposit are relaxed / averaged exactly like
                # the sources the gas receives. Each trace conserves water (fates - injected = vapor it
                # condensed), but the gas sees the AVERAGED condensation: reporting the last trace's fates
                # against it left a ring spray entrained to the top at water closure -13 % (last trace
                # 2.7 % condensed, sources 1.3 %), and the corona stage took that trace's top flow.
                fates, top_cls, dep_m, dep_E = self._average_spray_outputs(om, fates, top_cls, dep_m, dep_E)
            flow_res += self.simple(c.simple_first if it == 0 else c.simple_per_outer)
            self._dep_m, self._dep_E = dep_m, dep_E
            self.solve_scalars(sweeps=2)
            if self.nb:
                # The weight of the mist the gas carries, under-relaxed from one outer iteration to the
                # next (the fixed point is unchanged). Mist growing in the slow sublayer of a cold wall
                # loads it heavily; its weight turns the near-wall flow down, which holds the mist
                # longer -- taken at once, that cycled ('oscillating', Fu 2022 probe: 70 C inlet with
                # mist, 25 C wall), relaxed by half it settles in ~30 iterations.
                ld = self.liquid_suspended()
                self._load_b = ld if self._load_b is None else 0.5 * ld + 0.5 * self._load_b
            fsd = self.film_state
            film_out = dict(drain=fsd["drain"], drain_E=fsd["drain_E"], ambient_loss_W=fsd["ambient_loss_W"])
            if has_spray and c.anderson > 0:
                # Anderson acceleration (Walker & Ni 2011) of x -> G(x), x = (h, w). The slow mode is
                # global -- spray not warmed near the nozzle warms further along its path, so the
                # cell-local Patankar term damps it -- and Anderson's low-rank secant model finds it.
                gx = np.concatenate([self.h.ravel() / 2500.0, self.w.ravel() * 1e3])
                fx = gx - x_in
                fn = float(np.linalg.norm(fx))
                if f_prev_norm is not None and fn > 3 * f_prev_norm:
                    AX, AG = [], []
                AX.append(x_in)
                AG.append(gx)
                AX, AG = AX[-(c.anderson + 1):], AG[-(c.anderson + 1):]
                if len(AX) > 1:
                    F = np.stack([g - x for g, x in zip(AG, AX)], axis=1)
                    dF = np.diff(F, axis=1)
                    dG = np.diff(np.stack(AG, axis=1), axis=1)
                    gam, *_ = np.linalg.lstsq(dF, fx, rcond=None)
                    xn = gx - dG @ gam
                    n = self.h.size
                    h_new, w_new = xn[:n].reshape(self.h.shape) * 2500.0, xn[n:].reshape(self.w.shape) / 1e3
                    if np.all(np.isfinite(xn)) and w_new.min() > 0:
                        self.h, self.w = h_new, w_new
                        self.diagnose_T()
                f_prev_norm = fn
            w_out = float((self._Fz[:, -1] * self.w[:, -1]).sum() / self._Fz[:, -1].sum())
            hist.append(w_out)
            dp_hist.append(self._dp())
            fz_hist.append(float(self.src["Fz"].sum()) if self.src is not None else 0.0)
            hov_hist.append(float(fates["hover"] / max(fates["spray_in"], 1e-300)) if fates else 0.0)
            bounded_hist.append(self._n_bounded)
            if verbose:
                ff = fates or {}
                if self.src is not None:
                    cpm = CP_A + self.w * CP_V + self.liquid_in_h() * CP_L
                    gas_h = float((self.src["Sh"] + self.src["Bh"] / cpm * (self.src["h_star"] - self.h)).sum())
                    gas_w = float((self.src["Sw"] + self.src["Aw"] * (self.src["w_star"] - self.w)).sum())
                    print(f"     drop-side Sh*={self.src['Sh'].sum():.1f} W gas-applied {gas_h:.1f} W | "
                          f"Sw*={self.src['Sw'].sum():.2e} applied {gas_w:.2e} kg/s")
                print(f"  it {it}: w_out={w_out:.6f} flow_res={flow_res[-1]:.2e} "
                      f"spray top/bot/wall/hov={ff.get('top', 0):.2e}/{ff.get('bottom', 0):.2e}/{ff.get('wall', 0):.2e}/"
                      f"{ff.get('hover', 0):.2e} steps={ff.get('steps', 0)} umin={self.u.min():.2f}", flush=True)
            # converged: outlet humidity steady, flow converged, and the gas actually receives the
            # traced (drop-side) enthalpy and vapor sources to within src_tol
            src_ok = True
            if self.src is not None:
                cpm = CP_A + self.w * CP_V + self.liquid_in_h() * CP_L
                Sh_d = float(self.src["Sh"].sum())
                Sh_g = float(getattr(self, "_Sh_applied", Sh_d))
                src_ok = abs(Sh_g - Sh_d) <= c.src_tol * max(abs(Sh_d), 1.0)
            self.conv = dict(w_change=abs(w_out - w_prev) / self.w_in if w_prev is not None else np.inf,
                             flow_res=flow_res[-1], src_ok=src_ok)
            dp_scale = max(abs(dp_hist[-1]), 0.5 * self.rho0 * self.inlet.U ** 2)
            dp_ok = len(dp_hist) >= 3 and max(abs(dp_hist[-1] - dp_hist[-2]), abs(dp_hist[-2] - dp_hist[-3])) \
                < c.dp_tol * dp_scale if (has_spray or c.wall_U > 0) else True
            self.conv["dp_change"] = abs(dp_hist[-1] - dp_hist[-2]) / dp_scale if len(dp_hist) >= 2 else np.inf
            self.conv["dp_ok"] = dp_ok
            avg_ok = True
            if avg_from is not None and has_spray:
                g = np.asarray(gaps[max(avg_from - 1, 0):])   # gaps[k] belongs to outer iteration k + 1
                avg_ok = len(g) >= 5 and bool(np.all(np.abs(g.mean(axis=0)) <= 2 * g.std(axis=0) / np.sqrt(len(g))
                                                     + c.avg_gap_tol))
            self.conv["averaging_ok"] = avg_ok
            converged = bool(w_prev is not None and it + 1 >= min(c.min_outer, n_outer) and abs(w_out - w_prev) < c.tol * self.w_in
                             and flow_res[-1] < 1e-3 and src_ok and dp_ok and avg_ok)
            if converged:
                break
            W = c.stall_window
            if c.src_average < 0 and avg_from is None and has_spray and it + 1 >= c.min_outer and len(dp_hist) >= W:
                if all(_no_trend(v[-W:]) for v in (dp_hist, hist)):
                    avg_from = it + 1
            w_prev = w_out
        self.convergence = self._convergence_report(converged, hist, dp_hist, fz_hist, hov_hist,
                                                    bounded_hist, flow_res)
        g = np.asarray(gaps[max((avg_from or 1) - 1, 0):]).reshape(-1, 2)
        self.convergence.update(averaged_from=avg_from, n_averaged=len(g) if avg_from is not None else 0,
                                gap_Fz_mean=float(g[:, 0].mean()) if len(g) else 0.0,
                                gap_Fz_std=float(g[:, 0].std()) if len(g) else 0.0,
                                gap_Sh_mean=float(g[:, 1].mean()) if len(g) else 0.0,
                                gap_Sh_std=float(g[:, 1].std()) if len(g) else 0.0)
        if fates is None:
            fates = dict(top=0.0, bottom=0.0, wall=0.0, hover=0.0, evaporated=0.0, top_E=0.0, bottom_E=0.0,
                         hover_E=0.0, evaporated_E=0.0, spray_in=0.0, spray_in_E=0.0, steps=0)
        return self._result(fates, top_cls, hand_sp, film_out, hist, flow_res, it + 1)

    def film_diagnostics(self):
        """The falling film's regime, from the converged film flow (diagnostic only):
          Re_f_max, delta_max_um   largest film Reynolds number 4 Gamma / mu_l and local Nusselt thickness
          h_film_min               smallest film conductance k_l / delta (x wavy factor), W/m^2K: compare
                                   with wall_U to see whether the film's resistance matters
          entrainment_ratio        Ishii & Grolmes (1975) inception: the gas velocity over the one at which
                                   roll-wave entrainment starts, mu_l j_g / sigma sqrt(rho_g / rho_l) =
                                   11.78 N_mu^0.8 Re_f^(-1/3) (N_mu < 1/15, Re_f < 1635); 0 below their
                                   minimum film Reynolds number 160, where no film entrains. < 1: the film
                                   carries its water to the drain."""
        from .spray_tower import mu_liquid, surface_tension
        fs = self.film_state
        G_ = np.asarray(fs["Gout"], float)
        if not np.any(G_ > 0):
            return dict(Re_f_max=0.0, delta_max_um=0.0, h_film_min=float("inf"), entrainment_ratio=0.0)
        g_f = float(np.sqrt(self._gx ** 2 + self._gy ** 2 + self._gz ** 2)) or G
        Tf = np.asarray(fs["T"], float)
        h, d, Re = film_conductance(G_, 2 * np.pi * self.R, Tf, g=g_f)
        k = int(np.argmax(Re))
        mu, sig = float(mu_liquid(Tf[k])), float(surface_tension(Tf[k]))
        rg = self.rho0
        Nmu = mu / np.sqrt(RHO_L * sig * np.sqrt(sig / (g_f * (RHO_L - rg))))
        jg_on = 11.78 * Nmu ** 0.8 * max(Re[k], 1e-9) ** (-1 / 3) * sig / mu / np.sqrt(rg / RHO_L)
        ratio = 0.0 if Re[k] < 160 else self.inlet.U / jg_on
        return dict(Re_f_max=float(Re[k]), delta_max_um=float(d.max() * 1e6), h_film_min=float(h[G_ > 0].min()),
                    entrainment_ratio=float(ratio))

    def flooding(self):
        """Approach to flooding of the counter-current spray, from its drop sizes and the updraft.
          drift-flux (Wallis 1969; Richardson & Zaki 1954 hindered settling, n = 4.45 Re^-0.1):
            drops slip through the gas at u_d + u_g = v_t (1 - a)^(n-1) at hold-up a, so a size
            class carrying superficial liquid flux j_L floods -- no steady hold-up exists -- once
            the gas superficial velocity j_G passes j_G,flood(j_L), the j_G at which
            max_a a [v_t (1 - a)^(n-1) - j_G / (1 - a)] = j_L. Per class (equal-mass bins of the
            nozzle's size distribution, each with its own j_L): flood_ratio = j_G / j_G,flood.
            Sprays hold ~1e-3 of the volume, so j_G,flood ~ v_t: the class's terminal velocity.
          entrained_frac      spray mass in classes past flooding (j_G >= j_G,flood): carried up
          flood_ratio_mm      flood ratio of the mass-median class
          local_updraft_frac  of the spray mass held in the tube, the fraction in cells whose upward
                              gas velocity exceeds that class's terminal velocity (the spray's own
                              recirculation makes local updrafts several times the bulk one)
          holdup / holdup_free  traced spray liquid in the tube (kg) and the same flow falling
                              through still air (sum m_k L / v_t,k over the drop's fall length)"""
        A = np.pi * self.R ** 2
        jG = self.inlet.U
        rho_g = self.rho0
        out = dict(flood_ratio=[], j_L=[], v_t=[], d=[])
        held_up, held, free = 0.0, 0.0, 0.0
        uc = self.cell_velocity()[0]
        cn = self.src["coll_n"] if self.src is not None else None
        k = 0
        for ji, j in enumerate(self.inj):
            for d in self.spray_d0[ji]:
                vt = float(terminal_velocity(d / 2, rho_g))
                jL = j.flow_kg_s / self.ns / RHO_L / A
                re = rho_g * vt * d / MU_G
                n = 4.45 * max(re, 1.0) ** -0.1
                al = np.linspace(1e-6, 0.3, 3000)
                def jl_max(jg):
                    return float(np.max(al * (vt * (1 - al) ** (n - 1) - jg / (1 - al))))
                lo, hi = 0.0, vt
                if jL <= 0 or jl_max(0.0) < jL:
                    jgf = 0.0
                else:
                    for _ in range(50):
                        mid = 0.5 * (lo + hi)
                        lo, hi = (mid, hi) if jl_max(mid) >= jL else (lo, mid)
                    jgf = lo
                out["flood_ratio"].append(jG / max(jgf, 1e-9))
                out["j_L"].append(jL)
                out["v_t"].append(vt)
                out["d"].append(float(d))
                m_k = j.flow_kg_s / self.ns
                free += m_k * j.z / vt if j.flow_kg_s > 0 else 0.0
                if cn is not None and k < cn.shape[0]:
                    mass = cn[k] * self.vol * RHO_L * np.pi / 6 * d ** 3      # number/m^3 x vol x drop mass
                    held += float(mass.sum())
                    held_up += float(mass[uc > vt].sum())
                k += 1
        fr = np.asarray(out["flood_ratio"])
        w = np.asarray(out["j_L"])
        tot = max(w.sum(), 1e-300)
        mm = int(np.argsort(out["d"])[len(fr) // 2]) if len(fr) else 0
        liq = float(self.src["liq"].sum()) if self.src is not None else 0.0
        return dict(entrained_frac=float(w[fr >= 1].sum() / tot) if len(fr) else 0.0,
                    flood_ratio_mm=float(fr[mm]) if len(fr) else 0.0,
                    flood_ratio_max=float(fr.max()) if len(fr) else 0.0,
                    local_updraft_frac=held_up / held if held > 0 else 0.0,
                    holdup_kg=liq, holdup_free_kg=free,
                    by_class=dict(d_um=[x * 1e6 for x in out["d"]], v_t=out["v_t"], flood_ratio=list(map(float, fr))))

    @runstore.hook("spray_cfd.transient")
    def solve_transient(self, verbose=False, from_steady=True):
        """Time-accurate spray: the hold-up as a state, carried from step to step.

        The steady solve (solve) traces every parcel through a frozen gas and relaxes the sources
        toward that trace: a fixed-point iteration, with no time in it. Where the spray's hold-up
        and the updraft holding it feed back (counter-current sprays near flooding) that iteration
        cycles, and its last iterate is an arbitrary phase of a cycle that may not exist in
        physical time. Here a batch of parcels is injected each step of tr_dt seconds; every
        parcel in the tube (this batch and the survivors of earlier ones) advances exactly tr_dt
        through the current gas (trace_reference's physics, window mode); the step's sources are
        that window's rates, applied UNRELAXED; the gas then takes tr_simple warm-started SIMPLE
        iterations and the scalar solve. The gas is quasi-steady within a step -- its momentum
        adjusts over an eddy turnover (R / U ~ 0.1-0.2 s) against hold-up changes over a drop's
        residence (seconds); diag['transient']['timescales'] reports both -- so physical time
        lives in the parcels' hold-up, which is where the feedback is. Statistics: tr_spin
        seconds discarded, then tr_avg seconds averaged; uncertainties are batch means
        (tr_batches batches; se = std / sqrt(n_b)). Returns a TowerResult whose outlet and diag
        scalars are those time averages; diag['transient'] has the series, the pulsation
        amplitude and its dominant period. Starts from the current state (from_steady: run
        solve() first if nothing has been solved). Hovering parcels are cut at tr_t_max."""
        c = self.cfg
        if from_steady and self.src is None:
            self.solve()
        t_max = c.t_max
        c.t_max = max(c.t_max, c.tr_t_max)
        try:
            return self._solve_transient(verbose)
        finally:
            c.t_max = t_max

    def _solve_transient(self, verbose):
        c = self.cfg
        nr, nz = self.nr, self.nz
        has_spray = any(j.flow_kg_s > 0 for j in self.inj)
        if not has_spray:
            return self.solve()
        coll_a = np.concatenate([d / 2 for d in self.spray_d0])
        self._load_b = None                  # time-accurate: the gas carries the live mist loading
        rng = np.random.default_rng(c.seed + 104729)
        dt = c.tr_dt
        n_spin, n_avg = int(round(c.tr_spin / dt)), int(round(c.tr_avg / dt))
        carry = None
        series = {k: [] for k in ("t", "w_out", "dp", "Fz", "holdup", "top", "n_parcels", "flow_res", "u_min")}
        avg_out, avg_diag = {}, {}
        avg_fields = {}
        hand_acc, top_acc, n_acc = [], None, 0
        flow_res = []
        hist = []
        fates = film_out = None
        save_n = c.n_per_bin
        F_keys = ("u", "v", "p", "h", "w", "l", "T", "nut")
        import time as _time
        t0 = _time.time()
        for step in range(n_spin + n_avg):
            Er = self.gauss_field(self.src["rhoq"]) if self.src is not None else np.zeros((nr + 1, nz))
            c.n_per_bin = c.tr_n_per_bin
            try:
                Pn = self._spawn(rng)
            finally:
                c.n_per_bin = save_n
            P = Pn if carry is None or len(carry["x"]) == 0 else {k: np.concatenate([Pn[k], carry[k]]) if k in Pn else None
                                                                    for k in carry}
            if carry is not None and len(carry["x"]):
                n_new = len(Pn["x"])
                for k_, v_ in (("t", 0.0), ("tin", 0.0), ("cellp", -1)):
                    P[k_] = np.concatenate([np.full(n_new, v_, dtype=carry[k_].dtype), carry[k_]])
                P["Teq"] = np.concatenate([Pn["T"] - 1.0, carry["Teq"]])
                r_ = np.hypot(Pn["x"], Pn["y"])
                vr_ = np.where(r_ > 0, (Pn["x"] * Pn["vx"] + Pn["y"] * Pn["vy"]) / np.where(r_ > 0, r_, 1.0), 0.0)
                P["cr"] = np.concatenate([np.stack([r_, Pn["a"], Pn["q"], Pn["T"], vr_, Pn["vz"]], axis=1), carry["cr"]])
            acc, coll, dep_m, dep_E, fates, top_cls, hand_sp = self.trace_reference(rng, Er, P0=P, window=dt)
            carry = self._carry
            new = dict(acc)
            new.update(coll_n=coll["n"], coll_v=coll["v"], coll_q2=coll["q2"], coll_vF=coll["vF"])
            ref = dict(w_star=self.w.copy(), h_star=self.h.copy(), u_star=self.u.copy(), v_star=self.v.copy())
            # A window's parcels are a thin sample of the hold-up (a few per cell, each for one window),
            # and the gas answers that patchiness nonlinearly (saturation, fog): measured on a fine
            # entrained ring spray, raw window sources took the outlet humidity 0.004-0.016 against
            # the steady 0.0187. The gas sees the sources' running mean over tr_src_tau instead (the
            # same as tr_src_tau / tr_dt times more parcels while the hold-up changes slower than that).
            om = min(1.0, dt / c.tr_src_tau) if c.tr_src_tau > 0 and self.src is not None and step > 0 else 1.0
            if om < 1.0:
                for k_ in new:
                    new[k_] = om * new[k_] + (1 - om) * self.src[k_]
            self.src = new
            self.src.update(ref)
            self.src["coll_a"] = coll_a
            flow_res += self.simple(c.tr_simple)
            self._dep_m, self._dep_E = dep_m, dep_E
            self.solve_scalars(sweeps=2)
            fsd = self.film_state
            film_out = dict(drain=fsd["drain"], drain_E=fsd["drain_E"], ambient_loss_W=fsd["ambient_loss_W"])
            w_out = float((self._Fz[:, -1] * self.w[:, -1]).sum() / self._Fz[:, -1].sum())
            hist.append(w_out)
            for k_, v_ in (("t", (step + 1) * dt), ("w_out", w_out), ("dp", self._dp()), ("Fz", float(self.src["Fz"].sum())),
                           ("holdup", float(self.src["liq"].sum())), ("top", fates["top"] / max(fates["spray_in"], 1e-300)),
                           ("n_parcels", len(carry["x"])), ("flow_res", flow_res[-1]), ("u_min", float(self.u.min()))):
                series[k_].append(v_)
            if verbose and step % 25 == 0:
                print(f"  t={(step + 1) * dt:6.2f} w_out={w_out:.5f} dp={series['dp'][-1]:7.2f} hold={series['holdup'][-1]:.4f} "
                      f"top={series['top'][-1]:.3f} parcels={len(carry['x'])} res={flow_res[-1]:.1e} "
                      f"[{_time.time() - t0:.0f}s]", flush=True)
            if step >= n_spin:
                r = self._result(fates, top_cls, hand_sp, film_out, hist, flow_res, step + 1)
                for d_src, d_acc in ((r.outlet, avg_out), (r.diag, avg_diag)):
                    for k_, v_ in d_src.items():
                        if isinstance(v_, (float, int, np.floating)) and not isinstance(v_, bool):
                            d_acc.setdefault(k_, []).append(float(v_))
                        elif isinstance(v_, np.ndarray):
                            d_acc.setdefault(k_, []).append(v_.copy())
                        elif k_ == "spray_fates":
                            for kk, vv in v_.items():
                                d_acc.setdefault("fate_" + kk, []).append(float(vv))
                for k_ in F_keys:
                    avg_fields[k_] = avg_fields.get(k_, 0.0) + getattr(self, k_)
                for k_ in ("N", "M"):
                    if self.nb:
                        avg_fields[k_] = avg_fields.get(k_, 0.0) + getattr(self, k_)
                srcs = avg_fields.setdefault("_src", {})
                for k_, v_ in self.src.items():
                    if isinstance(v_, np.ndarray) and k_ != "coll_a":
                        srcs[k_] = srcs.get(k_, 0.0) + v_
                if hand_sp is not None and len(hand_sp["wt"]):
                    hand_acc.append(hand_sp)
                top_acc = top_cls.copy() if top_acc is None else top_acc + top_cls
                n_acc += 1
        # ---- time averages: the mean state, and the outlet/diag numbers averaged step by step
        for k_ in F_keys + (("N", "M") if self.nb else ()):
            setattr(self, k_, avg_fields[k_] / n_acc)
        self.src = {k_: v_ / n_acc for k_, v_ in avg_fields["_src"].items()}
        self.src["coll_a"] = coll_a
        hand = {k_: np.concatenate([h[k_] for h in hand_acc]) for k_ in hand_acc[0]} if hand_acc else None
        if hand is not None:
            hand["wt"] = hand["wt"] / n_acc               # each step's crossings are that step's rates
        fates_m = dict(fates)
        res = self._result(fates_m, top_acc / n_acc, hand, film_out, hist, flow_res, n_spin + n_avg)
        nbat = max(2, c.tr_batches)
        def stats(v):
            v = np.asarray(v, float)
            b = np.array([x.mean() for x in np.array_split(v, nbat)])
            return float(v.mean()), float(b.std(ddof=1) / np.sqrt(nbat))
        se = {}
        for k_, v_ in avg_out.items():
            if isinstance(v_[0], np.ndarray):
                res.outlet[k_] = np.mean(v_, axis=0)
            elif k_.startswith("fate_"):
                continue
            else:
                res.outlet[k_], se[k_] = stats(v_)
        for k_, v_ in avg_out.items():
            if k_.startswith("fate_"):
                res.outlet["spray_fates"][k_[5:]] = stats(v_)[0]
        for k_, v_ in avg_diag.items():
            if not isinstance(v_[0], np.ndarray) and k_ in res.diag:
                res.diag[k_] = stats(v_)[0]
        # pulsation: amplitude and dominant period of dp over the averaging window
        dp_s = np.asarray(series["dp"][n_spin:])
        x = dp_s - dp_s.mean()
        spec = np.abs(np.fft.rfft(x)) ** 2
        fq = np.fft.rfftfreq(len(x), dt)
        kmax = int(np.argmax(spec[1:]) + 1) if len(spec) > 1 else 0
        U = self.inlet.U
        hold = np.asarray(series["holdup"][n_spin:])
        m_s = sum(j.flow_kg_s for j in self.inj)
        tr = dict(dt=dt, t_spin=n_spin * dt, t_avg=n_avg * dt, n_batches=nbat, se=se, series=series,
                  dp_std_rel=float(x.std() / max(abs(dp_s.mean()), 1e-9)),
                  w_out_std_rel=float(np.std(series["w_out"][n_spin:]) / max(np.mean(series["w_out"][n_spin:]), 1e-12)),
                  dp_period_s=float(1 / fq[kmax]) if kmax else 0.0,
                  dp_period_power_frac=float(spec[kmax] / max(spec[1:].sum(), 1e-300)) if kmax else 0.0,
                  # trend over the averaging window, in units of its batch-mean se (stationarity check)
                  dp_trend=float(np.polyfit(np.arange(len(dp_s)) * dt, dp_s, 1)[0] * n_avg * dt / max(stats(dp_s)[1], 1e-12)),
                  timescales=dict(gas_turnover_s=self.R / U, flow_through_s=self.L / U,
                                  spray_residence_s=float(hold.mean() / max(m_s, 1e-12))),
                  wall_s=_time.time() - t0, mean_parcels=float(np.mean(series["n_parcels"])))
        res.diag["transient"] = tr
        res.diag["convergence"] = dict(res.diag.get("convergence") or {}, status="unsteady_averaged")
        res.diag["converged"] = True
        res.diag["flooding"] = self.flooding()
        return res

    def _average_spray_outputs(self, om, fates, top_cls, dep_m, dep_E):
        """Running relaxation (weight om on the new trace) of the trace outputs that enter the water and
        energy balance; om = 1 restarts it."""
        new = dict(fates=dict(fates), top_cls=np.asarray(top_cls, float), dep_m=np.asarray(dep_m, float),
                   dep_E=np.asarray(dep_E, float))
        av = getattr(self, "_spray_avg", None)
        if om >= 1.0 or av is None:
            self._spray_avg = new
        else:
            av["fates"] = {k: (om * v + (1 - om) * av["fates"].get(k, v)) if k != "steps" else v
                           for k, v in new["fates"].items()}
            for k in ("top_cls", "dep_m", "dep_E"):
                av[k] = om * new[k] + (1 - om) * av[k]
        av = self._spray_avg
        return dict(av["fates"]), av["top_cls"].copy(), av["dep_m"].copy(), av["dep_E"].copy()

    def _dp(self):
        """Area-averaged inlet-to-outlet pressure drop (Pa)."""
        return float(((self.p[:, 0] - self.p[:, -1]) * self.ring).sum() / (np.pi * self.R ** 2))

    def dp_budget(self):
        """The axial momentum balance of the gas over the whole tube behind _dp(), per unit tube area (Pa):
        wall friction (the discrete wall link mu u / y), the spray drag the gas receives (Patankar form, as
        applied on the u faces), Boussinesq buoyancy, the axial momentum-flux change, and what is left
        (closure: the area-averaged first/last cell centres vs the faces, viscous normal stress). Also
        the spray's hold-up (kg) and its weight per unit area: for falling drops near terminal speed
        the spray term is that weight."""
        A = np.pi * self.R ** 2
        uc, _ = self.cell_velocity()
        F_wall = float((MU_G * uc[-1, :] / (self.R - self.rc[-1]) * 2 * np.pi * self.R * self.dzc).sum())
        F_spray, holdup = 0.0, 0.0
        if self.src is not None:
            J = np.arange(1, self.nz)
            Su = 0.5 * (self.src["Fz"][:, J - 1] + self.src["Fz"][:, J])
            Cu = 0.5 * (self.src["Cz"][:, J - 1] + self.src["Cz"][:, J])
            F_spray = float((Su + Cu * (self.src["u_star"][:, J] - self.u[:, J])).sum())
            holdup = float(self.src["liq"].sum())
        F_buoy = 0.0
        if self.cfg.buoyancy:
            rho_c = rho_dry(self.T, self.w) * (1 + self.w) + self.rho_d * self._buoyant_load()
            fb = -(rho_c - self.rho_ref) * G if self._g_default else (rho_c - self.rho_ref) * self._gz
            F_buoy = float((fb * self.vol).sum())
        mom = float((self.rho0 * (self.u[:, -1] ** 2 - self.u[:, 0] ** 2) * self.ring).sum())
        dp = self._dp()
        out = dict(dp=dp, wall=F_wall / A, spray=-F_spray / A, buoyancy=-F_buoy / A, momentum_flux=mom / A,
                   holdup_kg=holdup, holdup_weight=holdup * G / A)
        out["closure"] = dp - (out["wall"] + out["spray"] + out["buoyancy"] + out["momentum_flux"])
        return out

    def _convergence_report(self,converged, hist, dp_hist, fz_hist, hov_hist, bounded_hist, flow_res):
        """How the outer (gas <-> spray) iteration ended. status:
          converged    -- the stopping test passed: outlet humidity steady to cfg.tol, pressure
                          drop steady to cfg.dp_tol (twice running), flow residual < 1e-3, the gas
                          receives the traced sources (src_tol) and, if the sources were being
                          averaged (averaged_from), fresh traces show no systematic gap to them;
          noise_floor  -- the cap was hit with outlet humidity and pressure drop inside 1% over the
                          trailing window: the iteration sits at the trace's discrete-event noise
                          (each new trace re-perturbs the momentum sources);
          settling     -- (cfg.settle_band > 0) the cap was hit with both bands under settle_band and
                          no one-way creep: a slow approach a few % from steady, not a cycle;
          drifting     -- the cap was hit while dp and/or outlet humidity still creep one way
                          (trailing-window trend beyond its scatter, at most one reversal since
                          start-up): not converged YET -- iterate on (solve again with
                          cfg.warm_start = False continues from this state);
          oscillating  -- the cap was hit while the iterate still swings (e.g. a
                          counter-current spray near flooding: drop hold-up and the updraft that
                          holds it feed back, the iteration has no stable fixed point -- a limit
                          cycle whose period scales as 1/relax_src -- and the last iterate is an
                          arbitrary phase of it). The returned state is NOT a steady solution; the
                          trailing-window mean and band say how far off it can be.
        Bands are (max - min) / |mean| over the last max(5, n/4) outer iterations."""
        n = len(hist)
        k = max(5, n // 4)
        def band(v):
            v = np.asarray(v[-k:], float)
            if len(v) == 0:
                return 0.0, 0.0
            m = float(v.mean())
            return m, float((v.max() - v.min()) / max(abs(m), 1e-300))
        dp_m, dp_b = band(dp_hist)
        w_m, w_b = band(hist)
        fz_m, fz_b = band(fz_hist)
        if converged:
            status = "converged"
        elif n >= 2 * k and dp_b < 0.01 and w_b < 0.01:
            status = "noise_floor"
        elif all(_drifting(v, k, min(self.cfg.min_outer, n // 4)) or band(v)[1] < 0.01 for v in (dp_hist, hist)):
            status = "drifting"
        elif n >= 2 * k and dp_b < self.cfg.settle_band and w_b < self.cfg.settle_band:
            status = "settling"
        else:
            status = "oscillating"
        return dict(status=status, converged=bool(converged), n_outer=n, window=min(k, n),
                    w_change=float(self.conv["w_change"]) if hasattr(self, "conv") else 0.0,
                    flow_res=float(flow_res[-1]) if flow_res else 0.0,
                    src_ok=bool(self.conv["src_ok"]) if hasattr(self, "conv") else True,
                    dp_change=float(self.conv.get("dp_change", 0.0)) if hasattr(self, "conv") else 0.0,
                    dp_mean=dp_m, dp_band=dp_b, w_out_mean=w_m, w_out_band=w_b, Fz_mean=fz_m, Fz_band=fz_b,
                    hover_max=float(max(hov_hist[-k:])) if hov_hist else 0.0,
                    bounded_cells=int(bounded_hist[-1]) if bounded_hist else 0,
                    bounded_total=int(sum(bounded_hist)),
                    history=dict(w_out=list(map(float, hist)), dp=list(map(float, dp_hist)), Fz=list(map(float, fz_hist)),
                                 hover=list(map(float, hov_hist)), bounded=list(map(int, bounded_hist))))

    def _warm_start(self):
        """Gas above the lowest nozzle starts at the adiabatic air + spray mixing
        equilibrium (saturated at T_f). The outer iteration's slow mode is exactly
        this global cooling (cell-local damping slows it to ~G/(G+B) per
        iteration in the dense spray core), so starting near it saves most of
        the iterations. Only the starting point: the converged answer does not
        depend on it."""
        m_s = sum(j.flow_kg_s for j in self.inj)
        if m_s <= 0:
            return
        T_s = sum(j.flow_kg_s * j.T_C for j in self.inj) / m_s
        if T_s >= self.T_in:
            return
        ma, Ti, wi = self.mdot_air, self.T_in, self.w_in
        lo, hi = T_s, Ti
        for _ in range(60):
            Tf = 0.5 * (lo + hi)
            wf = min(float(w_sat(Tf)), wi)
            rel = ma * (h_moist(Ti, wi) - h_moist(Tf, wf)) - m_s * CP_L * (Tf - T_s) - ma * (wi - wf) * CP_L * Tf
            if rel > 0:
                lo = Tf
            else:
                hi = Tf
        wf = min(float(w_sat(Tf)), wi)
        zmin = min(j.z for j in self.inj if j.flow_kg_s > 0)
        m = self.zc >= zmin
        self.w[:, m] = wf
        self.h[:, m] = h_moist(Tf, wf) + self.l[:, m] * CP_L * Tf
        self.diagnose_T()

    def _flux_at(self, j):
        """Outward axial mass flux (kg/s) through z-face j per ring."""
        return self.rho0 * self.u[:, j] * self.ring

    def _result(self, fates, top_cls, hand_sp, film_out, hist, flow_res, n_it):
        nb, nz = self.nb, self.nz
        Fz_out = self._flux_at(nz)
        Fz_in = self._flux_at(0)
        # per kg moist-air flux -> per kg dry air: scalars are per kg dry air, fluxes are moist-air mass;
        # use the dry-air fraction consistently (rho0 = rho_d (1 + w_in))
        dry = 1 / (1 + self.w_in)
        G_out, G_in = Fz_out * dry, Fz_in * dry
        # boundary fluxes exactly as the scalar operator moves them (inlet diffusion included; an
        # inflowing outlet ring carries nothing in)
        vsf = getattr(self, "_vs_face", None)
        fw_in, fw_back, fw_out = self._boundary_flux(self.w, self.w_in)
        vapor_in, vapor_out = float((fw_in - fw_back).sum()), float(fw_out.sum())
        fl_in, fl_back, fl_out = self._boundary_flux(self.l, 0.0)
        fog_out = float((fl_out + fl_back - fl_in).sum())
        fh_in, fh_back, fh_out = self._boundary_flux(self.h, self.h_in)
        mist_in, H_mist_in, mist_out_b, H_mist_out = 0.0, 0.0, np.zeros(nb), 0.0
        if nb and vsf:
            for k in range(nb):
                fm_in, fm_back, fm_out = self._boundary_flux(self.M[k], self.mist_N0[k] * self.mist_m0[k], extra=-vsf[k],
                                                             molecular=False)
                mist_in += float((fm_in - fm_back).sum())
                H_mist_in += float((fm_in * CP_L * self.T_in - fm_back * CP_L * self.T[:, 0]).sum())
                mist_out_b[k] = float(fm_out.sum())
                H_mist_out += float((fm_out * CP_L * self.T[:, -1]).sum())
        mist_out = float(mist_out_b.sum())
        spray_in = fates["spray_in"]
        scav = float(self.scav.sum()) if nb and hasattr(self, "scav") else 0.0
        sF = getattr(self, "scav_by_fate", None) if nb else None
        top_cls = np.asarray(top_cls, float)
        if sF is not None:
            # scavenged mist follows its collectors (cfg.mist_scavenge_fate): what drops carry up leaves with the
            # spray at the top; wall-bound mist is in the film (drain), evaporated mist in the vapor (applied one
            # sweep lagged: the residual keeps the lag); bottom and hover leave as liquid
            scav_f = {f: float(sF[i].sum()) for i, f in enumerate(FATES)}
            scav_sink = scav_f["bottom"] + scav_f["hover"]
            scav_sink_T = sF[[FATES.index("top"), FATES.index("bottom"), FATES.index("hover")]].sum(axis=0)
            if len(self.scav_top_cls) == len(top_cls):
                top_cls = top_cls + self.scav_top_cls
        else:
            scav_f = None
            scav_sink, scav_sink_T = scav, (self.scav.sum(axis=0) if nb and hasattr(self, "scav") else None)
        spray_top = fates["top"] + (scav_f["top"] if scav_f else 0.0)
        total_in = vapor_in + mist_in
        total_out = vapor_out + fog_out + mist_out + spray_top
        wall_cond = float(getattr(self, "wall_vap", np.zeros(1)).sum())
        water_res = (vapor_in + mist_in + spray_in - total_out - fates["bottom"] - fates["hover"] - film_out["drain"]
                     - scav_sink - fates["evaporated"])
        T_out = float((G_out * self.T[:, -1]).sum() / G_out.sum())
        H_in = float((fh_in - fh_back).sum()) + fates["spray_in_E"] + H_mist_in
        H_out = float(fh_out.sum()) + H_mist_out + fates["top_E"] + fates["bottom_E"] + fates["hover_E"] \
            + fates["evaporated_E"] + film_out["drain_E"] + film_out["ambient_loss_W"] \
            + (float((scav_sink_T * CP_L * self.T).sum()) if scav_sink_T is not None else 0.0)
        A = np.pi * self.R ** 2
        dp = self._dp()
        q_dyn = 0.5 * self.rho0 * self.inlet.U ** 2
        Fz_spray = float(self.src["Fz"].sum()) if self.src is not None else 0.0
        Emax = float(np.max(np.abs(self.gauss_field(self.src["rhoq"])))) if self.src is not None else 0.0
        S = self.w / w_sat(self.T)
        pump_W = sum(j.flow_kg_s / RHO_L * 0.5 * RHO_L * (j.v0 / self.cfg.nozzle_cd) ** 2 for j in self.inj) / PUMP_EFF
        heat_abs = (fates["bottom_E"] + film_out["drain_E"] + fates["top_E"] + fates["hover_E"] - fates["spray_in_E"])
        ks = int(np.searchsorted(self.zf, self.Ls))
        ks = min(max(ks, 1), nz)
        outlet = dict(vapor_in=vapor_in, mist_in=mist_in, spray_in=spray_in, vapor_out=vapor_out, fog_out=fog_out,
                      mist_out=mist_out, mist_out_by_bin=mist_out_b, spray_top=spray_top, spray_top_by_cls=top_cls,
                      spray_top_drops=fates["top"], mist_scavenged_by_fate=scav_f,
                      total_in=total_in, total_out=total_out,
                      outlet_total_water_frac=total_out / total_in if total_in > 0 else 1.0,
                      vapor_removed_frac=(vapor_in - vapor_out) / vapor_in, T_out=T_out,
                      film_drain=film_out["drain"], wall_condensation=wall_cond, mist_scavenged=scav,
                      mist_deposited=float(getattr(self, "_mist_dep_own", np.zeros(1)).sum()),
                      dp_Pa=dp, pump_W=pump_W, heat_absorbed_W=heat_abs,
                      wall_heat_W=float(film_out["ambient_loss_W"]),   # gas/film -> wall coolant (wall_U to T_amb)
                      # liquid mass reaching each fate per unit of spray INJECTED: cold drops gain the vapor that
                      # condenses on them, so these sum to 1 + spray_condensed_frac (1.01-1.03 for cold sprays in
                      # saturated air), not to 1
                      spray_fates={k: fates[k] / max(spray_in, 1e-12) for k in ("top", "bottom", "wall", "hover", "evaporated")},
                      spray_condensed_frac=(sum(fates[k] for k in ("top", "bottom", "wall", "hover", "evaporated"))
                                            - spray_in) / max(spray_in, 1e-12))
        diag = dict(water_residual=water_res / max(total_in, 1e-12),
                    energy_residual=(H_in - H_out) / max(abs(H_in - float((G_in * CP_A * self.T_in).sum())), 1e-9),
                    flow_residual=flow_res[-1] if flow_res else 0.0, history=hist, n_outer=n_it,
                    max_supersat=float(S.max() - 1), momentum_number=abs(Fz_spray) / A / q_dyn,
                    spray_wall_field_kV_cm=Emax / 1e5, spray_arc_margin=1 - Emax / E_BREAKDOWN_V_M,
                    hover_frac=fates["hover"] / max(spray_in, 1e-12), trace_steps=fates["steps"],
                    u_min=float(self.u.min()), recirculating=bool(self.u.min() < 0),
                    friction_factor_inlet=self.f_dev,
                    converged=getattr(self, "convergence", {}).get("converged", True),
                    convergence=getattr(self, "convergence", {}),
                    flooding=self.flooding() if self.src is not None else None,
                    dp_budget=self.dp_budget(),
                    film=self.film_diagnostics())
        # handoff to the corona stage at z = Ls: per-ring mist/fog fluxes + spray parcels that reach the top
        G_ls = self._flux_at(ks) * dry
        gas = dict(w=self.w[:, ks - 1].copy(), T=self.T[:, ks - 1].copy(), l=self.l[:, ks - 1].copy(),
                   N=self.N[:, :, ks - 1].copy() if nb else np.zeros((0, self.nr)),
                   M=self.M[:, :, ks - 1].copy() if nb else np.zeros((0, self.nr)), G=G_ls)
        hand = dict(gas=gas, spray=hand_sp, rc=self.rc, rf=self.rf, ccn=self.inlet.ccn_per_m3, rho0=self.rho0,
                    fog_top=fog_out, mist_top_by_bin=mist_out_b, fog_bin=self.fog_bin)
        if self.fog_bin is not None:
            diag["fog"] = self._fog_diagnostics(ks, G_ls, mist_out_b)
        fields = dict(T=self.T, w=self.w, S=S, l=self.l, u=self.cell_velocity()[0], v=self.cell_velocity()[1],
                      nut=self.nut, rc=self.rc, zc=self.zc,
                      spray_liq=(self.src["liq"] / self.vol) if self.src is not None else None)
        from .spray_tower import TowerResult
        return TowerResult(ok=True, outlet=outlet, fates=fates, diag=diag, handoff=hand, fields=fields)
