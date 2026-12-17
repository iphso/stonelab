"""One-dimensional reference for wall heat and mass transfer in a cooled tube carrying humid air:
the textbook correlation route that spray_cfd's resolved sublayer is checked against.

    gnielinski_nu(Re, Pr)            developed turbulent pipe Nusselt number, Gnielinski (1976),
                                     2300 < Re < 5e6 (+-10 % above 1e4, +-20 % in the transition range)
    entry_factor(z, D)               local thermal-entry enhancement d/dz [z (1 + (D/z)^(2/3))]
                                     = 1 + (1/3) (D/z)^(2/3): the local form of the mean-Nu factor
                                     1 + (D/L)^(2/3) that Gnielinski recommends (hydrodynamically developed inlet)
    humid_air_props(T, w)            rho, mu, k, cp (per kg dry air), D_v of humid air
    tube_condenser_1d(...)           marches the bulk state along a cooled tube:
        sensible  q_s = h (T_b - T_i) * Ackermann factor phi / (1 - exp(-phi)), phi = n cp_v / h, n > 0 toward
                  the wall (condensing vapor carries its sensible heat to the wall and steepens the profile)
        latent    n = rho k_m ln(1 + B), B = (Y_b - Y_i) / (1 - Y_b)   (stagnant-film / Stefan suction)
        analogy   Sh from the same correlation at Sc instead of Pr (Chilton-Colburn / Gnielinski)
        (only where the wall condenses, B > 0: a cooled wall above the dew point is dry)
        interface T_i from q_s + n (L0 + (cp_v - cp_l) T_i) = U_c (T_i - T_c): a coolant-side
                  conductance U_c to a coolant at T_c (film conduction negligible for humid air:
                  ~1e4 W/m^2K, spray_cfd.film_conductance)
Properties either "real" (temperature- and composition-dependent: the physical reference) or
"model" (spray_cfd's constant-property set: D_MOL for heat and vapor, the inlet dry-air density,
MU_G), which isolates the discretization and Stefan treatment from the property simplification.
"""
from __future__ import annotations

import numpy as np

from .spray_tower import (CP_A, CP_L, CP_V, D_MOL, L0, MU_G, P_ATM, h_moist, p_sat, pv_from_w, rho_dry,
                          vapor_diffusivity, w_from_pv, w_sat)


def gnielinski_nu(Re, Pr):
    f = (0.79 * np.log(Re) - 1.64) ** -2
    return (f / 8) * (Re - 1000) * Pr / (1 + 12.7 * np.sqrt(f / 8) * (Pr ** (2 / 3) - 1))


def entry_factor(z, D):
    return 1 + (1 / 3) * (D / np.maximum(z, 1e-9)) ** (2 / 3)


def k_humid(T_C, w):
    """Thermal conductivity of humid air (W/mK): dry air 0.0241 (T/273.15)^0.9 and water vapor
    1e-4 T - 0.0124 (T in K), weighted by mole fraction."""
    TK = np.asarray(T_C, float) + 273.15
    x = pv_from_w(w) / P_ATM
    return (1 - x) * 0.0241 * (TK / 273.15) ** 0.9 + x * (1.0e-4 * TK - 0.0124)


def mu_humid(T_C, w):
    """Viscosity of humid air (Pa s): Sutherland for air, 1.0e-5 + 4e-8 T_C for vapor, Wilke-like
    mole-fraction weighting (within ~2 % below 90 C)."""
    TK = np.asarray(T_C, float) + 273.15
    mua = 1.716e-5 * (TK / 273.15) ** 1.5 * (273.15 + 110.4) / (TK + 110.4)
    muv = 0.90e-5 + 4.0e-8 * np.asarray(T_C, float)
    x = pv_from_w(w) / P_ATM
    return (1 - x) * mua + x * muv


def humid_air_props(T_C, w, props="real", rho_d_ref=None):
    rd = float(rho_dry(T_C, w))
    rho = rd * (1 + w)
    cp = CP_A + w * CP_V                               # per kg dry air
    if props == "real":
        return dict(rho=rho, rho_d=rd, mu=float(mu_humid(T_C, w)), k=float(k_humid(T_C, w)), cp=cp,
                    cp_mass=cp / (1 + w), Dv=float(vapor_diffusivity(T_C)))
    # spray_cfd's constant set: molecular heat AND vapor diffusivity D_MOL on the inlet dry-air density
    rdr = rd if rho_d_ref is None else rho_d_ref
    return dict(rho=rho, rho_d=rd, mu=MU_G, k=rdr * D_MOL * cp, cp=cp, cp_mass=cp / (1 + w),
                Dv=rdr * D_MOL / rd)


def tube_condenser_1d(D, L, U, T_in, RH, U_c, T_c, props="real", n=400, mult=1.0, entry=True, rho0=None, wet=False):
    """Bulk march along a cooled vertical tube (inlet developed, wall at the interface temperature
    set by the coolant-side balance). U is the bulk velocity at the inlet. wet=True: the wall is a
    water film everywhere (it evaporates where B < 0); otherwise it is dry unless it condenses. Returns dict with the
    condensation rate (kg/s), outlet T (C), outlet w, the duty (W), and the local profiles."""
    w = float(w_from_pv(RH * p_sat(T_in)))
    rd0 = float(rho_dry(T_in, w))
    md = rd0 * U * np.pi * D ** 2 / 4                  # dry air, kg/s
    if rho0 is None:
        rho0 = rd0 * (1 + w)
    T = float(T_in)
    dz = L / n
    cond, duty = 0.0, 0.0
    prof = dict(z=[], T=[], w=[], Ti=[], n=[], q=[])
    for i in range(n):
        z = (i + 0.5) * dz
        pr = humid_air_props(T, w, props, rho_d_ref=rd0)
        mass_flux = md * (1 + w) / (np.pi * D ** 2 / 4)   # kg/m^2 s of mixture
        Re = mass_flux * D / pr["mu"] if props == "real" else rho0 * U * D / MU_G
        Pr = pr["mu"] * pr["cp_mass"] / pr["k"] if props == "real" else (MU_G / rho0) / (pr["k"] / (pr["rho_d"] * pr["cp"]))
        nu_k = pr["mu"] / pr["rho"] if props == "real" else MU_G / rho0
        Sc = nu_k / pr["Dv"]
        ef = entry_factor(z, D) if entry else 1.0
        h = gnielinski_nu(Re, Pr) * pr["k"] / D * ef * mult
        km = gnielinski_nu(Re, Sc) * pr["Dv"] / D * ef * mult
        Y = w / (1 + w)
        lo, hi = T_c, T
        for _ in range(60):
            Ti = 0.5 * (lo + hi)
            wi = float(w_sat(Ti))
            Yi = wi / (1 + wi)
            B = (Y - Yi) / (1 - Y)
            nflx = pr["rho"] * km * np.log1p(B) if (B > 0 or (wet and B > -0.99)) else 0.0   # dry unless wet / condensing
            phi = nflx * CP_V / h if h > 0 else 0.0                          # Ackermann: n cp_v / h
            hs = h * phi / -np.expm1(-phi) if abs(phi) > 1e-9 else h       # suction toward the wall: > h
            q = hs * (T - Ti) + nflx * (L0 + (CP_V - CP_L) * Ti)
            if q > U_c * (Ti - T_c):
                lo = Ti
            else:
                hi = Ti
        A = np.pi * D * dz
        dm = nflx * A
        # gas enthalpy lost = the energy flux through the film, constant across it: wall conduction plus the
        # vapor's enthalpy at the interface. The bulk temperature then drops with (hs - n cp_v) =
        # h phi / (exp(phi) - 1) < h: the condensing vapor's sensible heat leaves with it.
        dQ = (hs * (T - Ti) + nflx * (L0 + CP_V * Ti)) * A
        H = h_moist(T, w) * md - dQ
        cond += dm
        duty += U_c * (Ti - T_c) * A
        w = w - dm / md
        T = float((H / md - w * L0) / (CP_A + w * CP_V))
        for k_, v_ in zip(("z", "T", "w", "Ti", "n", "q"), (z, T, w, Ti, nflx, U_c * (Ti - T_c))):
            prof[k_].append(v_)
    return dict(condensation=cond, T_out=T, w_out=w, duty_W=duty, profile=prof)


def lewis_line_removal(T_in, w_in, T_out, T_wall):
    """Vapor removed (kg/kg dry air) by a gas cooled from T_in to T_out by a wall at T_wall when heat
    and vapor transfer share one analogy (Le^(2/3) ~ 1): the bulk state moves on the straight line toward
    the saturated wall state, w_in - w_out = (T_in - T_out) / (T_in - T_wall) (w_in - w_sat(T_wall)),
    capped at saturation at T_out (more condenses as fog only if the line crosses saturation)."""
    ww = float(w_sat(T_wall))
    dw = (T_in - T_out) / (T_in - T_wall) * (w_in - ww)
    ws_out = float(w_sat(T_out))
    return w_in - ws_out if w_in - dw > ws_out else dw
