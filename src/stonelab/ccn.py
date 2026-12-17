"""Aerosol activation (kappa-Koehler) and kinetic droplet growth: condensation fog
on cloud condensation nuclei (CCN) when moist air is cooled or mixed past saturation.

Used by stonelab.spray_cfd (CFDConfig(fog_model="kohler")) and by the adiabatic
parcel model below (validation/parcel_activation).

  Equilibrium   kappa-Koehler (Petters & Kreidenweis 2007, ACP 7, 1961, eq. 6):
                S_eq(r) = a_w exp(A / r),  a_w = (r^3 - r_d^3) / (r^3 - r_d^3 (1 - kappa)),
                A = 2 sigma M_w / (rho_w R T). Critical point exact (numerical) or by the
                kappa > 0.2 approximation s_c = exp(sqrt(4 A^3 / (27 kappa r_d^3))) - 1 (P&K eq. 10).
  Spectrum      sum of lognormal dry-size modes (N, r_g, sigma_g, kappa); activated number and
                dry volume at supersaturation s in closed form.
  Growth        Maxwell-Mason with Fuchs-type gas-kinetic corrections to the vapour diffusivity
                and air conductivity (Pruppacher & Klett 1997, eqs. 13.14 and 13.20; Fountoukis &
                Nenes 2005 constants): dm/dt = 4 pi r (S - S_eq) / (F_d + F_k).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import erfc

from .spray_tower import CP_A, G, K_G, M_W, P_ATM, R_D, R_U, R_V, RHO_L, dp_sat_dT, latent, p_sat, surface_tension, \
    vapor_diffusivity, w_sat

M_A = 0.02897
DELTA_V = 1.096e-7       # m, vapour jump length (Fountoukis & Nenes 2005)
DELTA_T = 2.16e-7        # m, thermal jump length
ALPHA_T = 0.96           # thermal accommodation coefficient


@dataclass(frozen=True)
class Mode:
    """Lognormal dry-aerosol mode: number (per cm^3 of air at the inlet), geometric mean DRY
    radius (m), geometric standard deviation, hygroscopicity kappa."""
    N_cm3: float
    r_g: float
    sigma_g: float
    kappa: float


def jaenicke(row, scale=1.0, kappa=0.3):
    """Modes of a Jaenicke (1993) trimodal climatology row (Seinfeld & Pandis 2006, Table 8.3: N cm^-3, number
    median DIAMETER um, log10 sigma_g), each mode's number times `scale`, one kappa."""
    N, Dp, ls = JAENICKE_1993[row]
    return tuple(Mode(n * scale, d * 0.5e-6, 10 ** l, kappa) for n, d, l in zip(N, Dp, ls))


JAENICKE_1993 = {     # verified against S&P 1998 Table 7.3 (Pandis ICTP notes), EarthSciML docs, Stephens 2018
    "urban": ((99300.0, 1110.0, 36400.0), (0.013, 0.014, 0.050), (0.245, 0.666, 0.337)),
    "rural": ((6650.0, 147.0, 1990.0), (0.015, 0.054, 0.084), (0.225, 0.557, 0.266)),
    "remote_continental": ((3200.0, 2900.0, 0.3), (0.02, 0.116, 1.8), (0.161, 0.217, 0.380)),
    "marine": ((133.0, 66.6, 3.1), (0.008, 0.266, 0.58), (0.657, 0.210, 0.396)),
}

# Cooling-tower exhaust: a wet tower draws ambient air through its fill, so the interstitial aerosol of its exhaust is
# the ambient aerosol, somewhat scrubbed by the fill and eliminators. Default: Jaenicke's rural continental spectrum
# (~8800 cm^-3, Aitken + accumulation) with every mode x 0.8 (fine-particle removal across a tower measured at
# 7-67 %, central ~20-35 %: CEC 2023 cooling-tower emissions study / Wallis et al. 2022), kappa = 0.3 (continental
# mean: Andreae & Rosenfeld 2008; Pringle et al. 2010: 0.27 +- 0.21). Drift residues (giant CCN, ~10 cm^-3 of
# ~2 um dry salt) are left out: their drops are the inlet mist. No CCN spectrum measured inside a cooling-tower
# exhaust was found; the range to test is "remote_continental" (cleaner) to "urban" (1.4e5 cm^-3).


CT_EXHAUST_MODES = jaenicke("rural", 0.8)
SPECTRA = {"ct_exhaust": CT_EXHAUST_MODES, **{k: jaenicke(k) for k in JAENICKE_1993},
           "acc1000": (Mode(1000.0, 0.05e-6, 2.0, 0.3),)}


def modes_of(spec):
    """Modes from a SPECTRA name, a sequence of Mode, or of (N_cm3, r_g, sigma_g, kappa) tuples."""
    if isinstance(spec, str):
        return SPECTRA[spec]
    if not spec:
        return CT_EXHAUST_MODES
    return tuple(m if isinstance(m, Mode) else Mode(*m) for m in spec)


def kelvin_A(T_C):
    """A = 2 sigma M_w / (rho_w R T) (m)."""
    return 2 * surface_tension(T_C) * M_W / (RHO_L * R_U * (np.asarray(T_C, float) + 273.15))


def s_eq(r, rd, kappa, T_C):
    """Equilibrium saturation ratio over a solution drop of wet radius r on dry radius rd."""
    r3, d3 = r ** 3, rd ** 3
    aw = (r3 - d3) / np.maximum(r3 - d3 * (1 - kappa), 1e-300)
    return aw * np.exp(kelvin_A(T_C) / r)


def critical_approx(rd, kappa, T_C):
    """(r_c, s_c) by the kappa > 0.2 approximation (P&K 2007 eq. 10): s_c as supersaturation."""
    A = kelvin_A(T_C)
    s_c = np.exp(np.sqrt(4 * A ** 3 / (27 * kappa * rd ** 3))) - 1
    r_c = np.sqrt(3 * kappa * rd ** 3 / A)
    return r_c, s_c


def critical_exact(rd, kappa, T_C, n=200):
    """(r_c, s_c): maximum of the full kappa-Koehler curve (golden-section in ln r)."""
    rd = np.asarray(rd, float)
    lo = np.log(rd * 1.0001)
    hi = np.log(np.maximum(rd * 1e3, 1e-4))
    g = (np.sqrt(5) - 1) / 2
    a, b = lo, hi
    for _ in range(n):
        c = b - g * (b - a)
        d = a + g * (b - a)
        fc = s_eq(np.exp(c), rd, kappa, T_C)
        fd = s_eq(np.exp(d), rd, kappa, T_C)
        a = np.where(fc > fd, a, c)
        b = np.where(fc > fd, d, b)
    r = np.exp(0.5 * (a + b))
    return r, s_eq(r, rd, kappa, T_C) - 1


def rd_crit(s, kappa, T_C):
    """Dry radius that activates at supersaturation s (approximate inverse)."""
    A = kelvin_A(T_C)
    s = np.maximum(s, 1e-12)
    return (4 * A ** 3 / (27 * kappa * np.log1p(s) ** 2)) ** (1 / 3)


def activated(modes, s, T_C):
    """(N, V, KV): per unit inlet N_cm3 * 1e6 (i.e. per m^3 at the inlet state), the number, dry volume and
    kappa-weighted dry volume of the CCN whose critical supersaturation is below s."""
    s = np.asarray(s, float)
    N = np.zeros_like(s)
    V = np.zeros_like(s)
    KV = np.zeros_like(s)
    for m in modes:
        ls = np.log(m.sigma_g)
        x = np.log(rd_crit(s, m.kappa, T_C) / m.r_g) / (np.sqrt(2) * ls)
        n = 0.5 * erfc(x)
        v = 0.5 * erfc(x - 3 * ls / np.sqrt(2)) * (4 / 3 * np.pi * m.r_g ** 3 * np.exp(4.5 * ls ** 2))
        on = s > 0
        N = N + np.where(on, m.N_cm3 * 1e6 * n, 0.0)
        V = V + np.where(on, m.N_cm3 * 1e6 * v, 0.0)
        KV = KV + np.where(on, m.N_cm3 * 1e6 * v * m.kappa, 0.0)
    return N, V, KV


def total_number(modes):
    return sum(m.N_cm3 for m in modes) * 1e6


def kinetic_factors(r, T_C, alpha_c=1.0, D=None, K=K_G, rho_a=1.15):
    """(D', K'): vapour diffusivity and air conductivity with the gas-kinetic corrections near a drop of radius r
    (Pruppacher & Klett 13.14, 13.20)."""
    TK = np.asarray(T_C, float) + 273.15
    D = vapor_diffusivity(T_C) if D is None else D
    Dp = D / (r / (r + DELTA_V) + D / (r * alpha_c) * np.sqrt(2 * np.pi * M_W / (R_U * TK)))
    Kp = K / (r / (r + DELTA_T) + K / (r * ALPHA_T * rho_a * CP_A) * np.sqrt(2 * np.pi * M_A / (R_U * TK)))
    return Dp, Kp


def growth_G(r, T_C, alpha_c=1.0, D=None, K=K_G, rho_a=1.15):
    """4 pi r / (F_d + F_k) (kg/s per unit of S - S_eq): Maxwell-Mason with kinetic corrections."""
    TK = np.asarray(T_C, float) + 273.15
    Dp, Kp = kinetic_factors(r, T_C, alpha_c, D, K, rho_a)
    L = latent(T_C)
    Fd = R_V * TK / (Dp * p_sat(T_C))
    Fk = (L / (R_V * TK) - 1) * L / (Kp * TK)
    return 4 * np.pi * r / (Fd + Fk)


def fog_exchange(r, rd, kappa, T_C, alpha_c=1.0, D=None, rho_a=1.15):
    """Per drop, for spray_cfd's implicit vapour-liquid exchange md = ge (w - ws_eff): (ge, ws_eff, wsT) with
    ws_eff = S_eq w_sat(T), w_sat the code's saturation humidity, and wsT = d ws_eff / dT (gas)."""
    Seq = s_eq(r, rd, kappa, T_C)
    ws = w_sat(T_C)
    ge = growth_G(r, T_C, alpha_c, D, K_G, rho_a) / np.maximum(ws, 1e-12)
    wsT = Seq * dp_sat_dT(T_C) * 0.622 * P_ATM / (P_ATM - p_sat(T_C)) ** 2
    return ge, Seq * ws, wsT


def mixing_line_peak(T1, w1, T2, w2, n=41):
    """Highest saturation ratio on the straight mixing line between (T1, w1) and (T2, w2) (enthalpy ~ linear
    in T): the state a diffusive boundary layer between them passes through with Le = 1 (quasi-steady
    diffusion around a sphere has the same 1/r shape for heat and vapour)."""
    f = np.linspace(0.0, 1.0, n).reshape((n,) + (1,) * np.ndim(T1))
    T = f * T1 + (1 - f) * T2
    w = f * w1 + (1 - f) * w2
    return (w / w_sat(T)).max(axis=0)


# ------------------------------------------------------------------ adiabatic parcel model
def _eq_radius(rd, kappa, S, T_C):
    """Wet radius in equilibrium at S < 1 (or below s_c), by bisection on the stable branch."""
    rc, _ = critical_exact(rd, kappa, T_C, n=80)
    lo, hi = rd * 1.000001, rc
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        up = s_eq(mid, rd, kappa, T_C) < S
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    return np.sqrt(lo * hi)


def parcel_bins(modes, n_per_mode=200, lo_sig=5.0, hi_sig=5.0):
    """Dry radii, kappa and number (per m^3 at start) of a sectional discretization of the modes."""
    rd, kap, nn = [], [], []
    for m in modes:
        ls = np.log(m.sigma_g)
        edges = np.linspace(np.log(m.r_g) - lo_sig * ls, np.log(m.r_g) + hi_sig * ls, n_per_mode + 1)
        cdf = 0.5 * erfc(-(edges - np.log(m.r_g)) / (np.sqrt(2) * ls))
        rd.append(np.exp(0.5 * (edges[1:] + edges[:-1])))
        kap.append(np.full(n_per_mode, m.kappa))
        nn.append(m.N_cm3 * 1e6 * np.diff(cdf))
    return np.concatenate(rd), np.concatenate(kap), np.concatenate(nn)


def adiabatic_parcel(modes, V, T0_K, p0_Pa, S0=0.0, t_end=None, z_end=None, alpha_c=1.0, n_per_mode=200,
                     const=None, rtol=1e-7, atol_r=1e-12):
    """Rising adiabatic parcel with a sectional (moving-bin) aerosol: returns dict with S_max (supersaturation),
    the number fraction activated (wet radius above its own critical radius after the S peak, and with
    s_c < S_max), time series. S0 is the initial supersaturation (e.g. -0.02 for RH 98 %).

    const overrides physical constants (keys: D, K, L, cp, rho_w, sigma) to match a benchmark's choices;
    by default the temperature-dependent values of stonelab.spray_tower are used."""
    from scipy.integrate import solve_ivp
    const = const or {}
    rd, kap, nn = parcel_bins(modes, n_per_mode)
    T0C = T0_K - 273.15
    rho0 = p0_Pa / (R_D * T0_K)
    Nkg = nn / rho0                                       # per kg air (conserved in the parcel)
    rho_w = const.get("rho_w", RHO_L)
    cp = const.get("cp", 1004.0)

    def ps(TC):
        return p_sat(TC)

    pv0 = (1 + S0) * ps(T0C)
    wv0 = 0.622 * pv0 / (p0_Pa - pv0)
    r0 = _eq_radius(rd, kap, min(1 + S0, 0.9999), T0C)
    wc0 = float((Nkg * 4 / 3 * np.pi * rho_w * (r0 ** 3 - rd ** 3)).sum())
    if t_end is None:
        t_end = (z_end if z_end is not None else 100.0) / V
    n = len(rd)

    def Avar(TC):
        sig = const.get("sigma", None)
        if sig is None:
            return kelvin_A(TC) * RHO_L / rho_w
        return 2 * sig * M_W / (rho_w * R_U * (TC + 273.15))

    def rhs(t, y):
        z, p, T, wv = y[:4]
        r = np.maximum(y[4:], rd * 1.0000001)
        TC = T - 273.15
        pv = p * wv / (0.622 + wv)
        S = pv / ps(TC) - 1
        D = const.get("D", float(vapor_diffusivity(TC)) * P_ATM / p)
        K = const.get("K", K_G)
        L = const.get("L", float(latent(TC)))
        rho_a = p / (R_D * T)
        Dp = D / (r / (r + DELTA_V) + D / (r * alpha_c) * np.sqrt(2 * np.pi * M_W / (R_U * T)))
        Kp = K / (r / (r + DELTA_T) + K / (r * ALPHA_T * rho_a * cp) * np.sqrt(2 * np.pi * M_A / (R_U * T)))
        Fd = rho_w * R_V * T / (Dp * ps(TC))
        Fk = (L / (R_V * T) - 1) * L * rho_w / (Kp * T)
        r3, d3 = r ** 3, rd ** 3
        Seq = (r3 - d3) / (r3 - d3 * (1 - kap)) * np.exp(Avar(TC) / r)
        drdt = (S + 1 - Seq) / (r * (Fd + Fk))
        dwc = float((Nkg * 4 * np.pi * rho_w * r ** 2 * drdt).sum())
        Tv = T * (1 + 0.61 * wv)
        dp = -G * p * V / (R_D * Tv)
        dT = -G * V / cp + L / cp * dwc
        return np.concatenate([[V, dp, dT, -dwc], drdt])

    y0 = np.concatenate([[0.0, p0_Pa, T0_K, wv0], r0])
    sol = solve_ivp(rhs, (0, t_end), y0, method="LSODA", rtol=rtol,
                    atol=np.concatenate([[1e-3, 1e-2, 1e-6, 1e-10], np.full(n, atol_r)]), max_step=max(t_end / 400, 1e-3),
                    dense_output=False)
    p, T, wv = sol.y[1], sol.y[2], sol.y[3]
    S = p * wv / (0.622 + wv) / p_sat(T - 273.15) - 1
    k = int(np.argmax(S))
    Smax = float(S[k])
    Tk = float(T[k] - 273.15)
    rc, sc = critical_exact(rd, kap, Tk)
    r_end = sol.y[4:, -1]
    act_sc = nn[sc < Smax].sum() / nn.sum()
    act_rc = nn[r_end > rc].sum() / nn.sum()
    act_rc_k = nn[sol.y[4:, k] > rc].sum() / nn.sum()
    return dict(S_max=Smax, frac_sc=float(act_sc), frac_rc=float(act_rc), frac_rc_at_smax=float(act_rc_k),
                N_act_sc=float(nn[sc < Smax].sum()),
                t=sol.t, S=S, T=T, z=sol.y[0], wc0=wc0, success=bool(sol.success))
