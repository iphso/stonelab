"""Corona parameters of moist air: ion mobility and onset field as functions
of temperature, pressure and humidity. Opt-in: nothing in `ehd` calls this.
Feed the results to the existing entry points --

    p = corona_air.corona_parameters(+1, edge_radius, T_C=35, p_Pa=101325, rh=100)
    Conductor(..., emits=True, onset_field=p.onset_field)
    solve_corona(es, p.mobility, +1, D_ion=p.D_ion)

Mobility (cluster ions, both polarities)
----------------------------------------
    mu(T, p, AH) = mu_dry * (N_ref / N) * h(AH),     N = p / (k T)
    h(AH)        = f_inf + (1 - f_inf) * exp(-AH / H_star)

`N_ref/N` is the usual reduced-mobility (K0) scaling with total gas number
density, water vapour included. `h` is the hydration factor: water clusters
onto H3O+ (positive) and O2-/CO3- (negative) cluster ions, adding mass and
cross-section, and the cluster size grows only ~logarithmically with water
concentration, so the reduction saturates rather than growing linearly
(Wolanska et al., Anal. Chem. 95 (2023) 8505: reduced mobility linear in the
mean hydration number, ~0.2 cm^2/Vs per water molecule; drift-tube
measurements in corona-generated air saturate between 30 and 70% RH at room
temperature -- "Influence of humidity and air pressure on the ion mobility
based on drift tube method", 2015).

The shape (f_inf, H_star) and dry values are fitted to Nouri et al., J.
Electrostatics 69 (2011), doi:10.1016/j.elstat.2011.08.011 (single wire
between plates, RH 10-80% at 22 C, both polarities), through StoneLab's own
Kaptsov solver -- not through the Cooperman closed form, which under-predicts
StoneLab's wire-plane current ~2x and so inflates inferred mobilities. Cross
checks: the fitted mean slope over 5-20 g/m^3 is ~1%/(g/m^3), the value
reported from rod-plane I-V curves at sea level ("Effect of the humidity in the
ionic mobility in reduced air-density", Proc. IEEE CEIDP 1998, pp. 508-511:
-1.0%/(g/m^3) positive, -1.1%/(g/m^3) negative); dry values sit inside the
drift-tube range for corona ions (positive 1.11-1.92, negative
1.36-2.56 cm^2/Vs). See `MOBILITY_FIT` for the numbers. Above ~90% RH the
measured apparent mobility is not an ion property (fog, wetted electrodes:
Nouri sees it RISE at 99%, Ait Said et al. 2019 see current collapse); this
model does not try to represent either.

Range of the default fit (why it saturates): the hydration factor h(AH) is an
exponential in absolute humidity fitted at 22 C over AH = 2-16 g/m^3 (RH
10-80%). It is not clamped; it saturates by construction, h -> f_inf within
5% once AH > 3 H_star ~ 36 g/m^3, and it knows nothing about temperature
(cluster size depends on p_H2O AND T) or about the water vapour being a
second, strongly polar drift gas (Blanc's law). Used at 35-80 C and 5-30
mol% water it is an extrapolation far outside its fit range: at 70 C, RH 50
and 90% (99 and 179 g/m^3) get the same mobility. It stays the default
(mobility_model="nouri_fit") so stored results are reproducible.

mobility_model="cluster_blanc" (opt-in; physically grounded to saturation, 20-80 C)
-----------------------------------------------------------------------------
    mu = (N0 / N) * B(x_w) * sum_m A_m(T, p_w) K0_m

  * A_m: equilibrium abundance of the core ion with m waters, from stepwise
    hydration thermochemistry (standard state 1 atm), K_m = exp(-dH/RT + dS/R):
    positive H3O+(H2O)m, m = 1-5 from Stone (as tabulated by Wolanska et al.,
    Anal. Chem. 95 (2023) 8505, Table 1), m = 6, 7 Kebarle, Searles, Zolla,
    Scarborough & Arshadi, JACS 89 (1967) 6393 (NIST WebBook ion clustering
    data); negative O2-(H2O)m, m = 1-4 Arshadi & Kebarle (NIST, as in Wolanska
    Table 1). Further steps: the classical Thomson charged-drop free energy
    (bulk water + surface tension + Born charging), dG_m = -kT ln(p_w/p_sat)
    + d/dm[4 pi r^2 sigma + e^2 (1 - 1/eps_r) / (8 pi eps0 r)], which joins the
    measured steps (Kebarle's 6->7 at 22 C: K p_w = 0.20 at RH 10%; Thomson's
    7->8: 0.11) and stays finite at saturation (no condensation below RH 100%).
    Mean hydration: + 5.1 / 7.8 at 22 C RH 10 / 80%, 4.6 / 8.8 at 70 C RH 7 / 90%.
  * K0_m: reduced mobility of each hydrate in N2 measured by Wolanska et al.
    2023 (m = 1-4, both polarities, 45-105 C, T-independent within their
    fit), carried to larger m by a Mason-Schamp mass/size form
    K0 = A / (sqrt(mu_red) (r_m + c)^2), r_m the liquid-drop radius, fitted to
    those values (m = 1-3 within 3%, rms 2.3% / 1.2%; the low-abundance m = 4 point
    is under-weighted: +4% / +19%). m = 0 is "the dry-air core ion" and carries
    StoneLab's dry mobility (MOBILITY_FIT mu_dry), so the dry limit is the
    existing value exactly; it disappears above ~1 Pa of water.
  * B(x_w) = 1 / (1 - x_w + x_w / r_w): Blanc's law for the air / water-vapour
    mixture, r_w = K0(in H2O) / K0(in N2) = 0.43 / 2.14 = 0.20 for the same
    ion: H3O+(H2O)3 drifting in H2O, zero-field, de Gouw, Krishnamurthy &
    Leone, J. Chem. Phys. 106 (1997) 5937, against the same ion in N2
    (Wolanska). Bracket: Ryzko, Proc. Phys. Soc. 85 (1965) 1283 measured
    positive ions in water vapour vs dry air at high E/p, 0.61 / 2.2 = 0.28
    (pass water_mobility_ratio=0.28). Used for both polarities: for heavy
    cluster ions the drag in a polar gas is the charge-dipole interaction,
    which does not depend on the sign of the charge (no negative-ion datum in
    water vapour was found). This is the term the default fit lacks: at 70 C,
    RH 50 / 90% (x_w = 15 / 28 mol%) it alone lowers the mobility by 38 / 53% (33 / 49%
    relative to RH 7%).
  * N0/N: reduced-mobility scaling with the total gas number density.
  Not fitted to any corona data. Against Nouri's Townsend slopes (22 C, through the
  test's wire-plane Kaptsov solve) it is -2 / +13% (positive, RH 10 / 80%) and
  -12 / +6% (negative): flatter in RH (10 -> 80%: -16 / -15% against the measured
  -27 / -29%) -- Nouri's apparent mobility change is larger than cluster growth plus
  dilution can give at 0.3-2 mol% water. Polarity ratio mu-/mu+ = 1.13 at 18 C
  (Ait Said 2019: 1.23-1.34). Blind on Fu 2022 (70 C, RH 7 -> 50 / 90%, 2-28 mol%
  water): data in validation/fu2022.

Onset
-----
Peek's law (`ehd.peek_onset_field`) at the relative air density of the moist
gas, (p / 101325) (293.15 / T) (converted there to Peek's delta = 1 at 25 C), optionally
times (1 + k_h AH), or the FITTED `onset_humidity="empirical_nouri"` factor
(`corona_onset.onset_humidity_factor`, off by default). The
default k_h = 0: the measured direction of the humidity effect on onset
disagrees between experiments (Nouri 2011: Townsend V0 falls ~25% from 10 to
50% RH; Ait Said 2019, same group, other rig: V0 rises with RH; the HV
literature reports both), so no correction is supported strongly enough to
be a default.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .ehd import E_CHARGE, K_BOLTZMANN, peek_onset_field

T_REF_K = 293.15            # StoneLab's density reference (rel_air_density = 1); Peek's own is 25 C (see ehd)
P_REF = 101325.0
M_WATER = 18.01528e-3   # kg/mol
R_GAS = 8.314462618

# Least-squares fit to Nouri 2011 Townsend slopes C(RH), RH 10-80%, both
# polarities, 16 points, through StoneLab's wire-plane Kaptsov I-V (rms misfit
# 1.9%). 1-sigma: mu_dry +-0.055e-4 / +-0.067e-4, f_inf +-0.06, H_star +-3.6
# g/m^3 (one shared hydration shape: the two polarities' fall-offs agree within
# scatter). Mean slope over 5-20 g/m^3: -1.8%/(g/m^3).
# mu_dry: m^2/Vs at 293.15 K, 101325 Pa, AH = 0.
MOBILITY_FIT = {
    +1: dict(mu_dry=2.24e-4, f_inf=0.52, H_star=11.9),
    -1: dict(mu_dry=2.75e-4, f_inf=0.52, H_star=11.9),
}


def saturation_vapour_pressure(T_C: float) -> float:
    """Pa, over liquid water. Magnus form, Alduchov & Eskridge (1996) constants
    (within 0.4% of Wagner-Pruss from -40 to 50 C)."""
    return 610.94 * np.exp(17.625 * T_C / (T_C + 243.04))


def vapour_pressure(T_C: float, rh: Optional[float] = None, ah: Optional[float] = None) -> float:
    """Water partial pressure (Pa) from relative humidity (%, rh) or absolute humidity (g/m^3, ah)."""
    if (rh is None) == (ah is None):
        raise ValueError("give exactly one of rh (%) or ah (g/m^3)")
    if rh is not None:
        return rh / 100.0 * saturation_vapour_pressure(T_C)
    return ah * 1e-3 * R_GAS * (T_C + 273.15) / M_WATER


def absolute_humidity(T_C: float, rh: float) -> float:
    """g/m^3 of water vapour at temperature T_C and relative humidity rh (%)."""
    return vapour_pressure(T_C, rh=rh) * M_WATER / (R_GAS * (T_C + 273.15)) * 1e3


def relative_air_density(T_C: float, p_Pa: float = P_REF) -> float:
    """StoneLab's relative density: total gas number density relative to 101325 Pa, 20 C
    (`ehd.peek_onset_field` converts it to Peek's delta, which is 1 at 25 C)."""
    return (p_Pa / P_REF) * (T_REF_K / (T_C + 273.15))


def hydration_factor(polarity: int, ah: float) -> float:
    c = MOBILITY_FIT[1 if polarity >= 0 else -1]
    return c["f_inf"] + (1.0 - c["f_inf"]) * np.exp(-ah / c["H_star"])


# ---- cluster_blanc model (see module doc) -------------------------------------------------
# stepwise hydration (-dH kJ/mol, -dS J/(mol K), 1 atm standard state); step j adds the j-th water
CLUSTER_THERMO = {
    +1: [(150.6, 139.0), (93.3, 121.0), (71.1, 118.0), (64.0, 136.0), (54.4, 127.0),   # Stone / Wolanska 2023 Tab. 1
         (49.0, 124.0), (43.1, 110.0)],                                                # Kebarle et al. 1967 (NIST)
    -1: [(77.0, 84.0), (72.0, 105.0), (64.4, 118.0), (54.0, 124.0)],                   # Arshadi & Kebarle (NIST)
}
# measured hydrate mobilities in N2 (Wolanska 2023 Tab. 1; m = 4 flagged low-abundance, weight 0.3 in the fit)
CLUSTER_K0_DATA = {+1: (2.65, 2.22, 2.14, 1.87), -1: (2.54, 2.39, 2.22, 1.77)}
CLUSTER_CORE = {+1: dict(mass=19.02, vol=29.9e-30), -1: dict(mass=32.00, vol=25.0e-30)}   # amu, m^3
V_WATER = 29.9e-30                     # m^3 per molecule, liquid water
# K0_m = A / (sqrt(mu_red [amu]) (r_m [A] + c [A])^2), least-squares fit to CLUSTER_K0_DATA (m = 1-3 rms 2.3% / 1.2%)
CLUSTER_K0_FIT = {+1: dict(A=1384.38, c=9.0086), -1: dict(A=4040.88, c=16.8194)}
WATER_MOBILITY_RATIO = 0.43 / 2.14     # K0(ion in H2O) / K0(ion in N2): de Gouw et al. 1997 / Wolanska 2023
CLUSTER_M_MAX = 40
N_LOSCHMIDT = P_REF / (K_BOLTZMANN * 273.15)
MOBILITY_MODELS = ("nouri_fit", "cluster_blanc")


def _water_surface_tension(T_C: float) -> float:
    """N/m, linear through 72.0 (25 C) and 64.4 mN/m (80 C) (IAPWS)."""
    return 0.0757 - 1.41e-4 * T_C


def _cluster_radius(polarity: int, m) -> np.ndarray:
    c = CLUSTER_CORE[1 if polarity >= 0 else -1]
    return (3.0 * (c["vol"] + np.asarray(m, float) * V_WATER) / (4.0 * np.pi)) ** (1.0 / 3.0)


def cluster_step_lnK(polarity: int, T_C: float, p_w: float, m_max: int = CLUSTER_M_MAX) -> np.ndarray:
    """ln(K_j p_w) for steps j = 1..m_max (core(H2O)_{j-1} + H2O -> core(H2O)_j) at water partial
    pressure p_w (Pa): measured thermochemistry where it exists, Thomson charged drop beyond."""
    pol = 1 if polarity >= 0 else -1
    T = T_C + 273.15
    out = np.empty(m_max)
    th = CLUSTER_THERMO[pol]
    lnp_atm = np.log(max(p_w, 1e-300) / P_REF)
    sig = _water_surface_tension(T_C)
    born = E_CHARGE ** 2 / (8.0 * np.pi * 8.8541878128e-12) * (1.0 - 1.0 / 80.0)

    def G(n):
        r = _cluster_radius(pol, n)
        return 4.0 * np.pi * r ** 2 * sig + born / r

    lnS = np.log(max(p_w, 1e-300) / saturation_vapour_pressure(T_C))
    for j in range(1, m_max + 1):
        if j <= len(th):
            dH, dS = th[j - 1]
            out[j - 1] = dH * 1e3 / (R_GAS * T) - dS / R_GAS + lnp_atm
        else:
            out[j - 1] = lnS - (G(j) - G(j - 1)) / (K_BOLTZMANN * T)
    return out


def cluster_abundances(polarity: int, T_C: float, p_w: float, m_max: int = CLUSTER_M_MAX) -> np.ndarray:
    """Equilibrium fractions A_m, m = 0..m_max, of core(H2O)_m at p_w (Pa), T_C."""
    if p_w <= 0:
        a = np.zeros(m_max + 1)
        a[0] = 1.0
        return a
    l = np.concatenate([[0.0], np.cumsum(cluster_step_lnK(polarity, T_C, p_w, m_max))])
    a = np.exp(l - l.max())
    return a / a.sum()


def cluster_K0(polarity: int, m) -> np.ndarray:
    """Reduced mobility (cm^2/Vs) of core(H2O)_m in N2/air, m >= 1 (Mason-Schamp form fitted to Wolanska)."""
    pol = 1 if polarity >= 0 else -1
    m = np.asarray(m, float)
    M = CLUSTER_CORE[pol]["mass"] + 18.015 * m
    mu = M * 28.96 / (M + 28.96)
    f = CLUSTER_K0_FIT[pol]
    return f["A"] / np.sqrt(mu) / (_cluster_radius(pol, m) * 1e10 + f["c"]) ** 2


def blanc_factor(x_w: float, water_mobility_ratio: float = WATER_MOBILITY_RATIO) -> float:
    """K(mixture) / K(air) by Blanc's law, water mole fraction x_w."""
    return 1.0 / (1.0 - x_w + x_w / water_mobility_ratio)


def _cluster_blanc_mobility(polarity: int, T_C: float, p_Pa: float, p_w: float,
                            water_mobility_ratio: float = WATER_MOBILITY_RATIO) -> float:
    pol = 1 if polarity >= 0 else -1
    A = cluster_abundances(pol, T_C, p_w)
    m = np.arange(len(A))
    K0 = np.empty(len(A))
    K0[0] = MOBILITY_FIT[pol]["mu_dry"] * 1e4 * 273.15 / T_REF_K    # dry-air core ion: StoneLab's dry value
    K0[1:] = cluster_K0(pol, m[1:])
    N = p_Pa / (K_BOLTZMANN * (T_C + 273.15))
    x_w = min(p_w / p_Pa, 1.0)
    return float(A @ K0) * 1e-4 * N_LOSCHMIDT / N * blanc_factor(x_w, water_mobility_ratio)


def mean_hydration(polarity: int, T_C: float, p_w: float) -> float:
    A = cluster_abundances(polarity, T_C, p_w)
    return float(A @ np.arange(len(A)))


def ion_mobility(polarity: int, T_C: float = 20.0, p_Pa: float = P_REF, rh: Optional[float] = None,
                 ah: Optional[float] = None, mobility_model: str = "nouri_fit",
                 water_mobility_ratio: float = WATER_MOBILITY_RATIO) -> float:
    """Effective drift-region mobility (m^2/Vs) of corona ions in moist air.
    Give rh (%) or ah (g/m^3); with neither, dry air.
    mobility_model: "nouri_fit" (default; Nouri 2011 fit at 22 C, saturates above ~30 g/m^3, see
    module doc) or "cluster_blanc" (hydrate equilibrium + Blanc's law, valid to saturation at
    20-80 C; same dry value). water_mobility_ratio is used by "cluster_blanc" only."""
    if rh is None and ah is None:
        ah = 0.0
    elif ah is None:
        ah = absolute_humidity(T_C, rh)
    if mobility_model == "cluster_blanc":
        return _cluster_blanc_mobility(polarity, T_C, p_Pa, vapour_pressure(T_C, ah=ah), water_mobility_ratio)
    if mobility_model != "nouri_fit":
        raise ValueError(f"unknown mobility_model {mobility_model!r}; use one of {MOBILITY_MODELS}")
    c = MOBILITY_FIT[1 if polarity >= 0 else -1]
    return c["mu_dry"] / relative_air_density(T_C, p_Pa) * hydration_factor(polarity, ah)


def onset_field(curvature_radius: float, T_C: float = 20.0, p_Pa: float = P_REF, rh: Optional[float] = None,
                ah: Optional[float] = None, humidity_coeff: float = 0.0, onset_model: str = "peek",
                polarity: int = +1, onset_humidity: Optional[str] = None) -> float:
    """Peek onset field (V/m) at the moist gas's relative density, times
    (1 + humidity_coeff * AH[g/m^3]). humidity_coeff defaults to 0 (see module doc).
    onset_model="ionization": the ionization-integral criterion of
    `stonelab.corona_onset` for a smooth cylinder of this radius (polarity-dependent; gas
    density from T and p with the water vapour included, humidity_coeff ignored).
    onset_humidity="empirical_nouri": times the FITTED empirical factor
    `corona_onset.onset_humidity_factor(RH)` (fitted to Nouri 2011 V0 only; off by default)."""
    if (humidity_coeff or onset_model != "peek" or onset_humidity not in (None, "none")) and ah is None:
        ah = 0.0 if rh is None else absolute_humidity(T_C, rh)
    f_h = 1.0
    if onset_humidity not in (None, "none"):
        from . import corona_onset
        f_h = corona_onset.onset_humidity_factor(relative_humidity(T_C, ah), onset_humidity)
    if onset_model == "ionization":
        from . import corona_onset
        return f_h * corona_onset.cylinder_onset_field(curvature_radius,
                                                       corona_onset.GasState.from_TP(T_C, p_Pa, ah), polarity)
    if onset_model != "peek":
        raise ValueError(f"unknown onset_model {onset_model!r}")
    E = peek_onset_field(curvature_radius, relative_air_density(T_C, p_Pa))
    return f_h * E * (1.0 + humidity_coeff * (ah or 0.0))


def relative_humidity(T_C: float, ah: float) -> float:
    """% from absolute humidity (g/m^3) at T_C."""
    return 100.0 * vapour_pressure(T_C, ah=ah) / saturation_vapour_pressure(T_C)


@dataclass
class CoronaAirParameters:
    mobility: float            # m^2/Vs
    onset_field: float         # V/m
    D_ion: float               # m^2/s, Einstein relation at the gas temperature
    rel_air_density: float
    abs_humidity: float        # g/m^3
    vapour_pressure: float     # Pa


def corona_parameters(polarity: int, curvature_radius: float, T_C: float = 20.0, p_Pa: float = P_REF,
                      rh: Optional[float] = None, ah: Optional[float] = None,
                      humidity_coeff: float = 0.0, onset_model: str = "peek",
                      mobility_model: str = "nouri_fit", onset_humidity: Optional[str] = None) -> CoronaAirParameters:
    """Everything `solve_corona` and a `Conductor` need for one gas state.
    mobility_model: see `ion_mobility`; onset_humidity: see `onset_field` (both default to the
    existing behaviour)."""
    if rh is None and ah is None:
        ah = 0.0
    e = vapour_pressure(T_C, rh=rh, ah=ah if rh is None else None)
    AH = e * M_WATER / (R_GAS * (T_C + 273.15)) * 1e3
    mu = ion_mobility(polarity, T_C, p_Pa, ah=AH, mobility_model=mobility_model)
    return CoronaAirParameters(mobility=mu,
                               onset_field=onset_field(curvature_radius, T_C, p_Pa, ah=AH,
                                                       humidity_coeff=humidity_coeff, onset_model=onset_model,
                                                       polarity=polarity, onset_humidity=onset_humidity),
                               D_ion=mu * K_BOLTZMANN * (T_C + 273.15) / E_CHARGE,
                               rel_air_density=relative_air_density(T_C, p_Pa), abs_humidity=AH,
                               vapour_pressure=e)
