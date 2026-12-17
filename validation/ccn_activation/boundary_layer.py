"""Can CCN activate in the diffusive boundary layer of a cold spray drop? (subgrid argument for spray_cfd's
fog_subgrid option; imported by run.py)

Quasi-steady diffusion around a sphere gives the same 1/r profile for heat and vapour, so the gas around a cold drop
passes through the straight mixing line between the far gas state and the drop's (saturated) surface state:
f = a / r, T = f T_d + (1 - f) T_g, w = f w_s(T_d) + (1 - f) w_g. Both end states saturated and w_s convex: every point
of it is supersaturated (S_peak ~ 1.09 for 35 C air and a 20 C drop). A CCN carried past the drop at impact parameter b
and relative speed v sees S(t) along r(t) = sqrt(b^2 + (v t)^2); its wet radius follows the kinetic (Maxwell-Mason +
Fuchs) growth law with kappa-Koehler equilibrium. Convection thins the boundary layer below a/r (Re > 1), so the
pure-diffusion profile OVERSTATES the exposure: the estimate is an upper bound.
"""
import numpy as np
from scipy.integrate import solve_ivp

from stonelab import ccn
from stonelab.spray_tower import RHO_L, w_sat


def pass_growth(rd, kappa, a, v, b, T_g, T_d, w_g=None, alpha_c=1.0):
    """Wet radius of a CCN (dry radius rd) after one pass at impact parameter b (>= a) past a drop of radius a,
    starting in equilibrium with the far gas (S = 1 when w_g is saturated). Returns (r_end, r_c, S_peak_seen)."""
    w_g = float(w_sat(T_g)) if w_g is None else w_g
    w_d = float(w_sat(T_d))
    r0 = float(ccn._eq_radius(np.array([rd]), np.array([kappa]), min(w_g / float(w_sat(T_g)), 0.99999), T_g)[0])
    rc, sc = ccn.critical_exact(np.array([rd]), kappa, T_g)
    L = 30 * max(b, a)
    t_end = 2 * L / v

    def state(t):
        r = np.sqrt(b ** 2 + (v * (t - t_end / 2)) ** 2)
        f = np.clip(a / r, 0.0, 1.0)
        T = f * T_d + (1 - f) * T_g
        return T, (f * w_d + (1 - f) * w_g) / float(w_sat(T))

    def rhs(t, y):
        r = max(y[0], rd * 1.0001)
        T, S = state(t)
        G4 = ccn.growth_G(r, T, alpha_c)
        return [G4 * (S - ccn.s_eq(r, rd, kappa, T)) / (4 * np.pi * RHO_L * r ** 2)]

    sol = solve_ivp(rhs, (0, t_end), [r0], method="LSODA", rtol=1e-6, atol=1e-13, max_step=t_end / 2000)
    S_seen = max(state(t)[1] for t in np.linspace(0, t_end, 401))
    return float(sol.y[0, -1]), float(rc[0]), float(S_seen)


def exposure_table(T_g=35.0, T_d=20.0, kappa=0.3, drops=((30e-6, 0.25), (50e-6, 0.6), (100e-6, 1.5)),
                   rds=(10e-9, 20e-9, 50e-9, 100e-9), b_over_a=1.2):
    """Per drop size (radius, relative speed ~ terminal velocity) and CCN dry radius: growth in one pass, as the ratio
    of the wet radius reached to the critical radius, and the time the peak lasts."""
    rows = []
    for a, v in drops:
        for rd in rds:
            r_end, rc, S_seen = pass_growth(rd, kappa, a, v, b_over_a * a, T_g, T_d)
            r0 = float(ccn._eq_radius(np.array([rd]), np.array([kappa]), 0.99999, T_g)[0])
            rows.append(dict(a_um=a * 1e6, v_m_s=v, rd_nm=rd * 1e9, r0_um=r0 * 1e6, r_end_um=r_end * 1e6, rc_um=rc * 1e6,
                             frac_of_rc=r_end / rc, S_peak=S_seen, t_pass_ms=2 * b_over_a * a / v * 1e3,
                             activated=bool(r_end >= rc)))
    return rows


if __name__ == "__main__":
    for r in exposure_table():
        print(r)
