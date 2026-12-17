"""spray_cfd drop_model="as_conduction": Abramzon-Sirignano film with Stefan
flow and finite liquid conductivity (spray_tower.film_as / conduction_lag).

Validated against: the exact slowest conduction mode of a sphere with a
convective surface, a fine radial finite-volume conduction drop with the same
nonlinear (wet-bulb) surface condition, the dilute (Ranz) limit, numpy/Rust
parity, and closure of a full two-way coupled solve."""
import numpy as np
import pytest
from scipy.optimize import brentq

from stonelab.spray_cfd import CFDConfig, SprayCFD
from stonelab.spray_tower import (CP_L, CP_V, K_G, L0, R_V, RHO_L, Inlet, Injector, conduction_lag, dp_sat_dT,
                                  drop_rates, film_as, k_liquid, latent, rho_dry, transfer_numbers,
                                  vapor_diffusivity, w_sat, wet_bulb)

R = 0.1


def _inlet(U, lwc=1e-3):
    return Inlet(U=U, T_C=35.0, RH=1.0, lwc_kg_m3=lwc, mist_mmd=10e-6, mist_gsd=1.5)


@pytest.mark.parametrize("Bi", [0.05, 0.4, 1.0, 3.0, 20.0, 300.0])
def test_conduction_lag_is_the_spheres_slowest_mode(Bi):
    lam = brentq(lambda l: 1 - l / np.tan(l) - Bi, 1e-9, np.pi - 1e-12)
    assert abs((1 + conduction_lag(Bi)) / (3 * Bi / lam ** 2) - 1) < 2e-4


def test_film_model_reduces_to_ranz_without_a_drive_and_raises_condensation():
    a, T = 100e-6, 20.0
    rg = rho_dry(T, w_sat(T))
    nu0, sh0 = transfer_numbers(a, 1.0, rg)
    nu, sh, chi = film_as(a, 0.0, 1.0, rg, T, T, w_sat(T), nu0, sh0)
    Ys = 0.622 * 2339.0 / (101325 - 0.378 * 2339.0)                    # p_sat(20 C) = 2339 Pa
    assert abs(nu / nu0 - 1) < 1e-4 and abs(sh * (1 - Ys) / sh0 - 1) < 2e-3   # the drive in Y carries 1 / (1 - Y_s)
    assert 1.0 <= chi <= 2.72
    # condensation from saturated 35 C air onto a 10 C drop: B_M ~ -0.028; Stefan flow + film thinning raise
    # the mass rate ~2.5% and the surface conduction ~3.5%
    nu, sh, _ = film_as(a, 0.0, 1.0, rg, 10.0, 35.0, w_sat(35.0), nu0, sh0)
    assert 1.015 < sh / sh0 < 1.035 and 1.025 < nu / nu0 < 1.045


def _radial(a, vrel, T0, Tg, w, t_end, n=30, nt=1500):
    """Fine radial finite-volume drop (k_eff = chi k_l) under the A-S surface rates at its own surface T."""
    rg = rho_dry(Tg, w)
    nu0, sh0 = transfer_numbers(a, vrel, rg * (1 + w))
    rf = np.linspace(0, a, n + 1)
    rc = 0.5 * (rf[1:] + rf[:-1])
    V = 4 / 3 * np.pi * (rf[1:] ** 3 - rf[:-1] ** 3)
    Af = 4 * np.pi * rf[1:-1] ** 2
    T, dt, out = np.full(n, T0), t_end / nt, [T0]
    C = RHO_L * CP_L * V / dt
    for _ in range(nt):
        Ts = T[-1] + (T[-1] - T[-2]) * 0.5 * (rf[-1] - rc[-1]) / (rc[-1] - rc[-2])
        nu, sh, chi = film_as(a, 0.0, vrel, rg * (1 + w), Ts, Tg, w, nu0, sh0)
        md, qc = drop_rates(a, 0.0, Ts, Tg, w, rg, nu, sh)
        k = chi * k_liquid(T)
        kf = 2 / (1 / k[1:] + 1 / k[:-1]) * Af / np.diff(rc)
        M = np.diag(C.copy())
        idx = np.arange(n - 1)
        M[idx, idx] += kf
        M[idx + 1, idx + 1] += kf
        M[idx, idx + 1] -= kf
        M[idx + 1, idx] -= kf
        b = C * T
        b[-1] += qc + md * latent(Ts)
        T = np.linalg.solve(M, b)
        out.append(float((T * V).sum() / V.sum()))
    return np.array(out)


def _tracer_thermal(a, vrel, T0, Tg, w, dt, nt, as_model):
    """spray_cfd.trace_reference's drop-temperature update, step for step, in a frozen gas."""
    rg = rho_dry(Tg, w)
    m = RHO_L * 4 / 3 * np.pi * a ** 3
    nu0, sh0 = transfer_numbers(a, vrel, rg * (1 + w))
    Td, Teq, out = T0, T0 - 1, [T0]
    for _ in range(nt):
        nu, sh, chi = film_as(a, 0.0, vrel, rg * (1 + w), Td, Tg, w, nu0, sh0) if as_model else (nu0, sh0, 1.0)
        Teq = wet_bulb(a, 0.0, Tg, w, rg, nu, sh, iters=2, T0=Teq)
        Gd = 2 * np.pi * a * (nu * K_G + latent(Td) * sh * vapor_diffusivity(Tg) * dp_sat_dT(Td) / (R_V * (Td + 273.15)))
        lag = conduction_lag(Gd / (4 * np.pi * a * chi * k_liquid(Td))) if as_model else 0.0
        tau = m * CP_L / Gd * (1 + lag)
        eT = np.exp(-dt / tau)
        Tav = Teq + (Td - Teq) * tau / dt * (1 - eT)
        Ts = (Tav + lag * Teq) / (1 + lag)
        md, qc = drop_rates(a, 0.0, Ts, Tg, w, rg, nu, sh)
        Tx = Ts if as_model else (Tg if md > 0 else Tav)
        Tn = (m * CP_L * Td + (qc + md * (L0 + CP_V * Tx)) * dt) / ((m + md * dt) * CP_L)
        if not min(Td, Teq, Tg) <= Tn <= max(Td, Teq, Tg):
            Tn = Teq + (Td - Teq) * eT
        Td = float(Tn)
        out.append(Td)
    return np.array(out)


@pytest.mark.parametrize("a, vrel", [(150e-6, 1.0), (1000e-6, 6.0)])
def test_two_node_drop_follows_radial_conduction(a, vrel):
    """A 10 C drop heating by condensation in saturated 35 C air, over 3 gas-side thermal times:
    the tracer's update with internal conduction stays within 1.2% (of the total rise) of the radial
    solution (0.4% at 150 um, 1.0% at 1 mm on this 30-node reference, 0.9% on 40); the lumped (Ranz)
    drop is further off, increasingly with size (0.6%, 3%)."""
    Tg, w = 35.0, float(w_sat(35.0))
    rg = rho_dry(Tg, w)
    nu0, sh0 = transfer_numbers(a, vrel, rg * (1 + w))
    Gd = 2 * np.pi * a * (nu0 * K_G + latent(10.0) * sh0 * vapor_diffusivity(Tg) * dp_sat_dT(10.0) / (R_V * 283.15))
    t_end = 3 * RHO_L * 4 / 3 * np.pi * a ** 3 * CP_L / Gd
    ref = _radial(a, vrel, 10.0, Tg, w, t_end)[::30]
    dT = ref[-1] - 10.0
    two = _tracer_thermal(a, vrel, 10.0, Tg, w, t_end / 50, 50, True)
    lump = _tracer_thermal(a, vrel, 10.0, Tg, w, t_end / 50, 50, False)
    e2, el = np.abs(two - ref).max() / dT, np.abs(lump - ref).max() / dT
    assert e2 < 0.012 and e2 < el


def test_compiled_kernel_matches_reference_with_conduction():
    """No dispersion (nu_t = 0): both tracers are deterministic, same physics to round-off."""
    from stonelab.spray_cfd import _spray_kernel
    if _spray_kernel() is None:
        pytest.skip("wasm-compute-kit not importable")
    U = 0.05 / (np.pi * R ** 2)
    for d in (100e-6, 900e-6):
        inj = [Injector(z=1.0, flow_kg_s=1.2 / 60, T_C=9.0, d_mmd=d, gsd=1.5, v0=6)]
        s = SprayCFD(R, 1.4, 2.4, _inlet(U), inj, CFDConfig(n_per_bin=30, drop_model="as_conduction"))
        s.nut = 0 * s.nut
        Er = np.zeros((s.nr + 1, s.nz))
        a = s.trace_reference(np.random.default_rng(1), Er)[0]
        b = s.trace(np.random.default_rng(1), Er)[0]
        for k in ("Sw", "Sh", "Aw", "Bh", "Cap", "CapT", "Fz", "Au", "Bu"):
            assert abs(a[k].sum() - b[k].sum()) <= 1e-10 * abs(a[k].sum()), k


def test_unknown_drop_model_is_rejected():
    U = 0.05 / (np.pi * R ** 2)
    inj = [Injector(z=1.0, flow_kg_s=1 / 60, T_C=9.0, d_mmd=100e-6, v0=6)]
    s = SprayCFD(R, 1.0, 2.0, _inlet(U), inj, CFDConfig(n_per_bin=5, drop_model="ranz_marshal"))
    with pytest.raises(ValueError):
        s.trace(np.random.default_rng(0), np.zeros((s.nr + 1, s.nz)))


def test_cold_spray_with_conduction_closes():
    U = 0.06 / (np.pi * R ** 2)
    inj = [Injector(z=1.0, flow_kg_s=0.8 / 60, T_C=20, d_mmd=60e-6, v0=10)]
    r = SprayCFD(R, 1.0, 2.5, _inlet(U), inj, CFDConfig(n_per_bin=150, outer_iters=25,
                                                         drop_model="as_conduction")).solve()
    assert abs(r.diag["water_residual"]) < 1e-2
    assert abs(r.diag["energy_residual"]) < 2e-3
