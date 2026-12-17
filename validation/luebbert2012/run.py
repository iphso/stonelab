"""Blind StoneLab predictions of corona space-charge quenching against
Luebbert (2012), "Zur Charakterisierung des gequenchten Zustandes im
Elektroabscheider", BTU Cottbus (data.json, built by extract_data.py).

Nothing here tunes a StoneLab constant. Library code is untouched; the wire-tube
geometry is represented EXACTLY (no disc approximation): a rod conductor on the
axis of a grounded tube, `Conductor(rod_sdf(r_wire), emits=True)`, on a z-periodic
unit cell -- a uniform wire is its own periodic cell. Two coupled corona-aerosol
representations, both from library pieces:

  wm     wellmixed.py: ideally cross-mixed aerosol in the time domain (the state
         Luebbert's batch ESP realises, his Fig. 8.7-2): ehd.solve_corona with the
         particle space charge and charging ion sink, ehd_particles.charging_rate
         per size class with the paraffin permittivity (2.1), Stokes-Cunningham
         drift to the wall. Continuous ESP: plug flow, t = z / U (as Luebbert).
  march  ehd_particles.march_section (Lagrangian parcels, turbulent pipe-flow
         dispersion, two-way corona coupling) with the high-fidelity coupling
         settings (crn=True, crn_coupling="ramp", adaptive_iters=16,
         conservative_flow=True; inertia is irrelevant for 0.1-0.6 um drops) on a
         duck-typed WireSection whose build() returns the rod unit cell. The batch
         ESP is mapped to a plug-flow tube at its 4.7 m/s loop velocity
         (t = z / U). LIMITATION: the compiled particle kernel hard-codes
         eps_r = 80 (water) for field charging: paraffin (2.1) has a 1.9x smaller
         Pauthenier saturation charge. The wm sensitivity runs eps_r = 80 to size it.

Input variants (none fitted to aerosol-laden data):
  blind  Peek onset for the real wire radius, corona_air positive-ion mobility at
         20 C / 50 % RH (the thesis reports no gas state).
  meas   the thesis's clean-gas characterisation as inputs: batch U_on = 8.0 kV,
         Z_i = 1.55e-4 m^2/Vs (Sec. 8.7.1); continuous U_on = 7.4 kV, Z_i = 1.55e-4,
         L = 0.86 m (Sec. 8.8). The surface onset field is set so the space-charge-
         free wire field reaches it at U_on.
  shield continuous ESP only: the stated (7.4 kV, 1.55e-4, 0.86 m) do NOT reproduce
         the plotted clean current through Eq. 5.1-16 (they give 2.4x it); an
         emitting length of 0.362 m does (rms 3.5 %, extract check in run.py). This
         variant uses L = 0.362 m and an active residence time 0.362/0.6 s.

    WCK_THREADS=4 python3 run.py            # all jobs (parallel processes), then report
    WCK_THREADS=4 python3 run.py --report   # rebuild results.json/.md from cache/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))
CACHE = HERE / "cache"
DATA = json.loads((HERE / "data.json").read_text())

from stonelab import corona_air  # noqa: E402
from stonelab.ehd import (E_CHARGE, EPS0, AxiElectrostatics, AxiGrid, Conductor, coaxial_kaptsov,  # noqa: E402
                          graded_faces, peek_onset_field, rod_sdf, solve_corona)

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
BATCH = dict(R=0.10, r0=0.1e-3, U_on=8.0e3, mu=1.55e-4, N=1.1e14, U_gas=4.7)
CONT = dict(R=0.05, r0=0.5e-3, U_on=7.4e3, mu=1.55e-4, N=2.85e14, U_gas=0.6, L=0.86, L_shield=0.362)
MU_BLIND = corona_air.ion_mobility(+1, T_C=20.0, rh=50.0)
COAG_K0 = 9.5e12 / 1.1e14 ** 2      # m^3/s: Luebbert's uncharged coagulation rate at t=0 (Fig 8.7-9 caption)
BATCH_U = [14, 16, 19, 22, 25, 28]
BATCH_TEND = {14: 70.0, 16: 40.0, 19: 24.0, 22: 19.0, 25: 15.0, 28: 11.5}
CONT_U = [11.5, 12.5, 13.5, 14.5, 15.5, 16.5, 17.5, 18.5, 19.5, 20.5, 21.0]


def size_classes(dist, K=8, cmd_scale=1.0, gsd=None, N=1.0):
    """Rebin the measured SMPS distribution (64 ch/decade) into K log-equal
    classes; optionally shift (cmd_scale) or re-spread it to a given GSD."""
    dp = np.array(dist["dp_nm"]) * 1e-9
    f = np.array(dist["pct_per_class"], float)
    f = f / f.sum()
    lnd = np.log(dp)
    mu = float(np.sum(f * lnd))
    if gsd is not None:
        s0 = float(np.sqrt(np.sum(f * (lnd - mu) ** 2)))
        lnd = mu + (lnd - mu) * np.log(gsd) / s0
    lnd = lnd + np.log(cmd_scale)
    edges = np.linspace(lnd.min(), lnd.max(), K + 1)
    idx = np.clip(np.searchsorted(edges, lnd, side="right") - 1, 0, K - 1)
    w = np.bincount(idx, weights=f, minlength=K)
    m = np.bincount(idx, weights=f * lnd, minlength=K)
    keep = w > 0
    d = np.exp(m[keep] / w[keep])
    return d, N * w[keep] / w[keep].sum()


DIST_BATCH = DATA["aerosol"]["batch_ideal_mixing_series"]["distribution_fig_8_7_5"]
DIST_CONT = DATA["aerosol"]["continuous_esp_series"]["distribution_fig_8_8_2"]


def onset_field(geom, variant):
    if variant == "blind":
        return peek_onset_field(geom["r0"])
    return geom["U_on"] / (geom["r0"] * np.log(geom["R"] / geom["r0"]))


def mobility(variant):
    return MU_BLIND if variant == "blind" else BATCH["mu"]


@dataclass
class WireSection:
    """march_section's section interface (R, mobility, n_periods, build) for a
    wire on the axis of a tube: the periodic cell is a length of uniform wire."""
    R: float
    r0: float
    length: float
    n_periods: int
    voltage: float
    mobility: float
    onset_field: float
    h_coarse: float = None
    fine_div: float = 10
    growth: float = 1.1

    def build(self):
        rf = graded_faces(0.0, self.R, [self.r0], self.r0 / self.fine_div, self.h_coarse or self.R / 50,
                          growth=self.growth)
        Lp = self.length / self.n_periods
        g = AxiGrid(rf, np.array([0.0, Lp / 2, Lp]), periodic_z=True)
        w = Conductor("wire", rod_sdf(self.r0), potential=self.voltage, emits=True, onset_field=self.onset_field)
        return g, AxiElectrostatics(g, [w])


def clean_current_per_m(geom, U, E_on, mu, Lz=0.02):
    from wellmixed import wire_tube
    g, es = wire_tube(geom["R"], geom["r0"], U, E_on, Lz)
    s = solve_corona(es, mu, +1)
    return abs(s.current_wall) / Lz, bool(s.converged)


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------

def job_clean_batch(variant):
    E_on, mu = onset_field(BATCH, variant), mobility(variant)
    Um = DATA["fig_8_7_1_clean_VI_batch"]["U_kV"]
    U = [u for u in Um[::2] if u >= 8.15]
    i = [clean_current_per_m(BATCH, u * 1e3, E_on, mu)[0] * 1e6 for u in U]
    exact = [coaxial_kaptsov(u * 1e3, BATCH["r0"], BATCH["R"], E_on, mu)[0] * 1e6 for u in U]
    return dict(U_kV=U, i_uA_m=i, kaptsov_exact_uA_m=exact,
                U_on_model_kV=E_on * BATCH["r0"] * np.log(BATCH["R"] / BATCH["r0"]) / 1e3, mobility=mu)


def job_clean_cont(variant):
    E_on, mu = onset_field(CONT, variant), mobility(variant)
    L = CONT["L_shield"] if variant == "shield" else CONT["L"]
    U = DATA["fig_8_8_3_continuous_VI"]["clean_measured"]["U_kV"]
    I = [clean_current_per_m(CONT, u * 1e3, E_on, mu, Lz=0.01)[0] * L * 1e6 for u in U]
    return dict(U_kV=U, I_uA=I, L_m=L, mobility=mu,
                U_on_model_kV=E_on * CONT["r0"] * np.log(CONT["R"] / CONT["r0"]) / 1e3)


def job_quench_rho(variant):
    """Uniform particle space charge that holds the wire at onset (corona off),
    and the one that leaves 5 % of the clean current (no ion sink)."""
    from wellmixed import wire_tube
    E_on, mu = onset_field(BATCH, variant), mobility(variant)
    out = dict(U_kV=[], rho_off_uC_m3=[], rho_5pct_uC_m3=[])
    for U in np.arange(8.5, 20.01, 0.5):
        g, es = wire_tube(BATCH["R"], BATCH["r0"], U * 1e3, E_on)
        gas = ~es.solid
        L = es.links
        def ratio(rho):
            _, Ec, _ = es.link_fields(es.solve(np.where(gas, rho, 0.0)))
            return float(np.max(Ec / E_on))
        if ratio(0.0) <= 1.0:
            continue
        lo, hi = 0.0, 1e-3
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if ratio(mid) > 1.0 else (lo, mid)
        I0 = abs(solve_corona(es, mu, +1).current_wall)
        lo5, hi5, prev = 0.0, hi, None
        for _ in range(18):
            mid = 0.5 * (lo5 + hi5)
            s = solve_corona(es, mu, +1, rho_particles=np.where(gas, mid, 0.0), initial=prev)
            if abs(s.current_wall) > 0.05 * I0:
                lo5, prev = mid, s
            else:
                hi5 = mid
        out["U_kV"].append(float(U))
        out["rho_off_uC_m3"].append(0.5 * (lo + hi) * 1e6)
        out["rho_5pct_uC_m3"].append(0.5 * (lo5 + hi5) * 1e6)
    return out


def _wm(geom, variant, U_kV, t_end, dist, eps_r=2.1, K=8, cmd_scale=1.0, gsd=None, N_scale=1.0, mu=None,
        coag=0.0, fine_div=10, h_coarse=None, dt_max=0.1, record=0.1):
    from wellmixed import WellMixedESP
    d, N = size_classes(dist, K=K, cmd_scale=cmd_scale, gsd=gsd, N=geom["N"] * N_scale)
    m = WellMixedESP(geom["R"], geom["r0"], U_kV * 1e3, onset_field(geom, variant), mu or mobility(variant), d, N,
                     eps_r=eps_r, coag_K0=coag, fine_div=fine_div, h_coarse=h_coarse)
    i0 = abs(m.clean.current_wall) / m.Lz * 1e6
    if i0 == 0:
        return dict(i_clean_uA_m=0.0, series=[dict(t_s=0.0, i_wall_uA_m=0.0, rho_p_uC_m3=0.0)], t_end=t_end)
    t = time.time()
    ser = m.run(t_end, dt_max=dt_max, record_every=record)
    return dict(i_clean_uA_m=i0, series=ser, wall_s=time.time() - t, d_nm=list(d * 1e9), N=list(N))


def job_batch_wm(variant, U, **kw):
    return _wm(BATCH, variant, U, BATCH_TEND[U], DIST_BATCH, **kw)


def job_cont_wm(variant, U, **kw):
    L = CONT["L_shield"] if variant == "shield" else CONT["L"]
    v = "meas" if variant == "shield" else variant
    r = _wm(CONT, v, U, L / CONT["U_gas"], DIST_CONT, record=0.01, dt_max=0.02, **kw)
    s = r["series"]
    t = np.array([x["t_s"] for x in s])
    i = np.array([x["i_wall_uA_m"] for x in s])
    r["I_section_uA"] = float(np.trapezoid(i, t) / max(t[-1], 1e-300) * L) if len(t) > 1 else 0.0
    r["I_clean_uA"] = r["i_clean_uA_m"] * L
    r["L_m"] = L
    return r


def _march(geom, variant, U_kV, length, n_periods, dist, U_gas, n_per_class=400, K=6, seed=0):
    from stonelab.ehd_particles import march_section
    d, N = size_classes(dist, K=K, N=geom["N"])
    sec = WireSection(geom["R"], geom["r0"], length, n_periods, U_kV * 1e3, mobility(variant),
                      onset_field(geom, variant))
    t = time.time()
    r = march_section(sec, +1, U_gas, d / 2, N, n_per_class=n_per_class, seed=seed, adaptive_iters=16, crn=True,
                      crn_coupling="ramp", conservative_flow=True)
    Q = U_gas * np.pi * geom["R"] ** 2
    nf = N * Q
    I_out = float(np.sum(r.escaped_frac * nf * r.exit_charge))          # charge carried out by the aerosol, A
    emitted = [abs(p["emitted"]) for p in r.periods]
    return dict(I_clean_period_A=abs(r.current_no_mist), current_wall_A=[abs(c) for c in r.current_per_period],
                emitted_A=emitted, I_out_A=I_out, collected_frac=list(r.collected_frac), d_nm=list(d * 1e9),
                exit_charge_e=list(np.asarray(r.exit_charge) / E_CHARGE), period_m=length / n_periods,
                converged=[bool(p["converged"]) for p in r.periods], wall_s=time.time() - t)


def job_batch_march(U):
    T = BATCH_TEND[U]
    n = int(round(T / 0.5))
    return _march(BATCH, "meas", U, BATCH["U_gas"] * 0.5 * n, n, DIST_BATCH, BATCH["U_gas"], n_per_class=300)


def job_cont_march(variant, U):
    L = CONT["L_shield"] if variant == "shield" else CONT["L"]
    v = "meas" if variant == "shield" else variant
    n = 8 if variant != "shield" else 4
    r = _march(CONT, v, U, L, n, DIST_CONT, CONT["U_gas"])
    # wall-side current bounds: ion current reaching the wall (deposited particle charge left out) and the
    # emitted current (all of the particle charge assumed deposited). emitted - (parcel charge carried out) is
    # not usable: the parcels' charge is self-consistent with the corona only to the coupling tolerance (2 % of
    # the space charge), which at quench exceeds the tiny emitted current.
    r["I_section_uA"] = sum(r["current_wall_A"]) * 1e6
    r["I_section_hi_uA"] = sum(r["emitted_A"]) * 1e6
    r["I_clean_uA"] = r["I_clean_period_A"] * n * 1e6
    return r


SENS_BATCH = {   # wm, meas inputs, 19 kV
    "base": {}, "cmd_x0.85": dict(cmd_scale=0.85), "cmd_x1.15": dict(cmd_scale=1.15),
    "gsd_1.30": dict(gsd=1.30), "gsd_1.65": dict(gsd=1.65), "N_x0.8": dict(N_scale=0.8), "N_x1.2": dict(N_scale=1.2),
    "eps_r_80": dict(eps_r=80.0), "mu_1.35e-4": dict(mu=1.35e-4), f"mu_blind_{MU_BLIND:.3g}": dict(mu=MU_BLIND),
    "coagulation_K0": dict(coag=COAG_K0), "K_4_classes": dict(K=4), "grid_fine": dict(fine_div=20, h_coarse=1e-3),
    "dt_max_0.05": dict(dt_max=0.05),
}
SENS_CONT = {    # wm, thesis inputs, 19.5 kV
    "base": {}, "cmd_x0.85": dict(cmd_scale=0.85), "cmd_x1.15": dict(cmd_scale=1.15), "gsd_1.30": dict(gsd=1.30),
    "gsd_1.65": dict(gsd=1.65), "eps_r_80": dict(eps_r=80.0), "mu_1.35e-4": dict(mu=1.35e-4),
    f"mu_blind_{MU_BLIND:.3g}": dict(mu=MU_BLIND), "coagulation_K0": dict(coag=COAG_K0),
}
LOADING = [0.03, 0.1, 0.3, 0.6, 1.0, 1.5, 3.0]


def jobs():
    J = {}
    for v in ("blind", "meas"):
        J[f"clean_batch_{v}"] = (job_clean_batch, (v,), {})
        J[f"quench_rho_{v}"] = (job_quench_rho, (v,), {})
        for U in BATCH_U:
            J[f"batch_wm_{v}_{U}"] = (job_batch_wm, (v, U), {})
    for v in ("blind", "meas", "shield"):
        J[f"clean_cont_{v}"] = (job_clean_cont, (v,), {})
        for U in CONT_U:
            J[f"cont_wm_{v}_{U}"] = (job_cont_wm, (v, U), {})
    for U in BATCH_U:
        J[f"batch_march_{U}"] = (job_batch_march, (U,), {})
    for v in ("meas", "shield"):
        for U in CONT_U:
            J[f"cont_march_{v}_{U}"] = (job_cont_march, (v, U), {})
    for k, kw in SENS_BATCH.items():
        if k != "base":
            J[f"sens_batch_{k}"] = (job_batch_wm, ("meas", 19), kw)
    for k, kw in SENS_CONT.items():
        if k != "base":
            J[f"sens_cont_{k}"] = (job_cont_wm, ("meas", 19.5), kw)
    for f in LOADING:
        if f != 1.0:
            J[f"loading_cont_{f}"] = (job_cont_wm, ("meas", 19.5), dict(N_scale=f))
            J[f"loading_cont_U17.5_{f}"] = (job_cont_wm, ("meas", 17.5), dict(N_scale=f))
    return J


def _run_one(name):
    fn, args, kw = jobs()[name]
    t = time.time()
    try:
        res = fn(*args, **kw)
        res["_ok"] = True
    except Exception as e:  # keep going; the report shows the failure
        import traceback
        res = dict(_ok=False, error=repr(e), tb=traceback.format_exc())
    res["_wall_s"] = time.time() - t
    (CACHE / f"{name}.json").write_text(json.dumps(res, default=float))
    return name, res["_ok"], res["_wall_s"]


def run_all(workers, only=None):
    CACHE.mkdir(exist_ok=True)
    names = [n for n in jobs() if not (CACHE / f"{n}.json").exists() and (only is None or only in n)]
    # longest first
    names.sort(key=lambda n: -(3 if n.startswith(("batch_wm", "sens_batch")) else 2 if "march" in n else 1))
    print(f"{len(names)} jobs, {workers} workers", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(_run_one, n) for n in names]
        for f in as_completed(futs):
            n, ok, w = f.result()
            print(f"  {n}: {'ok' if ok else 'FAILED'} ({w:.0f} s)", flush=True)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def load(name):
    p = CACHE / f"{name}.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    return r if r.get("_ok") else None


def crossing(t, i, level, t_min=0.3):
    t, i = np.asarray(t), np.asarray(i)
    m = t >= t_min
    t, i = t[m], i[m]
    k = np.flatnonzero(i >= level)
    if not len(k):
        return None
    k = k[0]
    if k == 0:
        return float(t[0])
    return float(t[k - 1] + (level - i[k - 1]) * (t[k] - t[k - 1]) / (i[k] - i[k - 1]))


def wm_metrics(r):
    s = r["series"]
    t = [x["t_s"] for x in s]
    i = [x["i_wall_uA_m"] for x in s]
    rho = np.array([x["rho_p_uC_m3"] for x in s])
    i0 = r["i_clean_uA_m"]
    tt = np.array(t)
    return dict(i_clean_uA_m=i0, t_5pct_s=crossing(t, i, 0.05 * i0), t_50pct_s=crossing(t, i, 0.5 * i0),
                i_end_uA_m=i[-1], rho_at_1s_uC_m3=float(np.interp(1.0, tt, rho)),
                charge_at_quench_end_e=(float(np.interp(crossing(t, i, 0.05 * i0), tt,
                                                        [x["mean_charge_e"] for x in s]))
                                        if crossing(t, i, 0.05 * i0) else None))


def march_batch_metrics(r):
    Lp = r["period_m"]
    n = len(r["current_wall_A"])
    t = (np.arange(n) + 0.5) * Lp / BATCH["U_gas"]
    i = np.array(r["current_wall_A"]) / Lp * 1e6
    i0 = r["I_clean_period_A"] / Lp * 1e6
    return dict(i_clean_uA_m=i0, t_5pct_s=crossing(t, i, 0.05 * i0, 0.0), t_50pct_s=crossing(t, i, 0.5 * i0, 0.0),
                t_s=list(t), i_uA_m=list(i))


def pct(p, m):
    return None if p is None or m is None or m == 0 else 100.0 * (p - m) / m


def meas_aerosol_I(U):
    """Geometric mean of the two measured aerosol-laden series at U (log interpolation)."""
    vals = []
    for k in ("aerosol_measurement_1", "aerosol_measurement_2"):
        s = DATA["fig_8_8_3_continuous_VI"][k]
        u = np.array(s["U_kV"])
        I = np.array(s["I_uA"])
        ok = ~np.array(s["at_axis_floor"])
        if U < u[ok].min() or U > u[ok].max():
            continue
        vals.append(np.exp(np.interp(U, u[ok], np.log(I[ok]))))
    return float(np.exp(np.mean(np.log(vals)))) if vals else None


def clean_ref_I(U):
    """Clean-gas current of the continuous ESP above the last measured clean point (15 kV): Eq 5.1-16 (exact
    coaxial Kaptsov) with U_on 7.4 kV, Z 1.55e-4 and the emitting length 0.362 m that fits the measured clean
    points (rms 3.5 %, 8-15 kV)."""
    E_on = CONT["U_on"] / (CONT["r0"] * np.log(CONT["R"] / CONT["r0"]))
    return coaxial_kaptsov(U * 1e3, CONT["r0"], CONT["R"], E_on, CONT["mu"])[0] * CONT["L_shield"] * 1e6


def report():
    R = {"inputs": dict(batch=BATCH, continuous=CONT, mobility_blind=MU_BLIND, coag_K0_sensitivity=COAG_K0,
                        peek_onset_batch_kV=peek_onset_field(BATCH["r0"]) * BATCH["r0"] *
                        np.log(BATCH["R"] / BATCH["r0"]) / 1e3,
                        peek_onset_cont_kV=peek_onset_field(CONT["r0"]) * CONT["r0"] *
                        np.log(CONT["R"] / CONT["r0"]) / 1e3)}
    md = ["# Luebbert (2012) corona quenching: StoneLab blind validation", "",
          "Data: `data.json` (Luebbert, BTU Cottbus dissertation; figures vector-extracted). Model: `run.py` "
          "(docstring: geometry, variants, limitations). Errors are (pred - meas)/meas.", ""]

    # ---- A: clean V-I batch
    meas = DATA["fig_8_7_1_clean_VI_batch"]
    md += ["## A. Clean-gas V-I, batch ESP (Fig 8.7-1; wire 0.2 mm, tube 0.2 m)", "",
           "| variant | model U_on kV | mobility | rms err (U >= 9 kV) | err @10 kV | err @15 kV | err @20 kV |",
           "|---|---|---|---|---|---|---|"]
    R["A_clean_batch"] = {}
    for v in ("blind", "meas"):
        r = load(f"clean_batch_{v}")
        if not r:
            continue
        mi = np.interp(r["U_kV"], meas["U_kV"], meas["i_uA_per_m"])
        e = [pct(p, m) for p, m in zip(r["i_uA_m"], mi)]
        sel = [x for x, u in zip(e, r["U_kV"]) if u >= 9]
        at = lambda U0: pct(np.interp(U0, r["U_kV"], r["i_uA_m"]), np.interp(U0, meas["U_kV"], meas["i_uA_per_m"]))
        R["A_clean_batch"][v] = dict(r, err_pct=e, rms_err_pct=float(np.sqrt(np.mean(np.square(sel)))))
        md.append(f"| {v} | {r['U_on_model_kV']:.2f} | {r['mobility']:.3g} | {R['A_clean_batch'][v]['rms_err_pct']:.1f} % "
                  f"| {at(10):+.1f} % | {at(15):+.1f} % | {at(20):+.1f} % |")
    md.append("")

    # ---- B: quench space charge
    m2 = DATA["fig_8_7_2_quenched_space_charge_vs_U"]
    md += ["## B. Space charge that quenches the corona vs voltage (Fig 8.7-2)", "",
           "StoneLab: uniform particle space charge for which the wire field falls to onset (`off`) / the "
           "current falls to 5 % of clean (`5%`). Measured: mean of the two FCE series.", "",
           "| U kV | meas uC/m3 | blind off | blind 5% | meas-onset off | meas-onset 5% |", "|---|---|---|---|---|---|"]
    R["B_quench_rho"] = {}
    mu_ = np.array(m2["Messung_1_circles"]["U_kV"])
    mr = 0.5 * (np.array(m2["Messung_1_circles"]["rho_uC_m3"]) +
                np.interp(mu_, m2["Messung_2_diamonds"]["U_kV"], m2["Messung_2_diamonds"]["rho_uC_m3"]))
    rb, rm = load("quench_rho_blind"), load("quench_rho_meas")
    b_notes = []
    for v, r in (("blind", rb), ("meas", rm)):
        if r:
            mm = np.interp(r["U_kV"], mu_, mr)
            eo = [pct(p, m) for p, m, u in zip(r["rho_off_uC_m3"], mm, r["U_kV"]) if u >= 10]
            b_notes.append(f"- {v} onset: rho_off rms err (U >= 10 kV) {np.sqrt(np.mean(np.square(eo))):.1f} %")
            R["B_quench_rho"][v] = dict(r, meas_uC_m3=list(mm),
                                        err_off_pct=[pct(p, m) for p, m in zip(r["rho_off_uC_m3"], mm)],
                                        err_5pct_pct=[pct(p, m) for p, m in zip(r["rho_5pct_uC_m3"], mm)])
    for U in (10.0, 12.0, 14.0, 16.0, 18.0, 20.0):
        row = [f"{U:.0f}", f"{np.interp(U, mu_, mr):.1f}"]
        for r in (rb, rm):
            if r and U in r["U_kV"]:
                k = r["U_kV"].index(U)
                row += [f"{r['rho_off_uC_m3'][k]:.1f}", f"{r['rho_5pct_uC_m3'][k]:.1f}"]
            else:
                row += ["-", "-"]
        md.append("| " + " | ".join(row) + " |")
    md += [""] + b_notes + [""]

    # ---- C: batch transients
    q7 = DATA["fig_8_7_7_quench_time"]
    tr = DATA["fig_8_7_6_current_transients"]["measured"]
    an = DATA["fig_8_7_7_quench_time"]["analytic_with_coagulation"]
    ann = DATA["fig_8_7_7_quench_time"]["analytic_without_coagulation"]
    rho_an = DATA["fig_8_7_10_space_charge_transients"]["analytic_rho_diamonds"]["rho_uC_m3"]
    rho_ms = DATA["fig_8_7_10_space_charge_transients"]["measured_curves"]
    md += ["## C. Batch ESP: quench time, current recovery, quenched space charge (Figs 8.7-6/7/10)", "",
           "t_q = switch-on to 5 % of the clean current (thesis definition; model: of its own clean current). "
           "t_50 = to 50 %. wm = ideally mixed (eps_r 2.1); march = Lagrangian march_section (eps_r 80 hard-coded). "
           "Measured t_q from Fig 8.7-7; t_50 and plateau from the Fig 8.7-6 polylines.", "",
           "| U kV | t_q meas | t_q wm-meas | err | t_q wm-blind | err | t_q march | err | Luebbert analytic (with/without coag) |"
           " t_50 meas | t_50 wm-meas | err | i_clean meas | wm-meas | wm-blind | rho(1 s) meas | wm |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    R["C_batch"] = {}
    for k, U in enumerate(BATCH_U):
        tq = q7["measured"]["t_q_s"][k]
        t50 = float(np.mean([x["t_50pct_s"] for x in tr[f"{U}kV"]]))
        ip = float(np.mean([x["i_plateau_uA_m"] for x in tr[f"{U}kV"]]))
        rho_m = float(np.mean([c["rho_0p5_1p5s_uC_m3"] for c in rho_ms[2 * (5 - k): 2 * (5 - k) + 2]]))
        row = dict(U_kV=U, t_q_meas=tq, t_50_meas=t50, i_plateau_meas=ip, rho_1s_meas=rho_m,
                   t_q_analytic_coag=an["t_q_s"][k], t_q_analytic_nocoag=ann["t_q_s"][k])
        for v in ("meas", "blind"):
            r = load(f"batch_wm_{v}_{U}")
            if r:
                row[f"wm_{v}"] = wm_metrics(r)
        r = load(f"batch_march_{U}")
        if r:
            row["march"] = march_batch_metrics(r)
        R["C_batch"][U] = row
        g = lambda key, f: (row.get(key) or {}).get(f)
        fmt = lambda x, p=1: "-" if x is None else f"{x:.{p}f}"
        fe = lambda x: "-" if x is None else f"{x:+.0f} %"
        md.append(f"| {U} | {tq:.1f} | {fmt(g('wm_meas','t_5pct_s'))} | {fe(pct(g('wm_meas','t_5pct_s'), tq))} "
                  f"| {fmt(g('wm_blind','t_5pct_s'))} | {fe(pct(g('wm_blind','t_5pct_s'), tq))} "
                  f"| {fmt(g('march','t_5pct_s'))} | {fe(pct(g('march','t_5pct_s'), tq))} "
                  f"| {an['t_q_s'][k]:.1f} / {ann['t_q_s'][k]:.1f} "
                  f"| {t50:.1f} | {fmt(g('wm_meas','t_50pct_s'))} | {fe(pct(g('wm_meas','t_50pct_s'), t50))} "
                  f"| {ip:.0f} | {fmt(g('wm_meas','i_clean_uA_m'),0)} | {fmt(g('wm_blind','i_clean_uA_m'),0)} "
                  f"| {rho_m:.1f} | {fmt(g('wm_meas','rho_at_1s_uC_m3'))} |")
    for key in ("wm_meas", "wm_blind", "march"):
        e = [pct(R["C_batch"][U][key]["t_5pct_s"], R["C_batch"][U]["t_q_meas"]) for U in BATCH_U
             if key in R["C_batch"][U] and R["C_batch"][U][key]["t_5pct_s"]]
        if e:
            R["C_batch"][f"summary_{key}"] = dict(mean_abs_err_tq_pct=float(np.mean(np.abs(e))),
                                                  mean_err_tq_pct=float(np.mean(e)))
            md.append(f"\n{key}: quench time mean |err| {np.mean(np.abs(e)):.0f} %, mean signed {np.mean(e):+.0f} %"
                      f" over {len(e)} voltages")
    md.append("")

    # ---- D: continuous V-I
    c = DATA["fig_8_8_3_continuous_VI"]
    md += ["## D. Continuous ESP (tube 0.1 m, wire 1 mm, 0.6 m/s, N = 2.85e14 /m3): I-V with and without aerosol "
           "(Fig 8.8-3)", "",
           "Measured with aerosol: geometric mean of the two series (log-interpolated). Model current = wall side "
           "(ion + deposited particle charge, i.e. Eq 8.8-2's emitted minus convected charge) for wm; for march the "
           "range [ion current to the wall, emitted current] (the deposited particle charge per period is not "
           "reported by march_section). Clean reference I0_ref above 15 kV: Eq 5.1-16 with L = 0.362 m (fits the "
           "measured clean points to 3.5 %).", ""]
    R["D_cont"] = {"clean": {}, "aerosol": {}}
    md += ["Clean current, rms error over measured points U >= 8 kV:", ""]
    cm = c["clean_measured"]
    for v in ("blind", "meas", "shield"):
        r = load(f"clean_cont_{v}")
        if r:
            e = [pct(p, m) for p, m, u in zip(r["I_uA"], cm["I_uA"], cm["U_kV"]) if u >= 8]
            R["D_cont"]["clean"][v] = dict(r, rms_err_pct=float(np.sqrt(np.mean(np.square(e)))) if e else None)
            md.append(f"- {v}: model onset {r['U_on_model_kV']:.1f} kV, L = {r['L_m']} m, rms err "
                      f"{R['D_cont']['clean'][v]['rms_err_pct']:.0f} %")
    md += ["", "| U kV | I meas uA | wm thesis | ratio | wm shield | ratio | march thesis (ion-wall - emitted) | ratio (geo-mean) | march shield | ratio | wm blind |"
           " suppression meas I/I0_ref | wm-thesis I/I0 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for U in CONT_U:
        Im = meas_aerosol_I(U)
        I0m = clean_ref_I(U)
        row = dict(U_kV=U, I_meas_uA=Im, I_clean_meas_uA=I0m)
        cells = []
        for key in ("cont_wm_meas", "cont_wm_shield", "cont_march_meas", "cont_march_shield", "cont_wm_blind"):
            r = load(f"{key}_{U}")
            I = r["I_section_uA"] if r else None
            row[key] = dict(I_uA=I, I_clean_uA=r["I_clean_uA"] if r else None)
            if r and "march" in key:
                I = r["I_section_hi_uA"] if "I_section_hi_uA" in r else sum(r["emitted_A"]) * 1e6
                Ilo = sum(r["current_wall_A"]) * 1e6
                row[key] = dict(I_uA=float(np.sqrt(max(Ilo, 1e-6) * I)), I_lo_uA=Ilo, I_hi_uA=I,
                                I_clean_uA=r["I_clean_uA"])
                cells.append(f"{Ilo:.3g}-{I:.3g}")
                I = row[key]["I_uA"]
            else:
                cells.append("-" if I is None else f"{I:.3g}")
            if key != "cont_wm_blind":
                cells.append("-" if (I is None or not Im) else f"{I / Im:.2f}")
        R["D_cont"]["aerosol"][U] = row
        wm = row["cont_wm_meas"]
        sup_p = wm["I_uA"] / wm["I_clean_uA"] if wm["I_uA"] is not None and wm["I_clean_uA"] else None
        sup_m = Im / I0m if (Im and I0m) else None
        md.append(f"| {U} | {'-' if Im is None else f'{Im:.3g}'} | " + " | ".join(cells) +
                  f" | {'-' if sup_m is None else f'{sup_m:.3g}'} | {'-' if sup_p is None else f'{sup_p:.3g}'} |")
    for key in ("cont_wm_meas", "cont_wm_shield", "cont_march_meas", "cont_march_shield"):
        lr = [np.log10(R["D_cont"]["aerosol"][U][key]["I_uA"] / R["D_cont"]["aerosol"][U]["I_meas_uA"])
              for U in CONT_U if R["D_cont"]["aerosol"][U]["I_meas_uA"] and R["D_cont"]["aerosol"][U][key]["I_uA"]]
        if lr:
            R["D_cont"][f"summary_{key}"] = dict(rms_log10_ratio=float(np.sqrt(np.mean(np.square(lr)))),
                                                 mean_log10_ratio=float(np.mean(lr)), n=len(lr))
            md.append(f"\n{key}: rms log10(pred/meas) = {R['D_cont'][f'summary_{key}']['rms_log10_ratio']:.2f} "
                      f"(factor {10 ** R['D_cont'][f'summary_{key}']['rms_log10_ratio']:.2f}), mean "
                      f"{R['D_cont'][f'summary_{key}']['mean_log10_ratio']:+.2f}, n = {len(lr)}")
    lr = []
    for U in CONT_U:
        a = R["D_cont"]["aerosol"][U]
        if a["I_meas_uA"] and a["cont_wm_meas"]["I_uA"] and a["cont_wm_meas"]["I_clean_uA"]:
            sp = a["cont_wm_meas"]["I_uA"] / a["cont_wm_meas"]["I_clean_uA"]
            sm = a["I_meas_uA"] / a["I_clean_meas_uA"]
            a["suppression_pred"], a["suppression_meas"] = sp, sm
            lr.append(np.log10(sp / sm))
    if lr:
        R["D_cont"]["summary_suppression_wm_thesis"] = dict(rms_log10=float(np.sqrt(np.mean(np.square(lr)))),
                                                            mean_log10=float(np.mean(lr)), n=len(lr))
        md.append(f"\nsuppression I/I0 (wm thesis vs measured / clean reference): rms log10 ratio "
                  f"{np.sqrt(np.mean(np.square(lr))):.2f} (factor {10 ** np.sqrt(np.mean(np.square(lr))):.2f}), "
                  f"mean {np.mean(lr):+.2f}, n = {len(lr)}")
    md.append("")

    # ---- E: loading
    md += ["## E. Current suppression vs aerosol loading (continuous ESP, thesis inputs, wm; prediction only "
           "except the measured point at N = 2.85e14)", "", "| N / 2.85e14 | I/I0 @17.5 kV | I/I0 @19.5 kV |", "|---|---|---|"]
    R["E_loading"] = {}
    for f in LOADING:
        row = []
        for U in (17.5, 19.5):
            r = load(f"cont_wm_meas_{U}") if f == 1.0 else load(f"loading_cont_{'U17.5_' if U == 17.5 else ''}{f}")
            v = r["I_section_uA"] / r["I_clean_uA"] if r and r["I_clean_uA"] else None
            R["E_loading"][f"{U}_{f}"] = v
            row.append("-" if v is None else f"{v:.3g}")
        md.append(f"| {f} | " + " | ".join(row) + " |")
    m175, m195 = meas_aerosol_I(17.5), meas_aerosol_I(19.5)
    md.append(f"\nMeasured at N = 2.85e14: I/I0 = {m175 / clean_ref_I(17.5):.3g} (17.5 kV), "
              f"{m195 / clean_ref_I(19.5):.3g} (19.5 kV); I0 = clean reference (see D).")
    md.append("")

    # ---- F: sensitivity
    md += ["## F. Sensitivity (wm; batch 19 kV meas inputs; continuous 19.5 kV thesis inputs)", "",
           "| case | batch t_q s | dt_q % | batch rho(1 s) | cont I uA | dI % |", "|---|---|---|---|---|---|"]
    R["F_sensitivity"] = {}
    b0 = load("batch_wm_meas_19")
    c0 = load("cont_wm_meas_19.5")
    tq0 = wm_metrics(b0)["t_5pct_s"] if b0 else None
    I0c = c0["I_section_uA"] if c0 else None
    for k in sorted(set(SENS_BATCH) | set(SENS_CONT), key=lambda x: (x != "base", x)):
        rb_ = b0 if k == "base" else load(f"sens_batch_{k}")
        rc_ = c0 if k == "base" else load(f"sens_cont_{k}")
        mb = wm_metrics(rb_) if rb_ else {}
        Ic = rc_["I_section_uA"] if rc_ else None
        R["F_sensitivity"][k] = dict(batch_tq=mb.get("t_5pct_s"), batch_rho1=mb.get("rho_at_1s_uC_m3"), cont_I=Ic)
        f1 = lambda x, p=1: "-" if x is None else f"{x:.{p}f}"
        md.append(f"| {k} | {f1(mb.get('t_5pct_s'))} | {f1(pct(mb.get('t_5pct_s'), tq0), 0)} | "
                  f"{f1(mb.get('rho_at_1s_uC_m3'))} | {f1(Ic, 2)} | {f1(pct(Ic, I0c), 0)} |")
    md.append("")
    md += ["## Notes", "",
           "- Geometry: exact wire-in-tube (rod emitter on the axis, z-periodic cell); no disc approximation.",
           "- B is nearly Gauss's law (rho = 4 eps0 dU / R^2): it tests the Poisson/Kaptsov coupling and the onset, "
           "not charging kinetics. With Peek's onset (8.74 vs 8.0 kV measured) it is low by the onset offset.",
           "- C is the real kinetic test (charging + deposition + corona feedback over 3-45 s). wm has no "
           "coagulation (StoneLab has none); Luebbert's uncharged-coagulation rate shortens wm's 19 kV t_q by 19 %, "
           "the size of wm's low-voltage over-prediction. march's closer t_q comes with eps_r = 80 (worth ~+1 % "
           "in wm) and incomplete radial mixing (earlier recovery); it is not evidence that eps_r = 80 is right.",
           "- D: the thesis's stated continuous-ESP parameters do not reproduce its own clean curve (x2.4); the "
           "two readings (thesis L = 0.86 m / clean-consistent L = 0.362 m) bracket the measured aerosol-laden "
           "current. The suppression ratio I/I0 is predicted to a factor ~1.5 (wm, thesis inputs). Blind Peek "
           "onset for the 1 mm wire (17.0 kV vs 7.4 kV measured) makes the blind continuous prediction useless.",
           ""]
    (HERE / "results.json").write_text(json.dumps(R, indent=1, default=float))
    (HERE / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    if not a.report:
        run_all(a.workers, a.only)
    report()
