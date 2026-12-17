"""Blind validation of StoneLab's spray stage (stonelab.spray_cfd) against
El-Morsi (2002), "Optimization of Direct-Contact Spray Coolers", UW-Madison PhD.

Experiment: 0.20 m duct, 1.52 m spray chamber, one full-cone QLH-SS-25 nozzle
on the axis at the chamber's air-exit end spraying chilled/cool water against
the air (counterflow). Five tabulated steady runs (Tables 3-5 and 3-6; inputs
and sources in data.json).

Nothing here tunes a model constant. Inputs come from the thesis; where the
thesis is silent the choice is stated (ASSUMPTIONS below) and swept in the
sensitivity study.

    WCK_THREADS=4 python3 run.py                 # everything (baseline plain + hifi, sensitivities)
    WCK_THREADS=4 python3 run.py --only baseline # just the five runs x two presets
    python3 run.py --report                      # rebuild results.md from results.json

ASSUMPTIONS (inputs the thesis does not give directly):
  - drops: lognormal fit to Table 4-4 D10/D20/D32 (sigma_ln ~0.83), mass median set so StoneLab's 4
    equal-mass bins carry the measured D32 (top bin 8-13 mm: a lognormal tail, physically too large;
    the gsd_1.5 variant removes it). Run 1 (0.082 l/s) lies below Table 4-4: linear extrapolation.
  - injection pressure p = k Q^2 fit to Table 4-4; v0 = NOZZLE_CD sqrt(2p/rho) (StoneLab's own convention).
  - cone: Fig. 4-29 measured full angle (digitized) interpolated in p; uniform in solid angle (full cone).
  - nozzle on the axis 0.02 m below the top of a 1.52 m spray section; 0.30 m of duct above it.
  - air: dry-air flow from cfm x 0.00047 x exit density (El-Morsi Eq. 3.2); inlet RH from the dew point.
  - insulated wall (wall_U = 0); fully wetting film (library default); no inlet mist.
  - water outlet T = mixed enthalpy of drops reaching the air-inlet end + film drain.

LIMITATION (not representable without library changes): the rig is HORIZONTAL,
gravity is transverse to the duct axis. spray_cfd is an axisymmetric vertical
tube with gravity along -z (the spray falls toward the air inlet). The cone
geometry, counterflow, drop sizes and wall capture are the same; what differs
is that real drops are pulled sideways to the duct floor while here they are
pulled axially toward the air inlet, and the deposited water forms a floor
rivulet in reality but a fully wetting annular film here. Gravity is a
compiled-kernel constant, so it cannot be switched off from a wrapper.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
os.environ.setdefault("WCK_THREADS", "4")

from stonelab.spray_cfd import CFDConfig, SprayCFD  # noqa: E402
from stonelab.spray_tower import (CP_L, NOZZLE_CD, RHO_L, Injector, Inlet, lognormal_bins, p_sat,  # noqa: E402
                                  rho_dry, w_from_pv, w_sat)

DATA = json.loads((HERE / "data.json").read_text())
R = 0.10
L_SPRAY = 1.52
L_ABOVE = 0.30          # duct beyond the nozzle (exit zone) kept in the domain; outlet = mixed cup at its end
Z_NOZZLE = L_SPRAY - 0.02   # nozzle 2 cm below the section top
CFM = 0.00047           # El-Morsi Eq. 3.2
GPM = 0.000063          # El-Morsi Eq. 3.1

# grid presets of the resolved spray-stage tiers (coarse / fine)
COARSE = dict(nr=20, dz=0.015, n_mist_bins=4, n_spray_bins=4, n_per_bin=150, outer_iters=40,
              min_outer=12, simple_first=80, simple_per_outer=15, relax_src=0.5, tol=5e-4)
PRESETS = {
    # coarse tier: mixing-length eddy viscosity, Ranz-Marshall lumped drops, one steady solve
    "plain": dict(cfd=COARSE, steady_retry=False, transient=False),
    # coarse hi-fi spray stage: SST in the tube, Abramzon-Sirignano + finite conductivity drops,
    # outer cap 200, drift continuation (x2), time-accurate rerun if the steady iteration oscillates
    "hifi": dict(cfd=dict(COARSE, outer_iters=200, turbulence="sst", drop_model="as_conduction"),
                 steady_retry=True, transient=True),
    # grid / parcel check: the finer "resolved" tier with the hifi physics (not part of the error table)
    "hifi_fine": dict(cfd=dict(nr=26, dz=0.01, n_mist_bins=6, n_spray_bins=6, n_per_bin=300, outer_iters=200,
                               min_outer=20, simple_first=150, simple_per_outer=25, relax_src=0.5, tol=2e-4,
                               turbulence="sst", drop_model="as_conduction"),
                      steady_retry=True, transient=True),
}


# ----------------------------------------------------------------------------- psychrometrics
def w_dew(Tdp):
    return float(w_from_pv(p_sat(Tdp)))


def w_psychro(Tdb, Twb):
    """ASHRAE Fundamentals psychrometer equation (Twb >= 0 C), saturation from StoneLab's w_sat."""
    ws = float(w_sat(Twb))
    return ((2501 - 2.326 * Twb) * ws - 1.006 * (Tdb - Twb)) / (2501 + 1.86 * Tdb - 4.186 * Twb)


def h_air(T, w):
    return 1.006 * T + w * (2501 + 1.86 * T)          # kJ/kg dry air


# ----------------------------------------------------------------------------- spray inputs
T44 = np.array(DATA["drop_size_table_4_4"]["rows"])   # Q l/s, p kPa, void, D10, D20, D32
FIG429 = DATA["nozzle"]["measured_cone_angle_deg"]


def interp_lin_extrap(x, xs, ys):
    xs, ys = np.asarray(xs), np.asarray(ys)
    if x < xs[0]:
        return float(ys[0] + (x - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0]))
    if x > xs[-1]:
        return float(ys[-1] + (x - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2]))
    return float(np.interp(x, xs, ys))


def binned_d32(mmd, gsd, n):
    d = lognormal_bins(mmd, gsd, n)                    # equal mass per bin
    return 1.0 / np.mean(1.0 / d)


def spray_inputs(Q_ls, n_bins, d_scale=1.0, gsd_override=None, v0_mode="cd", half_angle=None, d32_mm=None):
    """Nozzle inputs at water flow Q (l/s) from El-Morsi's own nozzle measurements.
    drops: Table 4-4 D10/D20/D32 interpolated in flow (run 1 lies below the table: linear extrapolation);
      a lognormal (number) distribution fit to the three means (ln D_pq = mu + c_pq s, c = 1/2, 1, 5/2),
      giving the spread s = sigma^2; StoneLab takes mass-median + GSD, so GSD = exp(sigma) and the
      mass median is set so the 4 equal-mass bins StoneLab actually traces carry exactly the measured D32.
    pressure: Table 4-4 p vs Q fit as p = k Q^2 (orifice law; 1.5% scatter).
    v0: 'cd' = StoneLab's own nozzle convention v0 = NOZZLE_CD sqrt(2 p / rho) (spray_cfd pump_W);
        'continuity' = Q / orifice area (4.8 mm); 'bernoulli' = sqrt(2 p / rho).
    cone: Fig. 4-29 measured full angle interpolated in p (clamped), halved."""
    Q, p = T44[:, 0], T44[:, 1]
    k = float((p * Q ** 2).sum() / (Q ** 4).sum())
    p_kPa = k * Q_ls ** 2
    D10, D20, D32 = (interp_lin_extrap(Q_ls, Q, T44[:, i]) for i in (3, 4, 5))
    A = np.array([[1, 0.5], [1, 1.0], [1, 2.5]])
    mu, s = np.linalg.lstsq(A, np.log([D10, D20, D32]), rcond=None)[0]
    sigma = float(np.sqrt(max(s, 1e-6)))
    gsd = float(np.exp(sigma)) if gsd_override is None else gsd_override
    if d32_mm is not None:                             # explicit D32 (diagnostic: El-Morsi's own 1.168 mm input)
        D32 = d32_mm
    D32_t = D32 * d_scale * 1e-3
    mmd = D32_t / binned_d32(1.0, gsd, n_bins)
    v_b = float(np.sqrt(2 * p_kPa * 1e3 / RHO_L))
    v0 = {"cd": NOZZLE_CD * v_b, "bernoulli": v_b,
          "continuity": Q_ls * 1e-3 / (np.pi / 4 * 0.0048 ** 2)}[v0_mode]
    full = float(np.interp(p_kPa, FIG429["pressure_kPa"], FIG429["full_angle_deg"]))
    ha = full / 2 if half_angle is None else half_angle
    return dict(Q_l_s=Q_ls, p_kPa=p_kPa, D10_mm=D10, D20_mm=D20, D32_mm=D32 * d_scale, sigma_fit=sigma, gsd=gsd,
                mmd_mm=mmd * 1e3, bins_mm=list(lognormal_bins(mmd, gsd, n_bins) * 1e3), v0=v0, v0_mode=v0_mode,
                cone_half_deg=ha)


def run_inputs(run):
    ia = run["inlet_air"]
    w_in = w_dew(ia["T_dp_C"])
    RH = float(p_sat(ia["T_dp_C"]) / p_sat(ia["T_db_C"]))
    m = run["measured"]
    w_out = w_psychro(m["T_db_out_C"], m["T_wb_out_C"])
    T_o = m["T_db_out_C"]
    rho_out = float(rho_dry(T_o, w_out)) * (1 + w_out)
    m_moist = run["air_flow_cfm"] * CFM * rho_out          # El-Morsi Eq. 3.2
    m_dry = m_moist / (1 + w_out)
    U = m_dry / (float(rho_dry(ia["T_db_C"], w_in)) * np.pi * R ** 2)   # spray_cfd: mdot_dry = rho_d(T_in, w_in) U A
    Q_ls = run["water_flow_gpm"] * GPM * 1e3
    m_w = Q_ls * 1e-3 * RHO_L
    return dict(T_in=ia["T_db_C"], w_in=w_in, RH_in=RH, U=U, m_dry=m_dry, Q_ls=Q_ls, m_water=m_w,
                T_w_in=run["water_in_C"], w_out_meas=w_out)


# ----------------------------------------------------------------------------- solve
def build(run, cfd_kw, sp):
    ri = run_inputs(run)
    inlet = Inlet(U=ri["U"], T_C=ri["T_in"], RH=ri["RH_in"], lwc_kg_m3=0.0, mist_mmd=10e-6, mist_gsd=1.5)
    inj = [Injector(z=Z_NOZZLE, flow_kg_s=ri["m_water"], T_C=ri["T_w_in"], d_mmd=sp["mmd_mm"] * 1e-3, gsd=sp["gsd"],
                    v0=sp["v0"], cone_half_angle_deg=sp["cone_half_deg"])]
    kw = dict(cfd_kw, wall_U=0.0)                           # insulated duct
    return SprayCFD(R, L_SPRAY, L_SPRAY + L_ABOVE, inlet, inj, CFDConfig(**kw)), ri


def solve_case(job):
    run_id, preset, var = job["run"], job["preset"], job.get("var", {})
    run = next(r for r in DATA["runs"] if r["id"] == run_id)
    pre = dict(PRESETS[preset])
    var_sp = {k: v for k, v in var.items() if k not in ("seed", "cfd")}
    if "seed" in var:
        pre["cfd"] = dict(pre["cfd"], seed=var["seed"])
    if "cfd" in var:                                         # CFDConfig overrides (gravity, wall options)
        pre["cfd"] = dict(pre["cfd"], **var["cfd"])
    ri = run_inputs(run)
    sp = spray_inputs(ri["Q_ls"], pre["cfd"]["n_spray_bins"], **var_sp)
    t0 = time.time()
    cfd, ri = build(run, pre["cfd"], sp)
    status_path = []
    try:
        res = cfd.solve()
    except Exception as e:                                   # retry with gentler relaxation
        kw = dict(pre["cfd"], alpha_u=0.35, alpha_p=0.15, simple_per_outer=2 * pre["cfd"]["simple_per_outer"])
        cfd, ri = build(run, kw, sp)
        status_path.append(f"retry after {e!r}")
        res = cfd.solve()
    st = (res.diag.get("convergence") or {}).get("status", "unknown")
    status_path.append(st)
    if pre["steady_retry"]:
        for _ in range(2):
            if (res.diag.get("convergence") or {}).get("status") != "drifting":
                break
            cfd.cfg.warm_start = False
            res = cfd.solve()
            status_path.append((res.diag.get("convergence") or {}).get("status"))
    if pre["transient"] and (res.diag.get("convergence") or {}).get("status") == "oscillating":
        res = cfd.solve_transient()
        status_path.append("transient_averaged")
    o, f = res.outlet, res.fates
    # water leaving: drops reaching the air inlet end + film drain (+ hover / overshoot past the outlet)
    m_liq = f["bottom"] + o["film_drain"]
    E_liq = f["bottom_E"] + _drain_E(cfd, res)
    T_w_out = E_liq / (m_liq * CP_L) if m_liq > 0 else float("nan")
    w_out = o["vapor_out"] / ri["m_dry"]
    dep_E, dep_m = float(np.sum(cfd._dep_E)), float(np.sum(cfd._dep_m))
    zdep = float((cfd._dep_m * cfd.zc).sum() / max(dep_m, 1e-30))
    Q_drops = f["bottom_E"] + f["top_E"] + f["hover_E"] + dep_E - f["spray_in_E"]
    out = dict(run=run_id, preset=preset, var=var, spray=sp, inputs=ri,
               Q_drops_W=Q_drops, Q_film_W=o["heat_absorbed_W"] - Q_drops, z_deposit_mean_m=zdep,
               T_out=o["T_out"], w_out=w_out, T_water_out=T_w_out, dp_Pa=o["dp_Pa"],
               Q_air_W=ri["m_dry"] * (h_air(ri["T_in"], ri["w_in"]) - h_air(o["T_out"], w_out)) * 1e3,
               condensed_kg_s=ri["m_dry"] * (ri["w_in"] - w_out),
               fog_out_kg_s=o["fog_out"], spray_fates=o["spray_fates"], heat_absorbed_W=o["heat_absorbed_W"],
               water_residual=res.diag["water_residual"], energy_residual=res.diag["energy_residual"],
               status=status_path, n_outer=res.diag.get("n_outer"), momentum_number=res.diag.get("momentum_number"),
               hover_frac=res.diag.get("hover_frac"), wall_s=time.time() - t0)
    return out


def _drain_E(cfd, res):
    # heat_absorbed = bottom_E + drain_E + top_E + hover_E - spray_in_E  (spray_cfd._result)
    f = res.fates
    return res.outlet["heat_absorbed_W"] + f["spray_in_E"] - f["bottom_E"] - f["top_E"] - f["hover_E"]


# ----------------------------------------------------------------------------- jobs
RUN_IDS = [r["id"] for r in DATA["runs"]]
SENS_RUNS = RUN_IDS
SENS = {
    "d32_x0.7": dict(d_scale=0.7), "d32_x1.3": dict(d_scale=1.3),
    "gsd_1.5": dict(gsd_override=1.5),
    "v0_continuity": dict(v0_mode="continuity"), "v0_bernoulli": dict(v0_mode="bernoulli"),
    "cone_half_25": dict(half_angle=25.0), "cone_half_40": dict(half_angle=40.0),
}


# DIAGNOSTIC, not part of the blind comparison: a near-axial cone keeps the drops off the wall for the whole
# chamber -- how much the drop phase alone could deliver if the spray were not captured by the wall within
# ~0.3 m (the real rig has wall splash / rebound, a wetted screen 5 cm past the nozzle, and transverse gravity)
DIAG = {"diag_cone_half_5": dict(half_angle=5.0), "diag_cone_half_12": dict(half_angle=12.0),
        # El-Morsi's FLUENT validation input (Table 5-7): one drop size, 1.168 mm (= D20, not D32)
        "diag_elmorsi_d1.168": dict(d32_mm=1.168, gsd_override=1.0001),
        "diag_elmorsi_d1.168_cone5": dict(d32_mm=1.168, gsd_override=1.0001, half_angle=5.0)}


# HORIZONTAL rig (2026-10-25, CFDConfig.gravity): gravity transverse to the duct axis on the spray parcels
# (3-D, Python trace), none along it; the axisymmetric gas sees no buoyancy. Blind like the baseline. The
# duct-floor rivulet and the stratified / secondary gas flow of a horizontal duct remain unrepresented.
G_T = (-9.81, 0.0, 0.0)
HORIZ = {"horizontal": dict(cfd=dict(gravity=G_T)),
         "horizontal_local": dict(cfd=dict(gravity=G_T, molecular_props="local")),
         "vertical_local": dict(cfd=dict(molecular_props="local"))}


def jobs(only):
    J = []
    if only in ("all", "horizontal"):
        J += [dict(run=r, preset="hifi", var=v, tag=k) for r in RUN_IDS for k, v in HORIZ.items()]
    if only in ("all", "diag"):
        J += [dict(run=r, preset="hifi", var=v, tag=k) for r in RUN_IDS for k, v in DIAG.items()]
    if only in ("all", "baseline"):
        J += [dict(run=r, preset=p) for r in RUN_IDS for p in ("plain", "hifi")]
        J += [dict(run=r, preset="hifi_fine", tag="grid") for r in RUN_IDS]
        J += [dict(run=r, preset="hifi", var=dict(seed=s), tag=f"seed{s}") for r in SENS_RUNS for s in (1, 2)]
    if only in ("all", "sens"):
        J += [dict(run=r, preset="hifi", var=v, tag=k) for r in SENS_RUNS for k, v in SENS.items()]
    return J


def _safe(job):
    try:
        out = solve_case(job)
    except Exception as e:  # keep the sweep going; record the failure
        out = dict(run=job["run"], preset=job["preset"], var=job.get("var", {}), error=repr(e))
    out["tag"] = job.get("tag", "baseline")
    if "error" in out:
        msg = "ERR " + out["error"]
    else:
        msg = f"T={out['T_out']:.2f} Tw={out['T_water_out']:.2f} {out['status']} {out['wall_s']:.0f}s"
    print(f"[done] {out['run']} {out['preset']} {out['tag']} {msg}", flush=True)
    return out


# ----------------------------------------------------------------------------- report
def measured(run_id):
    run = next(r for r in DATA["runs"] if r["id"] == run_id)
    m = run["measured"]
    return dict(T_out=m["T_db_out_C"], w_out=w_psychro(m["T_db_out_C"], m["T_wb_out_C"]),
                T_water_out=m["water_out_C"], dp_Pa=m.get("dp_Pa"), Q_water_W=m["Q_water_W"], w_in=w_dew(run["inlet_air"]["T_dp_C"]),
                T_in=run["inlet_air"]["T_db_C"], T_w_in=run["water_in_C"])


def report(results):
    base = [r for r in results if r.get("tag") == "baseline" and "error" not in r]
    L = ["# El-Morsi (2002) spray-cooler validation: results", "",
         "Blind: no constant tuned. Inputs from data.json; assumptions in run.py docstrings. "
         "Temperatures in C, humidity ratio w in g/kg dry air, dp in Pa. "
         "Measured w_out from exit dry/wet bulb (ASHRAE psychrometer eq., 101.325 kPa, as El-Morsi). "
         "Measured dp spans the whole 3.48 m test section incl. straighteners and screens (Fig. 3-13, digitized); "
         "StoneLab dp is the 1.82 m domain's static drop -- NOT like for like (see dp-increment row).", ""]
    L += ["## Findings", "",
          "- Both presets under-predict the transfer badly and almost identically: air-side cooling ~70-82% short, "
          "evaporation (runs 1-4) ~80-86% short, water-side heat in the condensation run (T3-6) 53% short (680 vs 1460 W).",
          "- Cause in the model: the 33 deg full cone from an on-axis nozzle reaches the 0.1 m wall within ~0.3 m; "
          "97-99% of the spray is captured by the wall film, and the film carries 80-90% of the absorbed heat. "
          "Turbulence model and drop model (hifi vs plain) therefore do not matter here.",
          "- Measured-input uncertainty does not close the gap: D32 +-30%, GSD, v0 (continuity..Bernoulli) and cone "
          "half-angle 25-40 deg move T_air_out by <0.5 K against 3.5-8.5 K errors.",
          "- The diagnostic rows show that even drops kept airborne the whole chamber, at the measured D32 (~3 mm), "
          "deliver ~1/3 of the measured heat; only El-Morsi's own 1.168 mm (D20) single size, kept airborne, "
          "approaches the measured water-side heat. The experiment's performance therefore depends on physics this "
          "case cannot isolate (wall splash/rebound -- El-Morsi needed a 50/50 reflect/escape bracket -- the wetted "
          "screen 5 cm past the nozzle, transverse gravity in the horizontal duct, and a photographic D32 that may "
          "miss fine drops).",
          "- Horizontal rig (2026-10-25): CFDConfig.gravity now takes a vector. With gravity transverse to the duct "
          "(on the 3-D spray parcels; the axisymmetric gas has none along its axis) every run moves by <0.2 K "
          "(rows 'horizontal', 'horizontal_local' below): the 2-13 mm drops reach the wall within ~0.3 m either "
          "way. molecular_props='local' moves them <0.2 K too. What axisymmetry cannot represent -- the duct-floor "
          "rivulet, stratification and secondary flow of a horizontal duct -- would REDUCE the wetted-film area, "
          "not add transfer.",
          "- 1-D wall-dominated bound (wall_check.py; table below): a water film covering the whole 1.52 m chamber "
          "wall at the water INLET temperature, Gnielinski Nu/Sh + Stefan, cools the air to within 0.1-0.6 K of "
          "the CFD and gives only 14-28 % of the measured air temperature drop (18-52 % of the air-side enthalpy duty "
          "in runs 2-4 and T3-6; run 1 is near-isenthalpic). The model is therefore doing what a "
          "wall-dominated exchanger can do; the rig was not wall-dominated. Its transfer happened on drops in "
          "flight (fine drops the photographs miss, splash/rebound off the film and the screen), which needs a "
          "drop-impact model and a measured drop-size distribution, not wall heat-transfer physics.",
          "- T3-6's measured air-side split (SHR 0.92: 12 K of cooling with 0.4 g/kg of condensation onto 0.6-3.4 C "
          "water) is off the Lewis-analogy line the model follows (~0.28 g/kg per K); the measured exit humidity (wet "
          "bulb downstream of the spray, drift present) is the least trustworthy number.", ""]
    L += ["## Outlet state, measured vs predicted", "",
          "| run | quantity | inlet | measured | plain | hifi | El-Morsi reflect / escape |",
          "|---|---|---|---|---|---|---|"]
    em = DATA["elmorsi_model"]
    for rid in RUN_IDS:
        me = measured(rid)
        pr = {r["preset"]: r for r in base if r["run"] == rid}
        def g(p, k, sc=1.0):
            return f"{pr[p][k] * sc:.2f}" if p in pr and pr[p].get(k) is not None else "-"
        emT = f"{em['reflect_wall']['T_db_out_C']:.2f} / {em['escape_wall']['T_db_out_C']:.2f}" if rid == em["run"] else ""
        emW = f"{em['reflect_wall']['water_out_C']:.2f} / {em['escape_wall']['water_out_C']:.2f}" if rid == em["run"] else ""
        L.append(f"| {rid} | T_air_out | {me['T_in']:.2f} | {me['T_out']:.2f} | {g('plain', 'T_out')} | {g('hifi', 'T_out')} | {emT} |")
        L.append(f"| | w_out | {me['w_in'] * 1e3:.2f} | {me['w_out'] * 1e3:.2f} | {g('plain', 'w_out', 1e3)} | {g('hifi', 'w_out', 1e3)} | |")
        L.append(f"| | T_water_out | {me['T_w_in']:.2f} | {me['T_water_out']:.2f} | {g('plain', 'T_water_out')} | {g('hifi', 'T_water_out')} | {emW} |")
        L.append(f"| | dp (domain) | | {me['dp_Pa'] if me['dp_Pa'] is not None else '-'} | {g('plain', 'dp_Pa')} | {g('hifi', 'dp_Pa')} | |")
    L += ["", "## Errors (predicted - measured)", "",
          "Air-side cooling is normalized as the fraction of the measured air temperature drop: "
          "dT_err / (T_in - T_out,meas). w error as fraction of |w_in - w_out,meas| is shown too (tiny denominators in runs 1-4 are humidification).", "",
          "| run | preset | dT_air K | dT_air / drop | dw g/kg | dw / change | dT_water K | dT_w / rise | Q_water meas / pred W | status |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for rid in RUN_IDS:
        me = measured(rid)
        for r in [r for r in base if r["run"] == rid]:
            dT = r["T_out"] - me["T_out"]
            dw = (r["w_out"] - me["w_out"]) * 1e3
            dTw = r["T_water_out"] - me["T_water_out"]
            rise = me["T_water_out"] - me["T_w_in"]
            L.append(f"| {rid} | {r['preset']} | {dT:+.2f} | {dT / (me['T_in'] - me['T_out']):+.0%} | {dw:+.3f} | "
                     f"{dw / max(abs(me['w_in'] - me['w_out']) * 1e3, 1e-9):+.0%} | {dTw:+.2f} | "
                     f"{(f'{dTw / rise:+.0%}' if abs(rise) > 0.3 else '-')} | {me['Q_water_W']:.0f} / {r['heat_absorbed_W']:.0f} | "
                     f"{'/'.join(map(str, r['status']))} |")
    if any(r["run"] == em["run"] for r in base):
        me = measured(em["run"])
        L += ["", f"El-Morsi's FLUENT model on {em['run']}: T_air_out error reflect {em['reflect_wall']['T_db_out_C'] - me['T_out']:+.2f} K, "
              f"escape {em['escape_wall']['T_db_out_C'] - me['T_out']:+.2f} K, mean of the two "
              f"{0.5 * (em['reflect_wall']['T_db_out_C'] + em['escape_wall']['T_db_out_C']) - me['T_out']:+.2f} K; "
              f"T_water_out reflect {em['reflect_wall']['water_out_C'] - me['T_water_out']:+.2f}, escape "
              f"{em['escape_wall']['water_out_C'] - me['T_water_out']:+.2f}, mean "
              f"{0.5 * (em['reflect_wall']['water_out_C'] + em['escape_wall']['water_out_C']) - me['T_water_out']:+.2f} K."]
    # dp increment
    dps = {r["run"]: r for r in base if r["preset"] == "hifi"}
    dpp = {r["run"]: r for r in base if r["preset"] == "plain"}
    rr = [f"T3-5_run{i}" for i in range(1, 5)]
    if all(k in dps for k in rr) and all(k in dpp for k in rr):
        mm = [measured(k)["dp_Pa"] for k in rr]
        hd = [dps[k]["dp_Pa"] - dps[rr[0]]["dp_Pa"] for k in rr[1:]]
        pd = [dpp[k]["dp_Pa"] - dpp[rr[0]]["dp_Pa"] for k in rr[1:]]
        L += ["", "dp increment relative to run 1 (spray-driven part; air flow also changes between runs): "
              f"measured {', '.join(f'{x - mm[0]:+.1f}' for x in mm[1:])} Pa; "
              f"hifi {', '.join(f'{x:+.1f}' for x in hd)} Pa; plain {', '.join(f'{x:+.1f}' for x in pd)} Pa."]
    L += ["", "## Spray inputs used (baseline)", "",
          "| run | Q l/s | p kPa | D32 mm | sigma_ln | bins mm | v0 m/s | cone half deg | U air m/s |", "|---|---|---|---|---|---|---|---|---|"]
    for rid in RUN_IDS:
        r = next((r for r in base if r["run"] == rid and r["preset"] == "hifi"), None)
        if r:
            s = r["spray"]
            L.append(f"| {rid} | {s['Q_l_s']:.4f} | {s['p_kPa']:.1f} | {s['D32_mm']:.2f} | {s['sigma_fit']:.2f} | "
                     f"{', '.join(f'{b:.2f}' for b in s['bins_mm'])} | {s['v0']:.2f} | {s['cone_half_deg']:.1f} | {r['inputs']['U']:.2f} |")
    sens = [r for r in results if r.get("tag") not in (None, "baseline") and not str(r.get("tag")).startswith("diag")
            and "error" not in r]
    diag = [r for r in results if str(r.get("tag")).startswith("diag") and "error" not in r]
    if sens:
        L += ["", "## Sensitivity (hifi)", "",
              "| run | variant | T_air_out | dT vs base | w_out g/kg | T_water_out | dT_w vs base | wall/bottom/top fate | status |",
              "|---|---|---|---|---|---|---|---|---|"]
        for rid in SENS_RUNS:
            b = next((r for r in base if r["run"] == rid and r["preset"] == "hifi"), None)
            if b is None:
                continue
            for r in [b] + [r for r in sens if r["run"] == rid]:
                fz = r["spray_fates"]
                L.append(f"| {rid} | {r.get('tag')} | {r['T_out']:.2f} | {r['T_out'] - b['T_out']:+.2f} | {r['w_out'] * 1e3:.3f} | "
                         f"{r['T_water_out']:.2f} | {r['T_water_out'] - b['T_water_out']:+.2f} | "
                         f"{fz['wall']:.2f}/{fz['bottom']:.2f}/{fz['top']:.2f} | {'/'.join(map(str, r['status']))} |")
    if diag:
        L += ["", "## Diagnostic (NOT blind, not a fit): near-axial cone, drops kept off the wall", "",
              "| run | variant | T_air_out (meas) | w_out g/kg (meas) | T_water_out (meas) | Q_drops W | Q_film W | wall/bottom fate |",
              "|---|---|---|---|---|---|---|---|"]
        for rid in RUN_IDS:
            me = measured(rid)
            b = next((r for r in base if r["run"] == rid and r["preset"] == "hifi"), None)
            for r in ([b] if b else []) + [r for r in diag if r["run"] == rid]:
                fz = r["spray_fates"]
                L.append(f"| {rid} | {r.get('tag')} | {r['T_out']:.2f} ({me['T_out']:.2f}) | {r['w_out'] * 1e3:.2f} ({me['w_out'] * 1e3:.2f}) | "
                         f"{r['T_water_out']:.2f} ({me['T_water_out']:.2f}) | {r['Q_drops_W']:.0f} | {r['Q_film_W']:.0f} | "
                         f"{fz['wall']:.2f}/{fz['bottom']:.2f} |")
    errs = [r for r in results if "error" in r]
    if errs:
        L += ["", "## Failures", ""] + [f"- {r['run']} {r['preset']} {r.get('tag')}: {r['error']}" for r in errs]
    L += ["", "## Closure", "", "| run | preset | tag | water residual | energy residual | spray fates wall/bottom/top/hover | momentum no. | heat to drops / film W | mean deposition z m (nozzle 1.50) | s |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        if "error" in r:
            continue
        fz = r["spray_fates"]
        L.append(f"| {r['run']} | {r['preset']} | {r.get('tag')} | {r['water_residual']:+.1e} | {r['energy_residual']:+.1e} | "
                 f"{fz['wall']:.2f}/{fz['bottom']:.2f}/{fz['top']:.2f}/{fz['hover']:.3f} | {r['momentum_number']:.2f} | "
                 f"{r['Q_drops_W']:.0f} / {r['Q_film_W']:.0f} | {r['z_deposit_mean_m']:.2f} | {r['wall_s']:.0f} |")
    wcp = HERE / "wall_check.json"
    if wcp.exists():
        L += ["", "## 1-D wall-dominated bound (wall_check.py)", "",
              "Whole 1.52 m chamber wall wetted, film at the water inlet temperature (optimistic), Gnielinski Nu/Sh "
              "with the entry factor, Stefan suction (stonelab.wall_transfer, wet=True). Q_air = air-side enthalpy "
              "change (El-Morsi's convention; ~0 for pure evaporative cooling).", "",
              "| run | T_in | T_water_in | T_air_out meas / wall bound / CFD hifi | Q_air W meas / wall bound / CFD |",
              "|---|---|---|---|---|"]
        for r in json.loads(wcp.read_text()):
            L.append(f"| {r['run']} | {r['T_in']:.2f} | {r['T_water_in']:.2f} | {r['T_out_meas']:.2f} / "
                     f"{r['T_out_wall']:.2f} / {r['T_out_cfd']:.2f} | {r['Q_air_meas']:.0f} / {r['Q_air_wall']:.0f} / "
                     f"{r['Q_air_cfd']:.0f} |")
    (HERE / "results.md").write_text("\n".join(L) + "\n")


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="all", choices=["all", "baseline", "sens", "diag", "horizontal"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--run", default=None, help="single run id (debug)")
    ap.add_argument("--preset", default=None)
    a = ap.parse_args()
    out_path = HERE / "results.json"
    prev = json.loads(out_path.read_text()) if out_path.exists() else []
    if a.report:
        report(prev)
        return
    J = jobs(a.only)
    if a.run:
        J = [j for j in J if j["run"] == a.run]
    if a.preset:
        J = [j for j in J if j["preset"] == a.preset]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        new = list(ex.map(_safe, J))
    key = lambda r: (r["run"], r["preset"], r.get("tag"))
    merged = {key(r): r for r in prev}
    merged.update({key(r): r for r in new})
    results = _jsonable(list(merged.values()))
    out_path.write_text(json.dumps(results, indent=1))
    report(results)


if __name__ == "__main__":
    main()
