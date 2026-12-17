"""CCN activation ladder for stonelab.ccn (the physics behind spray_cfd's fog_model="kohler").

    python3 run.py [--workers 6]        (--report: rebuild results.md from results.json)

Rungs:
  koehler    critical supersaturation vs dry diameter, ammonium sulfate (kappa 0.61) and NaCl (1.28), 298.15 K,
             against Rose et al. (2008) supplement tables: the AIM/Pitzer reference (AP3) and their own full
             kappa-Koehler (EH1). Plus the CCNC experiment (Rose 2008 Table 1): measured activation diameter D_a at
             five column temperature gradients, with S_eff from the instrument's calibration line fitted over 75
             runs -- our kappa-Koehler S_c(D_a) against that calibration.
  parcel     adiabatic parcel (sectional, Maxwell-Mason + Fuchs, kappa-Koehler) on Ghan et al. (2011)'s base case:
             S_max and activated fraction vs updraft 0.1-10 m/s (Fig. 3, the detailed numerical parcel model), and
             vs condensation coefficient at 0.5 m/s (Fig. 8); digitised, +-0.03 %-points / +-0.02.
  kreid      Kreidenweis et al. (2003) cloud parcel model intercomparison: droplet number at 0.5 m/s (Table 2),
             models with alpha_c = 1: 301 (Nenes) and 358 (Liu) cm^-3, Smax 0.235-0.249 %.
  bl         the subgrid argument (boundary_layer.py): can CCN activate in one pass through a cold spray drop's
             diffusive boundary layer?
Pass: koehler within 10 % of AP3 (kappa-Koehler's known accuracy for AS: -8..+5 %, Rose 2008); parcel S_max
within 0.05 %-points or 15 %, fraction within 0.05 abs.; kreid inside the alpha_c = 1 model range +-10 %.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))

from stonelab import ccn  # noqa: E402

DATA = json.loads((HERE / "data.json").read_text())
GHAN = ccn.Mode(1000.0, 0.05e-6, 2.0, 0.7)
KREID = ccn.Mode(566.0, 0.04e-6, 2.0, 0.65)       # ammonium bisulfate: kappa between letovicite 0.65 and AS 0.61
N_BINS = 200


def koehler():
    rows = []
    R = DATA["rose2008"]["kohler_model_Sc_tables"]
    for name, kappa in (("ammonium_sulfate", 0.61), ("NaCl", 1.28)):
        t = R[name]
        Ds = np.array(t["Ds_nm"]) * 1e-9
        _, sc = ccn.critical_exact(Ds / 2, kappa, 25.0)
        for k, d in enumerate(t["Ds_nm"]):
            rows.append(dict(salt=name, Ds_nm=d, Sc_pct=float(sc[k] * 100), AP3=t["AP3"][k], EH1=t["EH1"][k],
                             err_AP3=float(sc[k] * 100 / t["AP3"][k] - 1), err_EH1=float(sc[k] * 100 / t["EH1"][k] - 1)))
    ex = DATA["rose2008"]["experimental_table1_AS_Mainz"]
    exp = []
    for dT, Da, Sf, Sa in zip(ex["dT_K"], ex["Da_nm"], ex["Seff_calib_fit_pct"], ex["Seff_pct"]):
        _, sc = ccn.critical_exact(np.array([Da * 0.5e-9]), 0.61, 25.0)
        exp.append(dict(dT_K=dT, Da_nm=Da, Sc_model_pct=float(sc[0] * 100), Seff_calibration_pct=Sf, Seff_AP3_pct=Sa,
                        err_calibration=float(sc[0] * 100 / Sf - 1)))
    return rows, exp


def _parcel(args):
    kind, x = args
    t0 = time.time()
    if kind == "w":
        r = ccn.adiabatic_parcel((GHAN,), x, 279.0, 1e5, S0=-0.10, z_end=max(600.0, 60 * x), n_per_mode=N_BINS)
    elif kind == "alpha":
        r = ccn.adiabatic_parcel((GHAN,), 0.5, 279.0, 1e5, S0=-0.10, z_end=600.0, alpha_c=x, n_per_mode=N_BINS)
    else:   # kreidenweis: start 600 m, 285.2 K, 950 hPa, RH 95 %, run past cloud base (~100 m up) and S_max
        r = ccn.adiabatic_parcel((KREID,), 0.5, 285.2, 95000.0, S0=-0.05, z_end=400.0, alpha_c=x, n_per_mode=N_BINS)
    return dict(kind=kind, x=x, S_max_pct=r["S_max"] * 100, frac_rc=r["frac_rc"], frac_sc=r["frac_sc"],
                frac_rc_at_smax=r["frac_rc_at_smax"],
                N_act_sc_cm3=r["N_act_sc"] / 1e6, ok=r["success"], s=round(time.time() - t0, 1))


def run(workers):
    rows, exp = koehler()
    g3 = DATA["ghan2011"]["fig3_vs_updraft"]
    g8 = DATA["ghan2011"]["fig8_vs_condensation_coefficient_at_w0.5"]
    jobs = [("w", w) for w in g3["w_m_s"]] + [("alpha", a) for a in g8["alpha_c"]] + [("kreid", 1.0), ("kreid", 0.5),
                                                                                       ("kreid", 0.042)]
    with ProcessPoolExecutor(workers) as ex:
        par = list(ex.map(_parcel, jobs))
    ref = {("w", w): (s, f) for w, s, f in zip(g3["w_m_s"], g3["Smax_pct_numerical"], g3["frac_act_numerical"])}
    ref.update({("alpha", a): (s, f) for a, s, f in zip(g8["alpha_c"], g8["Smax_pct_numerical"], g8["frac_act_numerical"])})
    for p in par:
        if (p["kind"], p["x"]) in ref:
            s, f = ref[(p["kind"], p["x"])]
            p.update(S_ref=s, f_ref=f, dS=p["S_max_pct"] - s, df=p["frac_sc"] - f,
                     pass_=bool((abs(p["S_max_pct"] - s) <= max(0.05, 0.15 * s)) and abs(p["frac_sc"] - f) <= 0.05))
        else:
            # Kreidenweis Table 2: number per cm^3 at the initial T, p (= our per-volume count at the start)
            p.update(N_ref_alpha1=[301, 358], pass_=bool(p["x"] != 1.0 or 0.9 * 301 <= p["frac_sc"] * 566 <= 1.1 * 358))
            p["Nd_cm3"] = p["frac_sc"] * 566
            p["Nd_rc_end_cm3"] = p["frac_rc"] * 566
    from boundary_layer import exposure_table
    bl = exposure_table()
    res = dict(koehler=rows, ccnc_experiment=exp, parcel=par, boundary_layer=bl,
               koehler_pass=bool(all(abs(r["err_AP3"]) <= 0.10 for r in rows)),
               ccnc_pass=bool(all(abs(e["err_calibration"]) <= 0.10 for e in exp if e["Seff_calibration_pct"] > 0.1)))
    (HERE / "results.json").write_text(json.dumps(res, indent=1))
    return res


def report(res):
    L = ["# CCN activation ladder (stonelab.ccn)", "",
         "Generated by run.py. Data and provenance: data.json (literature PDFs in validation/literature/, gitignored).", ""]
    L += ["## kappa-Koehler critical supersaturation vs Rose et al. (2008), 298.15 K", "",
          "| salt | D_s nm | S_c ours % | AP3 (AIM reference) % | err | EH1 (their kappa-Koehler) % | err |", "|---|---|---|---|---|---|---|"]
    for r in res["koehler"]:
        if r["Ds_nm"] in (20, 30, 40, 50, 70, 100, 150, 200):
            L.append(f"| {r['salt']} | {r['Ds_nm']:.0f} | {r['Sc_pct']:.4f} | {r['AP3']:.4f} | {r['err_AP3']*100:+.1f} % | "
                     f"{r['EH1']:.4f} | {r['err_EH1']*100:+.1f} % |")
    e_ap = [abs(r["err_AP3"]) for r in res["koehler"]]
    L += ["", f"Max |err| vs AP3 over 20-200 nm, both salts: {max(e_ap)*100:.1f} % (pass <= 10 %: {res['koehler_pass']}).", "",
          "### CCNC experiment (Rose 2008 Table 1, ammonium sulfate, Mainz)", "",
          "| dT K | measured D_a nm | S_c(D_a) ours % | S_eff calibration line % | err |", "|---|---|---|---|---|"]
    for e in res["ccnc_experiment"]:
        L.append(f"| {e['dT_K']} | {e['Da_nm']} | {e['Sc_model_pct']:.3f} | {e['Seff_calibration_pct']:.3f} | {e['err_calibration']*100:+.1f} % |")
    L += ["", "The calibration line S_eff = 0.0838 dT - 0.1097 % is the instrument's supersaturation fitted over 75 runs "
          "(Rose 2008 converted each measured D_a with AP3, so this is a test of our kappa-Koehler against the measured "
          "activation diameters at the instrument's calibrated supersaturation, not an independent thermodynamic one).", ""]
    L += ["## Adiabatic parcel vs Ghan et al. (2011), Fig. 3 (numerical parcel model; digitised)", "",
          "Base case: 1000 cm^-3, r_g 0.05 um, sigma 2, kappa 0.7, 279 K, 1000 hPa, start RH 90 % (equilibrated), alpha_c 1. "
          "Activated fraction = number with critical supersaturation below S_max (frac ours); also shown: the fraction whose "
          "wet radius has passed its critical radius at the end of the run (600 m; the largest CCN are still inertially "
          "held below it) and at the moment of S_max. 200 bins.", "",
          "| w m/s | S_max ours % | Ghan % | frac ours | Ghan | r > r_c end | r > r_c at S_max | pass |", "|---|---|---|---|---|---|---|---|"]
    for p in res["parcel"]:
        if p["kind"] == "w":
            L.append(f"| {p['x']} | {p['S_max_pct']:.3f} | {p['S_ref']:.2f} | {p['frac_sc']:.3f} | {p['f_ref']:.2f} | "
                     f"{p['frac_rc']:.3f} | {p['frac_rc_at_smax']:.3f} | {'yes' if p['pass_'] else 'NO'} |")
    L += ["", "### vs condensation coefficient at 0.5 m/s (Ghan Fig. 8)", "",
          "| alpha_c | S_max ours % | Ghan % | frac ours | Ghan | pass |", "|---|---|---|---|---|---|"]
    for p in res["parcel"]:
        if p["kind"] == "alpha":
            L.append(f"| {p['x']} | {p['S_max_pct']:.3f} | {p['S_ref']:.3f} | {p['frac_sc']:.3f} | {p['f_ref']:.3f} | {'yes' if p['pass_'] else 'NO'} |")
    L += ["", "## Kreidenweis et al. (2003) parcel intercomparison (0.5 m/s, 566 cm^-3, D_g 0.08 um, sigma 2)", "",
          "Table 2: N_d = 301 (Nenes, alpha_c 1), 358 (Liu, 1), 275 (Jacobson, 0.5), 310 (Feingold, 0.042) cm^-3; "
          "S_max (Fig. 6) 0.235-0.256 % for the alpha_c >= 0.5 models. Ours, kappa 0.65 (ammonium bisulfate-like):", "",
          "| alpha_c | N_d (s_c < S_max) cm^-3 | N_d (r > r_c at 400 m) | S_max % |", "|---|---|---|---|"]
    for p in res["parcel"]:
        if p["kind"] == "kreid":
            L.append(f"| {p['x']} | {p['Nd_cm3']:.0f} | {p['Nd_rc_end_cm3']:.0f} | {p['S_max_pct']:.3f} |")
    L += ["", "## Subgrid: one pass through a cold drop's boundary layer (boundary_layer.py)", "",
          "35 C saturated gas, 20 C drop surface, kappa 0.3, impact parameter 1.2 a, pure-diffusion (1/r) profile "
          "(an upper bound on the exposure: convection thins the layer).", "",
          "| drop a um | v m/s | pass ms | CCN r_d nm | S_peak | r_end / r_c | activated in one pass |", "|---|---|---|---|---|---|---|"]
    for b in res["boundary_layer"]:
        L.append(f"| {b['a_um']:.0f} | {b['v_m_s']} | {b['t_pass_ms']:.2f} | {b['rd_nm']:.0f} | {b['S_peak']:.3f} | "
                 f"{b['frac_of_rc']:.2f} | {'yes' if b['activated'] else 'no'} |")
    L += ["", "## Reading the tables", "",
          "- **kappa-Koehler** (`ccn.critical_exact`, pure-water surface tension) reproduces Rose's own kappa-Koehler (EH1) "
          "to 0.3-1.2 % and the AIM reference (AP3) to -8.6..+4.2 % for ammonium sulfate, -2.6..+0.7 % for NaCl -- the "
          "known accuracy of a constant kappa (Rose 2008: EH1 vs AP3 -8..+5 %). Against the CCNC experiment's measured "
          "activation diameters at the calibrated supersaturation: -1..-8 % above 0.3 % S; the 0.044 % point is where the "
          "linear calibration itself departs from AP3 (0.062 %), excluded.",
          "- **Parcel** (`ccn.adiabatic_parcel`): S_max within 0.016 %-points and activated fraction within 0.01 of Ghan "
          "et al.'s numerical parcel model at every updraft 0.1-10 m/s and every condensation coefficient 0.01-1 (the "
          "digitising uncertainty is 0.03 / 0.02). The match is on the number with s_c < S_max; counting only drops "
          "already past their critical radius gives 0.02-0.06 less at the end of the run (large CCN still inertially "
          "held), much less at the S_max moment -- Ghan's figure follows the s_c count.",
          "- **Kreidenweis 2003**: 317 cm^-3 (s_c count; 305 past r_c) inside the alpha_c = 1 models' 301-358; S_max 0.260 % "
          "vs 0.235-0.249 % (kappa 0.65 assumed for the bisulfate aerosol, not given in the paper). alpha_c = 0.042: 391 "
          "cm^-3 vs Feingold's 310 -- the same direction as their Fig. 5 (Liu, Nenes +10..35 % from alpha 1 to 0.042).",
          "- **Boundary layer**: a single pass through the diffusive layer of a cold drop (S_peak 1.098 for 35 C air / 20 C "
          "drop, ~0.2 ms) carries Aitken CCN (r_d 10-20 nm, s_c 1.5-4 %) past their critical radius, but not accumulation "
          "CCN (50-100 nm reach 60-90 % of r_c). Activated in the layer, an Aitken drop survives only if the bulk stays "
          "above its S_eq (~1 % at 0.1 um): so the subgrid route adds the Aitken mode where the bulk is already "
          "supersaturated by ~1 %, which the spray stage often is (the audit). spray_cfd's fog_subgrid='mixing_line' "
          "bounds this from above (every spray cell activates at the mixing-line peak).",
          "", "No dataset with measured fog formation by mixing around cold spray drops was found; the Pi-chamber mixing-fog "
          "experiment (Chandrakar et al. 2016, data.json) is a statistically steady convection cell and is not reproduced here."]
    (HERE / "results.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    res = json.loads((HERE / "results.json").read_text()) if a.report else run(a.workers)
    report(res)
    print((HERE / "results.md").read_text())
