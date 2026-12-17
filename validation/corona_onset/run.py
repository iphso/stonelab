"""Corona onset: Peek (StoneLab's default) against the ionization-integral
criterion (stonelab.corona_onset, onset_model="ionization"), blind, on every
case in data.json; then the clean V-I above onset where the data have one.

Predictions are BLIND: no constant is fitted to any case here.
  peek        ehd.peek_onset_field(r, delta), delta = N / N(20 C, 1 atm) -- exactly what StoneLab's
              default solvers use (curvature radius = wire radius / needle tip radius).
  ionization  corona_onset.onset on the case's analytic Laplace field profile, Morrow-Lowke
              alpha/eta, K = ln 1e4 (positive), gamma = 1e-4 (negative), humidity="mixture".
Sensitivities: humidity "none" / "iec", Pedersen's quadratic alpha_eff.
Gas: N = p / k T with water vapour included; RH -> absolute humidity with corona_air.
Cases without humidity data are run dry.

Geometry: coaxial (wire in tube; R = None -> 1000 r0, the onset field does not depend on R once
the ionization zone is inside it), hyperboloid point-plane (exact on-axis field).

Run: WCK_THREADS=4 python3 run.py      (writes results.json, results.md)
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from stonelab import corona_air, corona_onset as co  # noqa: E402
from stonelab.ehd import coaxial_kaptsov, peek_onset_field  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

THRESHOLD_GROUPS = ("peek_dc_radius", "peek_dc_density", "whitehead_dc_field", "peek_ac_parallel", "needle")
FITTED_GROUPS = ("fitted_V0", "nouri_humidity")
VARIANTS = {
    "ionization": dict(),
    "ion_humid_none": dict(humidity="none"),
    "ion_humid_iec": dict(humidity="iec"),
    "ion_pedersen": dict(model="pedersen"),
}


def gas_of(c):
    ah = corona_air.absolute_humidity(c["T_C"], c["rh"]) if c.get("rh") else 0.0
    return co.GasState.from_TP(c["T_C"], c["p_Pa"], ah)


def profile_of(c):
    g = c["geometry"]
    if g["kind"] == "coaxial":
        R = g["R"] if g.get("R") else 1e3 * g["r0"]
        return co.coaxial_profile(g["r0"], R), g["r0"]
    if g["kind"] == "hyperboloid":
        return co.hyperboloid_profile(g["r_tip"], g["d"]), g["r_tip"]
    raise ValueError(g["kind"])


def predict(c):
    gas = gas_of(c)
    prof, rc = profile_of(c)
    Epk = peek_onset_field(rc, gas.rel_density)
    out = dict(peek=dict(E=Epk, V=Epk / prof.E1[0]))
    for name, kw in VARIANTS.items():
        r = co.onset(prof, gas, c["polarity"], **kw)
        out[name] = dict(E=r.surface_field, V=r.voltage, xc=r.ionization_length)
    meas = c.get("V_on_kV")
    if meas is not None:
        m, key = meas * 1e3, "V"
    else:
        m, key = c["E_on_kV_cm"] * 1e5, "E"
    err = {k: (v[key] - m) / m * 100 for k, v in out.items()}
    return dict(id=c["id"], group=c["group"], polarity=c["polarity"], measured=m, quantity=key,
                abs_humidity=gas.abs_humidity, rel_density=gas.rel_density,
                pred={k: v[key] for k, v in out.items()}, err_pct=err, xc_mm=out["ionization"]["xc"] * 1e3, rc_mm=rc * 1e3,
                anomalous=bool(c.get("anomalous")))


def stats(rows, k):
    e = np.array([r["err_pct"][k] for r in rows])
    return dict(n=len(e), mean=float(e.mean()), mae=float(np.abs(e).mean()), rms=float(np.sqrt((e ** 2).mean())),
                max_abs=float(np.abs(e).max()))


def humidity_trends(rows):
    """Measured vs predicted change of onset with humidity (Nouri 10 -> 90 % RH; Fu 7 -> 50/90 %)."""
    out = {}
    for pol in (+1, -1):
        rr = sorted([r for r in rows if r["group"] == "nouri_humidity" and r["polarity"] == pol],
                    key=lambda r: r["abs_humidity"])
        lo, hi = rr[0], [r for r in rr if r["id"].startswith("nouri_1W_rh90")][0]
        out[f"nouri_{pol:+d}_rh10_to_90"] = {k: (hi[k2] if k == "meas" else hi["pred"][k]) /
                                              (lo[k2] if k == "meas" else lo["pred"][k]) - 1
                                              for k, k2 in [("meas", "measured")] + [(v, None) for v in
                                                                                    ["peek", *VARIANTS]]}
    fu = {r["id"]: r for r in rows if r["group"] == "needle"}
    for wet in ("fu_wet_rh50", "fu_wet_rh90"):
        out[f"fu_dry_to_{wet[3:]}"] = {"meas": fu[wet]["measured"] / fu["fu_dry_rh7"]["measured"] - 1,
                                       **{k: fu[wet]["pred"][k] / fu["fu_dry_rh7"]["pred"][k] - 1
                                          for k in ["peek", *VARIANTS]}}
    return out


def vi_check():
    """Clean coaxial V-I (Kaptsov, exact) with each onset, blind mobility, vs Luebbert's measured curves."""
    d = json.loads((HERE.parent / "luebbert2012" / "data.json").read_text())
    mu = corona_air.ion_mobility(+1, T_C=20.0, rh=50.0)
    gas = co.GasState.from_TP(20.0, 101325.0, 0.0)
    res = {}
    for name, (r0, R, U, I, L, Umin) in {
        "luebbert_batch": (0.1e-3, 0.1, d["fig_8_7_1_clean_VI_batch"]["U_kV"], d["fig_8_7_1_clean_VI_batch"]["i_uA_per_m"],
                           1.0, 9.0),
        "luebbert_cont": (0.5e-3, 0.05, d["fig_8_8_3_continuous_VI"]["clean_measured"]["U_kV"],
                          d["fig_8_8_3_continuous_VI"]["clean_measured"]["I_uA"], 0.362, 8.0)}.items():
        U, I = np.array(U), np.array(I)
        E_on = {"peek": peek_onset_field(r0), "ionization": co.cylinder_onset_field(r0, gas, +1, R=R),
                "measured_onset": (8.0e3 if name == "luebbert_batch" else 7.4e3) / (r0 * np.log(R / r0))}
        sel = U >= Umin
        row = dict(mobility=mu, L_m=L, n=int(sel.sum()))
        for k, E in E_on.items():
            Ip = np.array([coaxial_kaptsov(u * 1e3, r0, R, E, mu)[0] * L * 1e6 for u in U])
            e = (Ip[sel] - I[sel]) / I[sel]
            # Townsend form fitted the way experimenters do: I/U linear in U over the measured range
            ok = sel & (Ip > 0)
            A = np.polyfit(U[ok], Ip[ok] / U[ok], 1) if ok.sum() > 2 else [np.nan, np.nan]
            row[k] = dict(V_on_kV=E * r0 * np.log(R / r0) / 1e3, rms_pct=float(np.sqrt(np.mean(e ** 2)) * 100),
                          mean_pct=float(np.mean(e) * 100), townsend_V0_kV=float(-A[1] / A[0]),
                          err_at={f"{u:g}": float((np.interp(u, U, Ip) - np.interp(u, U, I)) / np.interp(u, U, I) * 100)
                                  for u in ([10, 12, 15, 20] if name == "luebbert_batch" else [12.5, 15.5, 18.5, 20.5])
                                  if U.min() <= u <= U.max()})
        A = np.polyfit(U[sel], I[sel] / U[sel], 1)
        row["measured_townsend_V0_kV"] = float(-A[1] / A[0])
        res[name] = row
    return res


def fmt(x, nd=2):
    return f"{x:.{nd}f}"


def report(rows, trends, vi):
    R = dict(cases=rows, trends=trends, vi=vi, stats={})
    groups = {"threshold onset (visual / first current)": THRESHOLD_GROUPS, "fitted V0 (I-V law intercept)": FITTED_GROUPS}
    md = ["# Corona onset: Peek vs ionization-integral criterion (blind)", "",
          "Data: `data.json` (built by `extract_data.py`; source table / figure / page on every case). Model: "
          "`run.py` docstring. Errors are (pred - meas)/meas in %, on V_on (or on the surface field where the source "
          "gives a field). `ionization` = Morrow-Lowke alpha/eta, K = ln 1e4, gamma = 1e-4, humidity 'mixture'.", "",
          "## Summary statistics", "",
          "| set | n | Peek mean | Peek MAE | Peek rms | ionization mean | ionization MAE | ionization rms | ion. humid none rms | ion. humid IEC rms | ion. Pedersen rms |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    sets = {"all threshold": [r for r in rows if r["group"] in THRESHOLD_GROUPS]}
    for g in THRESHOLD_GROUPS + FITTED_GROUPS:
        sets[g] = [r for r in rows if r["group"] == g and not r["anomalous"]]
    sets["d.c. wires, r <= 1.2 mm, delta = 1 (StoneLab range)"] = [
        r for r in sets["all threshold"] if r["group"] in ("peek_dc_radius", "whitehead_dc_field") and r["rc_mm"] <= 1.2]
    for pol in (+1, -1):
        sets[f"d.c. wires + density, polarity {pol:+d}"] = [
            r for r in sets["all threshold"] if r["group"] in ("peek_dc_radius", "whitehead_dc_field", "peek_dc_density")
            and r["polarity"] == pol]
    sets["all fitted V0"] = [r for r in rows if r["group"] in FITTED_GROUPS and not r["anomalous"]]
    for name, rr in sets.items():
        if not rr:
            continue
        s = {k: stats(rr, k) for k in ["peek", *VARIANTS]}
        R["stats"][name] = s
        md.append(f"| {name} | {len(rr)} | {fmt(s['peek']['mean'], 1)} | {fmt(s['peek']['mae'], 1)} | "
                  f"{fmt(s['peek']['rms'], 1)} | {fmt(s['ionization']['mean'], 1)} | {fmt(s['ionization']['mae'], 1)} | "
                  f"{fmt(s['ionization']['rms'], 1)} | {fmt(s['ion_humid_none']['rms'], 1)} | "
                  f"{fmt(s['ion_humid_iec']['rms'], 1)} | {fmt(s['ion_pedersen']['rms'], 1)} |")
    md += ["", "## Every case", "",
           "| case | group | pol | measured | Peek | err % | ionization | err % | x_c mm | h g/m3 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        u, sc = ("kV", 1e-3) if r["quantity"] == "V" else ("MV/m", 1e-6)
        md.append(f"| {r['id']}{' (anomalous)' if r['anomalous'] else ''} | {r['group']} | {r['polarity']:+d} | "
                  f"{r['measured'] * sc:.3g} {u} | {r['pred']['peek'] * sc:.3g} | {r['err_pct']['peek']:+.1f} | "
                  f"{r['pred']['ionization'] * sc:.3g} | {r['err_pct']['ionization']:+.1f} | {r['xc_mm']:.3g} | "
                  f"{r['abs_humidity']:.1f} |")
    md += ["", "## Humidity trends (relative change of onset)", "",
           "| trend | measured | Peek | ionization (mixture) | humid none | humid IEC | Pedersen |", "|---|---|---|---|---|---|---|"]
    for k, v in trends.items():
        md.append(f"| {k} | {v['meas'] * 100:+.1f} % | {v['peek'] * 100:+.1f} % | {v['ionization'] * 100:+.1f} % | "
                  f"{v['ion_humid_none'] * 100:+.1f} % | {v['ion_humid_iec'] * 100:+.1f} % | {v['ion_pedersen'] * 100:+.1f} % |")
    md += ["", "## Clean V-I above onset (Luebbert, exact coaxial Kaptsov, blind mobility corona_air +, 20 C, 50 % RH)", "",
           "| rig | onset used | V_on kV | rms err | mean err | errors at U (kV) | Townsend V0 of the model curve kV |",
           "|---|---|---|---|---|---|---|"]
    for name, row in vi.items():
        for k in ("peek", "ionization", "measured_onset"):
            x = row[k]
            md.append(f"| {name} (n={row['n']}) | {k} | {x['V_on_kV']:.2f} | {x['rms_pct']:.1f} % | {x['mean_pct']:+.1f} % | "
                      + ", ".join(f"{u}: {e:+.0f} %" for u, e in x["err_at"].items()) + f" | {x['townsend_V0_kV']:.2f} |")
        md.append(f"| {name} | measured Townsend V0 (fit of I/U vs U) | {row['measured_townsend_V0_kV']:.2f} | | | | |")
    (HERE / "results.json").write_text(json.dumps(R, indent=1))
    return md


NOTES = """## Notes

**Observables.** Two kinds of "onset" are in the data and they are not the same number.
*Threshold* onsets (Peek's and Whitehead/Farwell's visual d.c. corona, Fu's first current) are the
self-sustaining threshold the criterion predicts. *Fitted V0* (Luebbert, Ait Said, Nouri) is the
voltage-axis intercept of an I-V law fitted above onset; on Luebbert's batch rig the measured curve's own
Townsend V0 (8.61 kV) differs from the onset fitted with Eq. 5.1-16 (8.0 kV) by 7 %, so this class carries
an extra +-10 % of definition before any model error.

**What the criterion does.** On independent d.c. wire data (Whitehead & Brown, Farwell; not used for any
fit here or by Peek) the blind criterion is high by +6.6 % mean (positive +7...+10 %, negative +2...+8 %);
Peek's law, an empirical fit to essentially this generation of data, is +2 %. On Peek's own d.c. table
the criterion is unbiased (mean 0.0 %, rms 5.8 %) against Peek's -4.7 % / 9.4 %, which is dominated by
the 38 um wire where Peek is -24.5 % and the criterion -13 %. Pressure (Peek Table III, delta 1 ... 0.08):
the criterion follows the density dependence with a +3.5 % offset (Peek -0.9 %); at delta = 0.082 both
over-predict (+9 / +14 %). Polarity: the criterion puts negative 1-3 % below positive; the d.c. data have
the two equal (Peek) or negative 2-7 % ABOVE positive (Whitehead & Brown), so the gamma = 1/Q negative form
does not capture the polarity split -- it is within the scatter of the two labs (Farwell vs W&B differ by 5 %).

**Humidity.** No model reproduces the measured humidity trends: Nouri's Townsend V0 falls 29-31 % from 10 to
90 % RH at 22 C (0.3 -> 1.6 mol % water), Fu's corona voltage falls 13.5 % from 7 % to 50/90 % RH at 70 C.
The physics of water in the ionization zone (`mixture`) gives -0.4 % and -2.4/-4.5 %; the IEC sphere-gap
correction (`iec`) gives the wrong sign (+3 %, +19/+37 %). A 30 % change from 1 mol % water cannot be
ionization chemistry; it is the I-V fitting (Nouri's mobility changes with RH too) and, at high RH,
surface water on the electrode (the explanation Fu give). The criterion therefore treats humidity as a
small density/ionization effect and nothing more.

**Needle (Fu).** The hyperboloid model of the 150 um needle tip needs 7.2 kV; the first current was
measured at -5.2 kV (dry, a coarse voltage step). Peek's sphere rupture-gradient law (1920, Eq. 28:
27.2 delta (1 + 0.54 / sqrt(delta r)) kV/cm, r in cm) gives ~7.0 kV on the same tip field, close to the criterion;
StoneLab's Peek-cylinder law on the tip radius (5.1 kV) agrees with the measurement only because a cylinder
law on a point is wrong by about the same factor as the measurement is low. The tip geometry (150 um is
"curvature", not a measured tip radius; 1.2 mm shank; cross-needle neighbours; wall curvature) is the
weakest input of all cases.

**Clean V-I.** With the blind mobility, a higher onset lowers the Kaptsov current near onset: on Luebbert's
batch rig (+16 % onset) the criterion's V-I is worse than Peek's (rms 42 % vs 22 %; 4 % low at 20 kV);
with the measured onset the rms is 11 %. Above ~2 V_on the onset no longer matters (slope set by mobility).
The anomalous 1 mm wire (measured 7.4 kV = 3.2 MV/m surface field, at the uniform-field strength) is out of
reach of any onset criterion for a smooth wire (Peek 17.0, criterion 17.8 kV).

**Remaining gaps.** (1) Positive-polarity bias +5-9 % on independent thin-wire
data: Q = 1e4 (Lowke & D'Alessandro) is the literature constant; Q ~ 3e3 would remove the bias but would be
a fit. (2) Negative polarity uses an effective gamma = 1/Q, not a cathode-material / photoemission model.
(3) Water: per-molecule H2O ionization from Raizer's Townsend constants (valid above 150 V/cm/Torr, frozen
below), attachment equal to air's -- no evaluated H2O swarm set (BOLSIG+ / LXCat) is used. (4) Humid-air
data at saturation are contaminated by fog / wet electrodes in both rigs.
"""


def main():
    data = json.loads((HERE / "data.json").read_text())
    rows = [predict(c) for c in data["cases"]]
    trends = humidity_trends(rows)
    vi = vi_check()
    md = report(rows, trends, vi)
    (HERE / "results.md").write_text("\n".join(md) + "\n\n" + NOTES)
    print("\n".join(md[:20]))


if __name__ == "__main__":
    main()
