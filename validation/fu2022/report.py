"""results.json + results.md from run.py's caches (cache/vi.json, cache/coll.json). See run.py's docstring."""
from __future__ import annotations

import json

import numpy as np

import run as R

HERE = R.HERE


def gm(ratios):
    r = np.asarray([x for x in ratios if x > 0], float)
    return float(np.exp(np.mean(np.log(r)))) if len(r) else float("nan")


def pct(p, m):
    return f"{(p / m - 1) * 100:+.0f} %" if m > 0 else "--"


def vi_rows(vi, rh, variants):
    c = R.DATA["fig6_VI"]["curves"][str(rh)] if str(rh) in R.DATA["fig6_VI"]["curves"] else None
    out = []
    for V in R.vi_voltages(rh):
        meas = None if c is None else c["I_mA"][c["V_kV"].index(V)]
        out.append(dict(V_kV=V, meas=meas, **{v: vi["I"][f"{rh}|{v}|{V}"]["I_mA"] for v in variants},
                        converged=all(vi["I"][f"{rh}|{v}|{V}"]["converged"] for v in variants)))
    return out


def vi_summary(vi):
    s = {}
    for rh in R.RH_VI:
        rows = vi_rows(vi, rh, R.VARIANTS)
        lit = [r for r in rows if r["meas"] > 0]
        hi = [r for r in lit if r["V_kV"] <= -12]
        s[str(rh)] = dict(
            onset_kV={v: vi["onset_kV"][f"{rh}|{v}"] for v in R.VARIANTS},
            onset_measured_kV=R.ONSET_MEASURED_KV[rh],
            gm={v: gm([r[v] / r["meas"] for r in lit]) for v in R.VARIANTS},
            gm_12kV_up={v: gm([r[v] / r["meas"] for r in hi]) for v in R.VARIANTS},
            err_range_12kV_up={v: [min(r[v] / r["meas"] - 1 for r in hi), max(r[v] / r["meas"] - 1 for r in hi)]
                               for v in R.VARIANTS},
            zero_current_points={v: sum(1 for r in lit if r[v] == 0) for v in R.VARIANTS},
            all_converged=all(r["converged"] for r in rows))
    i16 = {rh: {v: vi["I"][f"{rh}|{v}|-16.0"]["I_mA"] for v in R.VARIANTS} for rh in R.RH_VI}
    m16 = {rh: R.DATA["fig6_VI"]["curves"][str(rh)]["I_mA"][R.DATA["fig6_VI"]["curves"][str(rh)]["V_kV"].index(-16.0)]
           for rh in R.RH_VI}
    s["trend_16kV"] = {str(rh): dict(measured=m16[rh] / m16[7], **{v: i16[rh][v] / i16[7][v] for v in R.VARIANTS})
                       for rh in R.RH_VI[1:]}
    return s


def coll_summary(vi, coll):
    out = dict(current={}, dilute={}, c_implied={}, heavy={})
    der = R.DATA["derived_current_during_collection"]["by_velocity"]
    for U in R.VELOCITIES:
        d = der[str(U)]
        out["current"][str(U)] = [dict(V_kV=V, measured=I, model=vi["I"][f"{R.RH_COLL}|sphere8|{V}"]["I_mA"],
                                       ionization=vi["I"][f"{R.RH_COLL}|ionization|{V}"]["I_mA"],
                                       onset_informed=vi["I"][f"{R.RH_COLL}|onset_informed|{V}"]["I_mA"])
                                  for V, I in zip(d["V_kV"], d["I_mA"])]
    if coll is None:
        return out
    f7 = R.DATA["fig7_collection"]
    for U in R.VELOCITIES:
        Q = U * np.pi * R.R_TUBE ** 2
        N = f7["N_kg_h"][str(U)]
        eta = {}
        for V in R.V_COLL_KV:
            run = coll["runs"][f"dilute|{U}|{V}"]
            col, w, mo = np.array(run["collected_frac"]), np.array(run["mass_frac"]), np.array(run["mmd_of"])
            eta[V] = {str(m): float(np.sum((w * col)[mo == m]) / np.sum(w[mo == m])) for m in R.MMD_UM}
            eta[V]["current_mA"] = run["current_mA"]
        out["dilute"][str(U)] = eta
        ci = {}
        for m in R.MMD_UM:
            ci[str(m)] = {}
            for V, n in zip(f7["V_kV"][1:], N[1:]):
                de = eta[V][str(m)] - eta[0][str(m)]
                ci[str(m)][str(V)] = float((n - N[0]) / (de * Q * 3.6)) if de > 0 else None   # g/m^3
        out["c_implied"][str(U)] = ci
    for k, run in coll["runs"].items():
        if not k.startswith("heavy"):
            continue
        _, U, V, m = k.split("|")
        Q = float(U) * np.pi * R.R_TUBE ** 2
        col, w = np.array(run["collected_frac"]), np.array(run["mass_frac"])
        e = float(np.sum(w * col))
        e0 = out["dilute"][U][0][m]
        out["heavy"][k] = dict(U=float(U), V_kV=int(V), mmd=float(m), collected=e, current_mA=run["current_mA"],
                               clean_current_mA=run["clean_current_mA"], converged=run["converged"],
                               dN_kg_h=float((e - e0) * R.HEAVY["lwc"] * 1e-3 * Q * 3600),
                               fog_in_kg_h=float(R.HEAVY["lwc"] * 1e-3 * Q * 3600))
    return out


def write():
    vi = json.loads((R.CACHE / "vi.json").read_text())
    cp = R.CACHE / "coll.json"
    coll = json.loads(cp.read_text()) if cp.exists() else None
    S = vi_summary(vi)
    C = coll_summary(vi, coll)
    res = dict(geometry=dict(R_tube=R.R_TUBE, rod_radius=R.ROD_R, needle_length=R.NEEDLE_L, needle_radius=R.NEEDLE_R,
                             tip_radius=R.TIP_R, gap=R.GAP, n_needles=R.N_NEEDLES, rows=R.N_ROWS, row_pitch=R.ROW_PITCH,
                             R_cell=R.R_CELL),
               gas=vi["gas"], vi=S, collection=C, match=None if coll is None else coll["match"], old_run=R.OLD_RUN)
    (HERE / "results.json").write_text(json.dumps(res, indent=1, default=float))
    md = []
    a = md.append
    a("# Fu et al. (2022) needle-cylinder ESP: StoneLab-only blind validation")
    a("")
    a("Generated by `run.py` / `report.py`; commentary at the end. Models: `run.py` docstring. "
      "Data: `data.json` (`extract_data.py`). Old run = the device-based run this replaces "
      "(2026-10-25, not public), quoted, not re-run.")
    a("")
    a("## Geometry modelled")
    a("")
    a(f"| item | value |\n|---|---|\n| tube (grounded) | {R.R_TUBE * 2e3:.0f} mm ID |\n"
      f"| rod | {R.ROD_R * 2e3:.0f} mm, at the needle potential |\n"
      f"| needles | {R.N_NEEDLES}, {R.NEEDLE_R * 2e3:.1f} mm shank, {R.NEEDLE_L * 1e3:.0f} mm long, tip {R.TIP_R * 1e6:.0f} um |\n"
      f"| tip to wall | {R.GAP * 1e3:.0f} mm |\n"
      f"| V-I | NeedlePlaneCell x {R.N_NEEDLES}: support sphere 8 mm (primary) / 4 mm / plane; lateral ground at {R.R_CELL * 1e3:.0f} mm |\n"
      f"| collection | SpikedRodSection: {R.N_ROWS} rows at {R.ROW_PITCH * 1e3:.0f} mm (active {R.ACTIVE_L:.2f} m), fin edge at "
      f"{(R.ROD_R + R.NEEDLE_L) * 1e3:.0f} mm, onset_scale matched to the needle array's clean current |")
    a("")
    a("## 1. Corona onset (kV)")
    a("")
    a("| RH | measured | Peek, sphere 8 mm | Peek, sphere 4 mm | Peek, plane | ionization criterion, sphere 8 mm |")
    a("|---|---|---|---|---|---|")
    for rh in R.RH_VI:
        o = S[str(rh)]["onset_kV"]
        m = S[str(rh)]["onset_measured_kV"]
        a(f"| {rh} % | {m:.1f} | {o['sphere8']:.2f} ({pct(o['sphere8'], m)}) | {o['sphere4']:.2f} | {o['plane']:.2f} | "
          f"{o['ionization']:.2f} ({pct(o['ionization'], m)}) |")
    a("")
    a(f"Old run: {R.OLD_RUN['onset_kV']:.2f} kV (Peek, sphere 8 mm) at every RH.")
    a("")
    a("## 2. V-I (Fig. 6: 70 C, 0.72 m/s, negative)")
    for rh in R.RH_VI:
        g = vi["gas"][str(rh)]
        a("")
        a(f"### RH {rh} % (mobility {g['mobility'] * 1e4:.3f} cm^2/Vs cluster_blanc, {g['mobility_nouri_fit'] * 1e4:.3f} "
          f"nouri_fit; AH {g['abs_humidity']:.0f} g/m^3)")
        a("")
        a("| V (kV) | measured (mA) | blind: sphere 8 mm | err | 4 mm / plane | ionization onset | err | nouri_fit mobility | "
          "onset-informed (diagnostic) | err |")
        a("|---|---|---|---|---|---|---|---|---|---|")
        for r in vi_rows(vi, rh, R.VARIANTS):
            m = r["meas"]
            a(f"| {r['V_kV']:g} | {m:.3f} | {r['sphere8']:.3f} | {pct(r['sphere8'], m)} | {r['sphere4']:.3f} / {r['plane']:.3f} | "
              f"{r['ionization']:.3f} | {pct(r['ionization'], m)} | {r['nouri_fit']:.3f} | {r['onset_informed']:.3f} | "
              f"{pct(r['onset_informed'], m)} |")
    a("")
    a("### Summary: geometric-mean predicted / measured over the points with current")
    a("")
    a("| RH | blind sphere 8 mm (old run) | from -12 kV: range | ionization onset | from -12 kV: range | "
      "nouri_fit | onset-informed (old run) |")
    a("|---|---|---|---|---|---|---|")
    for rh in R.RH_VI:
        s = S[str(rh)]
        e, ei = s["err_range_12kV_up"]["sphere8"], s["err_range_12kV_up"]["ionization"]
        a(f"| {rh} % | {s['gm']['sphere8']:.2f} ({R.OLD_RUN['gm_blind'][rh]:.2f}) | {e[0] * 100:+.0f}..{e[1] * 100:+.0f} % | "
          f"{s['gm']['ionization']:.2f} | {ei[0] * 100:+.0f}..{ei[1] * 100:+.0f} % | {s['gm']['nouri_fit']:.2f} | "
          f"{s['gm']['onset_informed']:.2f} ({R.OLD_RUN['gm_onset_informed'][rh]:.2f}) |")
    a("")
    a("Humidity trend at -16 kV (current relative to RH 7 %):")
    a("")
    a("| RH | measured | blind | ionization | nouri_fit | old run (blind) |")
    a("|---|---|---|---|---|---|")
    for rh in R.RH_VI[1:]:
        t = S["trend_16kV"][str(rh)]
        a(f"| {rh} % | {t['measured']:.2f} | {t['sphere8']:.2f} | {t['ionization']:.2f} | {t['nouri_fit']:.2f} | "
          f"{R.OLD_RUN['trend_16kV'][rh]:.2f} |")
    a("")
    a("Breakdown (measured ~20 / 24 / 26 kV) is not predicted: no sparkover model.")
    a("")
    a("## 3. Current during the collection runs (RH 67 %, fog present; measured = Eq. 3 from Figs. 7 + 13)")
    a("")
    a("| U (m/s) | V (kV) | measured (mA) | blind clean | err | ionization clean | err | onset-informed | old run clean |")
    a("|---|---|---|---|---|---|---|---|---|")
    for U in R.VELOCITIES:
        for r in C["current"][str(U)]:
            a(f"| {U} | {r['V_kV']} | {r['measured']:.3f} | {r['model']:.3f} | {pct(r['model'], r['measured'])} | "
              f"{r['ionization']:.3f} | {pct(r['ionization'], r['measured'])} | {r['onset_informed']:.3f} | "
              f"{R.OLD_RUN['coll_clean_mA'][r['V_kV']]:.3f} |")
    if coll is not None:
        a("")
        a("## 4. Collection (Fig. 7: 70 C, RH 67 %)")
        a("")
        a("Section closure (onset_scale giving the clean SpikedRodSection the needle array's current): " +
          ", ".join(f"{V} kV: {m['onset_scale']:.3f} ({m['I_section_mA']:.3f} mA)" for V, m in coll["match"].items()))
        a("")
        a(f"### Dilute fog ({R.DILUTE_G_M3} g/m^3 per MMD): mass fraction collected on the wall, by MMD 2 / 5 / 10 um")
        a("")
        a("| U (m/s) | " + " | ".join(f"{V} kV" for V in R.V_COLL_KV) + " |")
        a("|---|" + "---|" * len(R.V_COLL_KV))
        for U in R.VELOCITIES:
            e = C["dilute"][str(U)]
            a(f"| {U} | " + " | ".join(" / ".join(f"{e[V][str(m)]:.3f}" for m in R.MMD_UM) for V in R.V_COLL_KV) + " |")
        a("")
        a("### Inlet fog each measured increment N(V) - N(0) would need (g/m^3), = dN / (Q (eta(V) - eta(0)))")
        a("")
        a("A model that captures the voltage dependence gives one value per velocity. Measured increments: "
          + "; ".join(f"{U} m/s " + " / ".join(f"{n - R.DATA['fig7_collection']['N_kg_h'][str(U)][0]:.2f}"
                                                for n in R.DATA['fig7_collection']['N_kg_h'][str(U)][1:])
                      for U in R.VELOCITIES) + " kg/h.")
        a("")
        a("| U (m/s) | MMD (um) | " + " | ".join(f"{V} kV" for V in R.V_COLL_KV[1:]) + " | max/min | old run range |")
        a("|---|---|" + "---|" * (len(R.V_COLL_KV) + 1))
        for U in R.VELOCITIES:
            for m in R.MMD_UM:
                c = C["c_implied"][str(U)][str(m)]
                v = [c[str(V)] for V in R.V_COLL_KV[1:]]
                ok = [x for x in v if x]
                a(f"| {U} | {m:g} | " + " | ".join(f"{x:.1f}" if x else "--" for x in v) +
                  f" | {max(ok) / min(ok):.2f} | {R.OLD_RUN['c_implied'][U][0]}-{R.OLD_RUN['c_implied'][U][1]} |")
        if C["heavy"]:
            a("")
            a(f"### Heavy fog ({R.HEAVY['lwc']:g} g/m^3, the order the paper's mass balance needs at 0.72 m/s)")
            a("")
            a("| U | V (kV) | MMD (um) | collected | dN model (kg/h) | fog in (kg/h) | dN measured | current (mA) | clean | "
              "measured current |")
            a("|---|---|---|---|---|---|---|---|---|---|")
            for k, h in sorted(C["heavy"].items(), key=lambda kv: (kv[1]["mmd"], -kv[1]["V_kV"])):
                N = R.DATA["fig7_collection"]["N_kg_h"][str(h["U"])]
                dm = N[R.DATA["fig7_collection"]["V_kV"].index(h["V_kV"])] - N[0]
                d = R.DATA["derived_current_during_collection"]["by_velocity"][str(h["U"])]
                Im = d["I_mA"][d["V_kV"].index(h["V_kV"])]
                a(f"| {h['U']} | {h['V_kV']} | {h['mmd']:g} | {h['collected']:.3f} | {h['dN_kg_h']:.2f} | {h['fog_in_kg_h']:.2f} | "
                  f"{dm:.2f} | {h['current_mA']:.3f} | {h['clean_current_mA']:.3f} | {Im:.3f} |"
                  + ("" if h["converged"] else " (not converged)"))
    a("")
    (HERE / "results.md").write_text("\n".join(md) + "\n" + NOTES)
    print("\n".join(md))


NOTES = """
## 5. Reading the tables (2026-12-16)

**What changed from the old run.** Nothing device-specific is left: the needle cell is
`ehd_particles.NeedlePlaneCell` (the same geometry the old run hand-built from the same primitives), the
collection surrogate is the generic `SpikedRodSection` (rod plus one fin per needle row) in place of a
device collector, and the physics options are named here instead of read from a device's tier settings
(the mobility model is the same, `cluster_blanc`). Two grid fixes went into the primitives: the tip apex
sits on a face (`graded_faces(pins=...)`) and the support surface is resolved, which removed a +-7 %
grid jitter of the needle onset; the blind onset moved 3.30 -> 3.37 kV, and the V-I geometric means
reproduce the old run's to two decimals (1.41 / 1.21 / 1.05). Nothing is fitted to the data; the
onset-informed column is a diagnostic that uses the measured onset (here 5.2 kV at RH 7 %, 4.5 kV wet;
the old run used 4.5 kV everywhere, hence 1.02 vs 1.15 at RH 7 %).

**V-I, blind (Peek onset).** Current is high near onset because Peek's law on a 150 um tip puts the onset
at 3.4 kV against 5.2 / 4.5 kV measured (-35 / -25 %). From -12 kV on, the error is +13..+38 % at RH 7 %,
+4..+23 % at RH 50 % and -14..+12 % at RH 90 %. The humidity trend at -16 kV (0.61 / 0.45 of the RH 7 %
current, measured 0.66 / 0.54) is slightly too steep; the fitted `nouri_fit` mobility (out of its 22 C,
<= 16 g/m^3 range here) gets it badly wrong (0.78 / 0.78), as in the old run.

**V-I with the ionization-integral onset (blind, StoneLab's `onset_model="ionization"`).** On the needle
cell's own Laplace field the Morrow-Lowke criterion gives 5.25 kV dry (measured 5.2, +1 %) and 5.1 / 5.0 kV
wet (measured 4.5, +14 / +11 %). (The hyperboloid model in validation/corona_onset, without the rod,
needed 7.2 kV.) With it the RH 7 % curve is within -3..+12 % at every point, RH 50 % within -8..0 %, and
RH 90 % -21..-15 % from -12 kV (geometric means 1.02 / 0.94 / 0.85). It is no better at high humidity,
where the measured onset falls 0.7 kV with humidity (surface water on the tips, Fu's explanation) and the
criterion treats water only as a gas. Which onset is "right" here is decided by one rig; the criterion is
the physically based one and is blind, Peek is StoneLab's default.

**Current during the collection runs.** The currents Fu's Eq. 3 implies (RH 67 %, fog present) sit 10-36 %
below the blind clean model at 0.72 m/s and within -12..+29 % at the higher velocities; the ionization
onset puts 0.72 m/s within 2 % and the others 3-22 % low. The old run's clean current (Nouri-fit mobility)
was 26-75 % high. At 100 g/m^3 of 5 um fog the model's quenched current (0.20 / 0.75 / 1.86 mA at
-12 / -16 / -22 kV) brackets the measured 0.40 / 0.89 / 1.98 mA from below; 2 um fog at that load quenches
the corona outright below -22 kV, which the measured currents rule out.

**Collection.** As in the old run, and for the same reason, the data cannot test the collection physics:
with the needle array's current every fog class of 2 um MMD and above is collected to 94-99 % from -12 kV
at every velocity, and nothing is collected at 0 kV (no inertial or turbulent deposition of these drops
in 0.9 m: the 0 kV catch is wall condensation, validation/wall_transfer). The predicted increment is then
the fog inflow, flat in voltage, while the measured increments rise with voltage (most at high velocity).
The fog concentration each measured increment needs is 54-63 g/m^3 at 0.72 m/s (+-9 % across voltage) but
7-41 g/m^3 at the higher velocities with a 2-3x spread across voltage, and falls with velocity far
faster than a fixed fog source (c ~ 1/U) would. These numbers agree with the old run's to within 1 g/m^3:
with collection saturated they depend only on Q and the measured increments, not on the section model. Only
a heavy, fine fog (100 g/m^3 at 2 um MMD) makes the predicted increment rise with voltage (0.43 / 1.27 /
2.18 kg/h vs 1.17 / 1.24 / 1.35 measured), and only by quenching the corona to zero current, which the
measured currents contradict. The rise of the increments with voltage is better explained by what the
corona stage does not model (fog formation and growth in the cooled tube, ionic-wind cooling: the outlet
temperature falls 4 K from 0 to -22 kV, Fig. 8) than by electrostatic collection efficiency.

**Verdict.** Validated, with caveats, as in the old run: the needle-corona V-I magnitude and shape (and,
with the ionization criterion, the dry onset) from StoneLab's generic primitives alone, blind, conditional
on the axisymmetric stand-in for the rod (the 4 mm sphere / plane bracket moves the -16 kV current +11 % / -84 %).
Not validated: the wet onset fall, breakdown, and the electrostatic collection, which this paper cannot
discriminate without its fog inventory. Open: neighbour shielding along the rod (ignored: 86 isolated
needles), the ring-vs-point closure of the collection section (model-to-model), the tracker's 20 C gas
properties, and no TypeScript twin of NeedlePlaneCell yet (SpikedRodSection and the pinned faces have one).
"""
