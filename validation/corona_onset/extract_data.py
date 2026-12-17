"""Builds data.json: measured corona ONSET voltages / fields for smooth wires,
points and wire-plate rigs, both polarities, over radius, air density and
humidity. Every number carries its source (table / figure / page).

Sources (all in validation/literature/):
* F. W. Peek, "Dielectric Phenomena in High Voltage Engineering", 2nd ed.,
  McGraw-Hill 1920 (public domain; archive.org in.ernet.dli.2015.162371, OCR
  text peek_1920_dielectric_phenomena_djvu.txt, cross-read against the other
  scan dielectricphenom028893mbp, peek_1920_dielectric_phenomena_mbp_djvu.txt).
  Data Appendix "2. D.C. Tests" (tests from Peek, AIEE June 1916):
    Table II  d.c. +/- visual corona, concentric cylinders, delta = 1 (printed p. 256-257)
    Table III d.c. +/- visual corona, R = 2.90 cm, r = 0.239 cm, delta 1.00 ... 0.082 (p. 257)
    Table IV  d.c. +/- critical surface fields of Whitehead & Brown and of Farwell (Whitehead,
              AIEE Feb. 1917), wire in cylinder (p. 257-258)
  Ch. III Table II (p. 46): 60-cycle visual critical gradients of polished parallel wires.
  Peek's delta = 1 is 25 C, 76 cm Hg (delta = 3.92 b / (273 + t)).
* C. Luebbert, dissertation BTU Cottbus 2012 (../luebbert2012/data.json): onsets fitted to the clean
  V-I with Eq. 5.1-16 (Sec. 8.7.1 pdf 130; Sec. 8.8 pdf 143).
* H. Ait Said, M. Aissou, H. Nouri, Y. Zebboudj, Acta Phys. Pol. A 135 (2019) 320, p. 323 text:
  Townsend-fit V0 = 11.5 kV (+), 11.8 kV (-); 9 wires 2R = 0.4 mm, 2a = 40 mm, h = 50 mm,
  equivalent coaxial radius d = 323 mm (p. 321, Eqs. 5-6); 18 C, 760 mm Hg (Table I note).
* H. Nouri, N. Zouzou, E. Moreau, L. Dascalescu, Y. Zebboudj, J. Electrostatics 69 (2011),
  doi:10.1016/j.elstat.2011.08.011 (nouri_2011_JElectrostat_humidity_VI.pdf): Fig. 5 (p. 3), Townsend
  V0 vs RH, 1W-ESP: one 0.2 mm wire midway between plates 100 mm apart; 22 C, 1e5 Pa (Sec. 2).
  Vector-extracted from pdftocairo -svg (marker centres mapped through the axis ticks).
* H. Fu et al., Separations 9 (2022) 169 (../fu2022/data.json, read only): negative needle-cylinder,
  tip curvature 150 um, tip-to-wall gap 38 mm (derived there), 70 C inlet; corona voltage about
  5.2 kV at RH 7 % and 4.5 kV in wet air (Sec. 3.1).

Run: python3 extract_data.py   (needs pdftocairo)
"""
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIT = HERE.parent / "literature"
CACHE = HERE / "cache"

PEEK_SRC = "Peek 1920 (archive.org in.ernet.dli.2015.162371), Data Appendix"
PEEK_COND = dict(T_C=25.0, p_Pa=101325.0, rh=None, note="Peek delta = 1: 25 C, 76 cm Hg; humidity not reported")


def peek_cases():
    out = []
    # Table II, concentric cylinders, R = 3.81 cm: r (cm), d.c.+ kV, d.c.- kV
    t2 = [(0.0038, 6.4, 6.4), (0.0129, 8.4, 8.3), (0.0573, 17.2, 17.2), (0.130, 25.2, 25.2),
          (0.239, 33.8, 33.8), (0.635, 49.0, 49.0), (1.110, 54.8, 54.8)]
    for r, vp, vn in t2:
        for pol, v in ((+1, vp), (-1, vn)):
            out.append(dict(id=f"peek_t2_r{r}_{'p' if pol > 0 else 'n'}", group="peek_dc_radius",
                            geometry=dict(kind="coaxial", r0=r * 1e-2, R=3.81e-2), polarity=pol,
                            V_on_kV=v, observable="visual d.c. corona onset", **PEEK_COND,
                            src=f"{PEEK_SRC} Table II (printed p. 256-257), row r = {r} cm, R = 3.81 cm"))
    # Table III, R = 2.90, r = 0.239: delta, d.c.+, d.c.- (None = not legible / not given)
    t3 = [(1.00, 30.0, 30.0), (0.915, 27.8, 27.8), (0.857, None, 26.2), (0.797, None, 25.1), (0.720, 23.1, None),
          (0.680, None, 22.1), (0.550, 19.2, 19.3), (0.435, 15.7, 16.0), (0.357, 13.5, None), (0.260, 10.9, 11.6),
          (0.082, 4.4, 4.6)]
    for d, vp, vn in t3:
        for pol, v in ((+1, vp), (-1, vn)):
            if v is None:
                continue
            out.append(dict(id=f"peek_t3_d{d}_{'p' if pol > 0 else 'n'}", group="peek_dc_density",
                            geometry=dict(kind="coaxial", r0=0.239e-2, R=2.90e-2), polarity=pol, V_on_kV=v,
                            observable="visual d.c. corona onset", rel_density_peek=d,
                            T_C=25.0, p_Pa=101325.0 * d, rh=None,
                            note="air density delta (Peek's, 25 C reference) realised as pressure at 25 C",
                            src=f"{PEEK_SRC} Table III (printed p. 257), delta = {d}; the delta = 0.824 row is "
                                "skipped (OCR does not show which d.c. column its single value is in)"))
    # Table IV: diameter (cm) -> surface field kV/cm: +W&B, +Farwell, -W&B, -Farwell
    t4 = [(0.074, 76.0, 75.7, 80.8, 76.9), (0.090, 71.9, 71.6, 76.1, 72.0), (0.107, 68.9, 68.3, 72.4, 69.8),
          (0.125, 66.2, 65.5, 69.3, 67.2), (0.166, 61.9, 61.1, 64.2, 62.9), (0.231, 57.6, 56.6, 59.1, 58.7)]
    for D, pw, pf, nw, nf in t4:
        for pol, who, g in ((+1, "WB", pw), (+1, "F", pf), (-1, "WB", nw), (-1, "F", nf)):
            out.append(dict(id=f"whitehead_D{D}_{who}_{'p' if pol > 0 else 'n'}", group="whitehead_dc_field",
                            geometry=dict(kind="coaxial", r0=D / 2 * 1e-2, R=None), polarity=pol,
                            E_on_kV_cm=g, observable="d.c. critical surface field (wire in cylinder)", **PEEK_COND,
                            src=f"{PEEK_SRC} Table IV (printed p. 257-258), Whitehead AIEE Feb. 1917: "
                                f"{'Whitehead & Brown' if who == 'WB' else 'Farwell'}, diam {D} cm "
                                "(0.090 / 0.231 read as '0.000' / '0.2ai' in the OCR; recovered from the Peek "
                                "column, 31 (1 + 0.308/sqrt r) = 76.0 / 59.1)"))
    # Ch. III Table II: parallel wires, 60 cycle (max): diameter cm -> g_v kV/cm
    t2p = [(0.0196, 116), (0.0343, 99), (0.0351, 94), (0.0508, 84), (0.0577, 82), (0.0635, 81), (0.0780, 76),
           (0.0813, 74), (0.1637, 64), (0.1660, 64), (0.2043, 59.0), (0.2560, 57.0), (0.3200, 54.0),
           (0.3230, 50.5), (0.5130, 49.0), (0.5180, 46.0), (0.6550, 44.0), (0.8260, 42.5), (0.9280, 41.0)]
    for D, g in t2p:
        out.append(dict(id=f"peek_par_D{D}", group="peek_ac_parallel", geometry=dict(kind="coaxial", r0=D / 2e2, R=None),
                        polarity=+1, E_on_kV_cm=g, observable="60-cycle visual critical gradient (crest), polished "
                        "parallel wires (spacing >> r)", **PEEK_COND,
                        src=f"Peek 1920 Ch. III Table II (printed p. 46), diam {D} cm"))
    return out


def luebbert_cases():
    d = json.loads((HERE.parent / "luebbert2012" / "data.json").read_text())
    b, c = d["batch_esp"], d["continuous_esp"]
    cond = dict(T_C=20.0, p_Pa=101325.0, rh=None, note="T, p, humidity not reported (data.json batch_esp gas)")
    return [
        dict(id="luebbert_batch", group="fitted_V0", geometry=dict(kind="coaxial", r0=0.1e-3, R=0.1), polarity=+1,
             V_on_kV=b["onset_voltage_kV"]["value"], observable="onset fitted to the clean V-I (Eq. 5.1-16)",
             src="Luebbert 2012 " + b["onset_voltage_kV"]["src"] + "; 0.2 mm Ta wire, 0.2 m tube", **cond),
        dict(id="luebbert_cont", group="fitted_V0", geometry=dict(kind="coaxial", r0=0.5e-3, R=0.05), polarity=+1,
             V_on_kV=c["onset_voltage_kV"]["value"], observable="onset read from the clean V-I (Fig 8.8-3)",
             src="Luebbert 2012 " + c["onset_voltage_kV"]["src"] + "; 1 mm wire, 0.1 m tube; see "
                 "onset_plausibility_note (3.2 MV/m surface field: anomalous)", **cond, anomalous=True),
    ]


def aitsaid_cases():
    out = []
    for pol, v in ((+1, 11.5), (-1, 11.8)):
        out.append(dict(id=f"aitsaid_{'p' if pol > 0 else 'n'}", group="fitted_V0",
                        geometry=dict(kind="coaxial", r0=0.2e-3, R=0.323), polarity=pol, V_on_kV=v,
                        observable="Townsend-fit V0 (I/V vs V intercept), wire row between plates",
                        T_C=18.0, p_Pa=101325.0, rh=50.0,
                        note="RH of the quoted V0 not stated (tests span 50-90 %); 50 % assumed. Wire row as "
                             "the paper's equivalent coaxial radius d = 323 mm",
                        src="Ait Said et al. 2019, p. 323 text (V0), p. 321 (geometry, Eqs. 5-6), Table I (18 C, "
                            "760 mm Hg)"))
    return out


# ---------------------------------------------------------------------------
# Nouri 2011 Fig. 5 (vector)
# ---------------------------------------------------------------------------

def _paths(svg_text):
    body = svg_text[svg_text.find("</defs>"):]
    for m in re.finditer(r'<path style="([^"]*)" d="([^"]*)"(?: transform="matrix\(([^)]*)\)")?', body):
        st, d, tr = m.groups()
        a, b, c, dd, e, f = (map(float, tr.split(",")) if tr else (1, 0, 0, 1, 0, 0))
        nums = [float(t) for t in re.findall(r"-?[\d.]+", d)]
        pts = [(a * x + c * y + e, b * x + dd * y + f) for x, y in zip(nums[::2], nums[1::2])]
        if pts:
            fill = re.search(r"fill:([^;]*)", st)
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            yield dict(fill=fill.group(1) if fill else None, n=len(pts), cx=(min(xs) + max(xs)) / 2,
                       cy=(min(ys) + max(ys)) / 2)


def nouri_cases():
    CACHE.mkdir(exist_ok=True)
    out_svg = CACHE / "nouri_p3.svg"
    if not out_svg.exists():
        subprocess.run(["pdftocairo", "-svg", "-f", "3", "-l", "3",
                        str(LIT / "nouri_2011_JElectrostat_humidity_VI.pdf"), str(out_svg)], check=True)
    els = list(_paths(out_svg.read_text()))
    # Fig. 5 frame: x ticks 344.55 (RH 0) ... 552.80 (RH 100); y major ticks 698.36 (6 kV) ... 561.54 (14 kV)
    x0, x1, y6, y14 = 344.55, 552.80, 698.36, 561.54
    rh = lambda x: (x - x0) / (x1 - x0) * 100
    v0 = lambda y: 6 + (y6 - y) / (y6 - y14) * 8
    inside = [e for e in els if x0 < e["cx"] < x1 + 1 and y14 - 20 < e["cy"] < y6 and e["fill"] not in (None, "none")]
    # legend (x = 486.35): filled square 1W DC+, filled circle 1W DC-, hollow = 3W (not used)
    series = {+1: [e for e in inside if e["fill"].startswith("rgb(0%,0%,50") and e["n"] == 5 and abs(e["cx"] - 486.35) > 0.5],
              -1: [e for e in inside if e["fill"] == "rgb(100%,0%,0%)" and e["n"] == 13 and abs(e["cx"] - 486.35) > 0.5]}
    out = []
    for pol, pts in series.items():
        assert len(pts) == 10, len(pts)
        for e in sorted(pts, key=lambda e: e["cx"]):
            r = round(rh(e["cx"]))
            out.append(dict(id=f"nouri_1W_rh{r}_{'p' if pol > 0 else 'n'}", group="nouri_humidity",
                            geometry=dict(kind="coaxial", r0=0.1e-3, R=4 * 0.05 / 3.141592653589793), polarity=pol,
                            V_on_kV=round(v0(e["cy"]), 3), observable="Townsend-fit V0 (I = C V (V - V0))",
                            T_C=22.0, p_Pa=1.0e5, rh=float(r),
                            note="single wire midway between plates (h = 50 mm) as coaxial with d = 4h/pi "
                                 "(Cooperman h/a <= 0.6 limit)",
                            src="Nouri et al. 2011 Fig. 5 (p. 3), 1W-ESP marker vector-extracted; geometry and "
                                "T, p: Sec. 2"))
    return out


def fu_cases():
    d = json.loads((HERE.parent / "fu2022" / "data.json").read_text())
    ob, geo = d["onset_breakdown"], d["geometry"]
    r_tip = geo["electrode"]["tip_curvature_um"] * 1e-6
    gap = geo["derived"]["tip_to_wall_gap_mm"] * 1e-3
    base = dict(group="needle", geometry=dict(kind="hyperboloid", r_tip=r_tip, d=gap), polarity=-1,
                observable="corona voltage (first current), negative needle-cylinder", T_C=70.0, p_Pa=101325.0,
                note="needle (1.2 mm, 150 um tip curvature) toward the tube wall as hyperboloid-plane, gap 38 mm; "
                     "the cross-needle neighbours' shielding and the wall curvature are not modelled; gas at the "
                     "inlet temperature (70 C)",
                src="Fu et al. 2022 Sec. 3.1 via ../fu2022/data.json onset_breakdown / geometry")
    return [dict(base, id="fu_dry_rh7", V_on_kV=ob["onset_dry_kV"], rh=7.0),
            dict(base, id="fu_wet_rh50", V_on_kV=ob["onset_wet_kV"], rh=50.0),
            dict(base, id="fu_wet_rh90", V_on_kV=ob["onset_wet_kV"], rh=90.0)]


def main():
    cases = peek_cases() + luebbert_cases() + aitsaid_cases() + nouri_cases() + fu_cases()
    data = dict(
        description="Measured corona onset (voltage or surface field) for StoneLab's onset-criterion validation. "
                    "V_on_kV = onset voltage magnitude; E_on_kV_cm = onset surface field (wire). "
                    "Observables differ: 'visual' onsets are the self-sustaining threshold; 'Townsend-fit V0' "
                    "and 'fitted' onsets are extrapolations of an I-V law and sit below it.",
        sources=__doc__, cases=cases)
    (HERE / "data.json").write_text(json.dumps(data, indent=1))
    print(len(cases), "cases")


if __name__ == "__main__":
    main()
