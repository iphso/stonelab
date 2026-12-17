"""Builds data.json: the experimental setup and every measured dataset in
C. Luebbert, "Zur Charakterisierung des gequenchten Zustandes im
Elektroabscheider", Dissertation, BTU Cottbus 2011/2012 (supervisor U. Riebel),
validation/literature/luebbert_2012_dissertation.pdf.

Text values were transcribed from `pdftotext -layout` (German); every entry
carries its section / figure / equation and page. Page convention:
pdf = 1-based page index of the PDF file, printed = page number printed on the
page (printed = pdf - 5 in the main chapters).

The figures in chapter 8 are vector graphics (Excel charts). Their markers and
polylines were read from `pdftocairo -svg` of each page and mapped through the
axis tick marks of the chart (method "vector_extracted": exact to the plotting
precision, NOT an eye/pixel digitization). Only quantities that are not
plotted as data (e.g. a plateau read off a curve) are marked digitized_by_eye.

Run: python3 extract_data.py   (needs pdftocairo; caches SVGs in ./cache)
"""
import json
import re
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE.parent / "literature" / "luebbert_2012_dissertation.pdf"
CACHE = HERE / "cache"


# ---------------------------------------------------------------------------
# SVG vector extraction
# ---------------------------------------------------------------------------

def svg(page):
    CACHE.mkdir(exist_ok=True)
    out = CACHE / f"p{page}.svg"
    if not out.exists():
        subprocess.run(["pdftocairo", "-svg", "-f", str(page), "-l", str(page), str(PDF), str(out)], check=True)
    return out


def parse(page):
    s = svg(page).read_text()
    body = s[s.find("</defs>"):]
    els = []
    for m in re.finditer(r'<path style="([^"]*)" d="([^"]*)"(?: transform="matrix\(([^)]*)\)")?', body):
        st, d, tr = m.groups()
        a, b, c, dd, e, f = (map(float, tr.split(",")) if tr else (1, 0, 0, 1, 0, 0))
        nums = re.findall(r"[MLCZ]|-?[\d.]+", d)
        pts, buf = [], []
        for t in nums:
            if t in "MLCZ":
                continue
            buf.append(float(t))
            if len(buf) == 2:
                x, y = buf
                buf = []
                pts.append((a * x + c * y + e, b * x + dd * y + f))
        if not pts:
            continue
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        fill = re.search(r"fill:([^;]*)", st)
        stroke = re.search(r"stroke:(rgb[^;]*)", st)
        sw = re.search(r"stroke-width:([^;]*)", st)
        els.append(dict(fill=fill.group(1) if fill else None, stroke=stroke.group(1) if stroke else None,
                        sw=float(sw.group(1)) * abs(a) if sw else 0.0, pts=pts,
                        bbox=(min(xs), min(ys), max(xs), max(ys)), cx=(min(xs) + max(xs)) / 2,
                        cy=(min(ys) + max(ys)) / 2))
    return els


def shape(e):
    n = len(e["pts"])
    if n >= 10:
        return "circle"
    if n == 4:
        return "triangle"
    x0, y0 = e["pts"][0]
    w, h = e["bbox"][2] - e["bbox"][0], e["bbox"][3] - e["bbox"][1]
    if abs(x0 - e["cx"]) < 0.3 * w or abs(y0 - e["cy"]) < 0.3 * h:
        return "diamond"
    return "square"


def markers(page, region, want_fill, want_shape, open_markers=False, maxsize=9.0):
    """Marker centres (page pt) of one series: filled shapes of colour
    `want_fill` (or, open_markers=True, unfilled outlines) and shape."""
    x0, y0, x1, y1 = region
    out = []
    for e in parse(page):
        b = e["bbox"]
        w, h = b[2] - b[0], b[3] - b[1]
        if not (x0 <= e["cx"] <= x1 and y0 <= e["cy"] <= y1) or len(e["pts"]) < 3:
            continue
        if w > maxsize or h > maxsize or w < 1:
            continue
        if open_markers:
            if e["fill"] not in (None, "none") or e["stroke"] is None:
                continue
        elif e["fill"] != want_fill:
            continue
        if shape(e) != want_shape:
            continue
        out.append((e["cx"], e["cy"]))
    # outlines are drawn twice in some charts; dedupe
    uniq = []
    for p in sorted(out):
        if not uniq or abs(p[0] - uniq[-1][0]) > 0.05 or abs(p[1] - uniq[-1][1]) > 0.05:
            uniq.append(p)
    return uniq


def curves(page, region, stroke, sw=1.5, tol=0.05, min_pts=20):
    """Polylines of one stroke colour, consecutive path elements joined."""
    x0, y0, x1, y1 = region
    out, cur = [], None
    for e in parse(page):
        if e["stroke"] != stroke or abs(e["sw"] - sw) > 0.05 or e["fill"] not in (None, "none"):
            continue
        if not (x0 <= e["cx"] <= x1 and y0 <= e["cy"] <= y1):
            continue
        p = e["pts"]
        if cur is not None and abs(cur[-1][0] - p[0][0]) < tol and abs(cur[-1][1] - p[0][1]) < tol:
            cur.extend(p[1:])
        else:
            if cur:
                out.append(cur)
            cur = list(p)
    if cur:
        out.append(cur)
    return [c for c in out if len(c) >= min_pts]


def lin(p0, v0, p1, v1):
    return lambda p: v0 + (p - p0) / (p1 - p0) * (v1 - v0)


def logax(p0, v0, p1, v1):
    return lambda p: 10 ** (np.log10(v0) + (p - p0) / (p1 - p0) * (np.log10(v1) - np.log10(v0)))


BLACK, WHITE, GREY, RED = "rgb(0%,0%,0%)", "rgb(100%,100%,100%)", "rgb(75.389099%,75.389099%,75.389099%)", \
    "rgb(100%,0%,0%)"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_8_7_1():
    """Clean-gas positive V-I of the batch (circulating) wire-tube ESP. pdf 130 / printed 125.
    Axis ticks: y (log) 0.01 at 585.72 pt ... 10000 at 423.84; x 5 kV at 134.52 ... 25 kV at 435.12."""
    X = lin(134.52, 5.0, 435.12, 25.0)
    Y = logax(585.72, 0.01, 423.84, 1e4)
    pts = markers(130, (130, 410, 440, 600), WHITE, "diamond")
    data = [(X(x), Y(y)) for x, y in pts]
    data = [d for d in data if not (d[0] > 12 and d[1] < 1.0)]   # the legend marker (16.6 kV, 0.2 uA/m)
    data.sort()
    return dict(U_kV=[round(u, 3) for u, _ in data], i_uA_per_m=[float("%.4g" % i) for _, i in data])


def fig_8_7_2():
    """Particle space-charge density at the tube wall under quenched conditions vs voltage. pdf 131 / printed 126.
    y: 0 at 395.40 pt ... 45 at 226.68; x: 5 kV at 202.20 ... 20 kV at 422.64."""
    X = lin(202.2, 5.0, 422.64, 20.0)
    Y = lin(395.4, 0.0, 226.68, 45.0)
    out = {}
    for name, (shp, fill) in {"Messung_1_circles": ("circle", WHITE), "Messung_2_diamonds": ("diamond", WHITE)}.items():
        pts = [(X(x), Y(y)) for x, y in markers(131, (195, 220, 430, 400), fill, shp)]
        pts = sorted(p for p in pts if p[0] > 7.5)                   # drop legend markers (U < 7 kV)
        out[name] = dict(U_kV=[round(u, 3) for u, _ in pts], rho_uC_m3=[round(r, 2) for _, r in pts])
    return out


def fig_8_7_6():
    """Current per metre of wire vs time, batch ESP, full fan power, aerosol of Fig 8.7-5. pdf 134 / printed 129.
    y: 0 at 271.68 pt, 600 at 98.52; x: -5 s at 119.40, 45 s at 485.28. Black = measurement (2 per voltage),
    red = Luebbert's 1D simulation."""
    X = lin(119.4, -5.0, 485.28, 45.0)
    Y = lin(271.68, 0.0, 98.52, 600.0)
    order = [28, 28, 25, 25, 22, 22, 19, 19, 16, 14, 14]   # black curves in drawing order (plateaus 538..57)
    meas = []
    for c, U in zip(curves(134, (150, 90, 500, 310), BLACK), order):
        t = np.array([X(p[0]) for p in c])
        i = np.array([Y(p[1]) for p in c])
        meas.append((U, t, i))
    sims = []
    for c in curves(134, (150, 90, 500, 310), RED):
        t = np.array([X(p[0]) for p in c])
        i = np.array([Y(p[1]) for p in c])
        sims.append((t, i))
    # each red curve's voltage from its end time (the simulations stop at 8.6, 10.9, 12.9, 20.3, 31.1, 44.0 s,
    # some before their plateau, so the plateau cannot identify them)
    sim = {U: ti for U, ti in zip([28, 25, 22, 19, 16, 14], sorted(sims, key=lambda ti: ti[0].max()))}

    def summary(t, i, i_ref=None):
        m = t > 0.3                                     # after the switch-on transient (sim: capacitive spike at t=0)
        t, i = t[m], i[m]
        tt = np.linspace(max(t.min(), 0.5), t.max(), 60)
        order_ = np.argsort(t)
        ii = np.interp(tt, t[order_], i[order_])
        i_end = float(np.median(ii[-3:])) if i_ref is None else i_ref
        def cross(f):
            k = np.flatnonzero(i >= f * i_end)
            return float(t[k[0]]) if len(k) else None
        return dict(i_plateau_uA_m=round(i_end, 1), t_5pct_s=cross(0.05), t_50pct_s=cross(0.5),
                    t_95pct_s=cross(0.95), resampled=dict(t_s=[round(x, 2) for x in tt], i_uA_m=[round(x, 1) for x in ii]))

    out = {"measured": {}, "luebbert_simulation": {}}
    for U, t, i in meas:
        out["measured"].setdefault(f"{U}kV", []).append(summary(t, i))
    for U, (t, i) in sorted(sim.items()):
        ref = float(np.mean([m_["i_plateau_uA_m"] for m_ in out["measured"][f"{U}kV"]]))
        out["luebbert_simulation"][f"{U}kV"] = summary(t, i, i_ref=ref)   # crossings relative to the MEASURED plateau
    return out


def fig_8_7_7():
    """Quench time (switch-on to 5% of the clean current) vs voltage. pdf 134 / printed 129.
    y: 0 at 547.32 pt, 60 at 413.88; x: 10 kV at 187.56, 30 kV at 443.28."""
    X = lin(187.56, 10.0, 443.28, 30.0)
    Y = lin(547.32, 0.0, 413.88, 60.0)
    reg = (180, 430.5, 450, 560)   # below the legend box (legend markers at y < 483 pt and x ~ 312 pt)
    def ser(pts):
        pts = sorted((X(x), Y(y)) for x, y in pts if not (305 < x < 320))
        return dict(U_kV=[round(u, 2) for u, _ in pts], t_q_s=[round(v, 2) for _, v in pts])
    return dict(measured=ser(markers(134, reg, BLACK, "square")),
                analytic_with_coagulation=ser(markers(134, reg, None, "diamond", open_markers=True)),
                analytic_without_coagulation=ser(markers(134, (180, 400, 450, 560), None, "triangle",
                                                         open_markers=True)))


def fig_8_7_8():
    """Mean particle charge at t=0 and at quench end (left), coagulation correction (right). pdf 135 / printed 130.
    Left: y 0 at 338.40, 12 at 228.96; x 10 kV at 138.84, 30 kV at 272.16.
    Right: y 0 at 338.40, 0.9 at 228.24; x 10 kV at 346.56, 30 kV at 477.72."""
    XL, YL = lin(138.84, 10, 272.16, 30), lin(338.4, 0, 228.96, 12)
    XR, YR = lin(346.56, 10, 477.72, 30), lin(338.4, 0, 228.24, 0.9)
    end = sorted((XL(x), YL(y)) for x, y in markers(135, (130, 220, 340, 345), WHITE, "diamond") if x < 202 or x > 204)
    t0 = sorted((XL(x), YL(y)) for x, y in markers(135, (130, 220, 340, 345), WHITE, "square") if x < 202 or x > 204)
    corr = sorted((XR(x), YR(y)) for x, y in markers(135, (340, 220, 490, 345), WHITE, "diamond"))
    f = lambda s, k: dict(U_kV=[round(u, 2) for u, _ in s], **{k: [round(v, 3) for _, v in s]})
    return dict(mean_charge_quench_end=f(end, "n_e"), mean_charge_t0=f(t0, "n_e"),
                coagulation_correction_t0=f(corr, "factor"))


def fig_8_7_10():
    """Particle space charge at the wall vs time, same runs as Fig 8.7-6. pdf 136 / printed 131.
    y: -10 at 404.28 pt, 80 at 186.84; x: -5 s at 111.24, 45 s at 484.68. Diamonds: 4 eps0 dU / R^2."""
    X = lin(111.24, -5.0, 484.68, 45.0)
    Y = lin(404.28, -10.0, 186.84, 80.0)
    dia = sorted((X(x), Y(y)) for x, y in markers(136, (140, 180, 490, 410), WHITE, "diamond"))
    plateaus = {}
    for c in curves(136, (140, 180, 490, 410), BLACK):
        t = np.array([X(p[0]) for p in c])
        r = np.array([Y(p[1]) for p in c])
        m = (t > 0.5) & (t < 1.5)
        if m.sum() < 3:
            continue
        lvl = float(np.median(r[m]))
        # duration above half of that early level
        k = np.flatnonzero((t > 0.5) & (r < 0.5 * lvl))
        t_half = float(t[k[0]]) if len(k) else None
        plateaus.setdefault("curves", []).append(dict(rho_0p5_1p5s_uC_m3=round(lvl, 1), t_half_s=t_half))
    return dict(analytic_rho_diamonds=dict(rho_uC_m3=[round(v, 2) for _, v in dia]), measured_curves=plateaus["curves"])


def size_dist(page, region, Xax, Yax):
    pts = markers(page, region, WHITE, "diamond")
    X = logax(*Xax)
    Y = lin(*Yax)
    d = sorted((X(x), Y(y)) for x, y in pts)
    dp = np.array([a for a, _ in d])
    f = np.array([b for _, b in d])
    w = f / f.sum()
    lnd = np.log(dp)
    cmd = float(np.exp(np.sum(w * lnd)))
    gsd = float(np.exp(np.sqrt(np.sum(w * (lnd - np.log(cmd)) ** 2))))
    return dict(dp_nm=[round(a, 2) for a in dp], pct_per_class=[round(b, 3) for b in f],
                derived_count_median_nm=round(cmd, 1), derived_gsd=round(gsd, 3),
                derived_mean_nm=round(float(np.sum(w * dp)), 1))


def fig_8_8_3():
    """Continuous wire-tube ESP: I-V with and without aerosol. pdf 144 / printed 139.
    y (log): 0.1 uA at 308.52 pt, 1000 uA at 93.24; x: 7 kV at 144.72, 22 kV at 404.28. Legend (x > 406) excluded."""
    X = lin(144.71875, 7.0, 404.28125, 22.0)
    Y = logax(308.51953, 0.1, 93.23828, 1000.0)
    reg = (140, 80, 406, 320)
    def ser(fill, shp, floor_note=True):
        pts = sorted((X(x), Y(y)) for x, y in markers(144, reg, fill, shp))
        out = dict(U_kV=[round(u, 2) for u, _ in pts], I_uA=[float("%.4g" % i) for _, i in pts])
        if floor_note:
            out["at_axis_floor"] = [bool(i <= 0.1035) for _, i in pts]
        return out
    tri = sorted((X(x), Y(y)) for x, y in markers(144, reg, BLACK, "triangle"))
    return dict(
        clean_measured=ser(BLACK, "diamond"),
        aerosol_measurement_1=ser(WHITE, "diamond"),
        aerosol_measurement_2=ser(WHITE, "square"),
        luebbert_sim_D30=ser(GREY, "diamond", False),
        luebbert_sim_D20=dict(U_kV=[round(u, 2) for u, _ in tri], I_uA=[float("%.4g" % i) for _, i in tri],
                              note="triangle bbox centre, ~1 pt above the data point"),
        luebbert_sim_D10=dict(**{k: v for k, v in ser(WHITE, "circle", False).items()}),
    )


def build():
    d = {}
    d["source"] = ("C. Luebbert, 'Zur Charakterisierung des gequenchten Zustandes im Elektroabscheider', "
                   "Dissertation, Fakultaet Umweltwissenschaften und Verfahrenstechnik, BTU Cottbus "
                   "(oral exam 26.9.2011; published 2012). Gutachter U. Riebel, A. Weber. "
                   "validation/literature/luebbert_2012_dissertation.pdf")
    d["page_convention"] = "pdf = 1-based page index in the PDF; printed = page number on the page = pdf - 5"
    d["extraction"] = ("figures: vector_extracted from pdftocairo -svg (markers/polylines mapped through the chart's "
                       "tick marks); text: pdftotext -layout. digitized_by_eye marks the few values read by eye.")

    d["batch_esp"] = {
        "_what": "'Kreislauf-Elektroabscheider': two parallel wire-tube ESPs joined at both ends by fans, run as a "
                 "batch (closed loop): charging and deposition happen in the time domain; time = residence time "
                 "under plug flow (Sec. 8.2, pdf 119-120 / printed 114-115).",
        "tube_inner_diameter_m": {"value": 0.20, "src": "Sec. 8.2, pdf 120 / printed 115"},
        "cylindrical_section_length_m": {"value": 1.0, "src": "Sec. 8.2, pdf 120 / printed 115; current measured on "
                                         "one electrically isolated 1 m section (Sec. 8.5.2, pdf 124 / printed 119)"},
        "length_incl_tees_m": {"value": 1.6, "src": "Sec. 8.2, pdf 120 / printed 115 (each of the two ESPs)"},
        "wire": {"value": "tantalum, diameter 0.2 mm, on the tube axis, held by PVC discs at both ends",
                 "src": "Sec. 8.2, pdf 120 / printed 115"},
        "volume_L": {"value": 100, "src": "Sec. 8.6.2 Eq. 8.6-3 text and Sec. 8.7.2, pdf 129/131 / printed 124/126"},
        "fans": {"value": "two 12 V 35 W diagonal fans; 'full fan power 72 W'", "src": "Sec. 8.2 pdf 119; Fig 8.7-6 caption"},
        "gas_velocity_m_s": {"value": 4.7, "alt": "'about 5 m/s' (Fig 8.7-6 caption); 4.7 m/s at 72 W by LDA, "
                             "0.28 m/s at 1 W (Sec. 8.7.4, pdf 140 / printed 135)",
                             "src": "Sec. 8.7.4 pdf 140 / printed 135; Fig 8.7-6 caption pdf 134 / printed 129"},
        "polarity": {"value": "+ (positive corona only)", "src": "Sec. 8.7, pdf 129 / printed 124"},
        "gas": {"value": "air (ambient laboratory air mixed with the paraffin-vapour/N2 stream of the generator); "
                "T, p and humidity NOT reported", "src": "Sec. 8.4, pdf 121-122 / printed 116-117"},
        "onset_voltage_kV": {"value": 8.0, "method": "fit of Eq 5.1-16 (emitting-wire approximation) to the clean "
                             "V-I (Fig 8.7-1), jointly with the mobility", "src": "Sec. 8.7.1, pdf 130 / printed 125"},
        "ion_mobility_m2_Vs": {"value": 1.55e-4, "method": "same fit", "src": "Sec. 8.7.1, pdf 130 / printed 125"},
        "sampling_flow_FCE_L_min": {"value": 0.382, "src": "Sec. 8.7.1, pdf 131 / printed 126"},
        "flush_flow_L_s": {"value": 4, "src": "Sec. 8.7.2, pdf 131 / printed 126 (>= 2.5 min flush, 6 residence times)"},
        "current_measurement": {"value": "collecting-electrode side, 10 kOhm shunt, oscilloscope (1% error); optional "
                                "200 ms low pass", "src": "Sec. 8.5.2, pdf 124 / printed 119"},
        "space_charge_measurement": {"value": "home-built radioactive Faraday cup (Am-241 neutraliser) sampling at "
                                     "the wall; error < 1% from residual charge; line volume 0.35 cm3",
                                     "src": "Sec. 8.5.1, 8.6.2, pdf 122-129 / printed 117-124"},
    }
    d["aerosol"] = {
        "material": {"value": "homogeneously condensed liquid paraffin (thin/'duennfluessiges' paraffin oil; "
                     "Sec. 8.3 says 'dickfluessig'), dielectric, spherical droplets",
                     "src": "Sec. 8.3-8.4, pdf 120-122 / printed 115-117"},
        "relative_permittivity": {"value": 2.1, "src": "used throughout the thesis for paraffin, e.g. Fig 3.1 caption "
                                  "pdf 7 / printed 2, Fig 6.1-2 caption pdf 82 / printed 77", "note": "not measured"},
        "generation": {"value": "evaporation under N2, condensation by mixing with cold ambient air, then an 80 mm x "
                       "4 m coagulation line (8 s residence)", "src": "Sec. 8.4, pdf 121-122 / printed 116-117"},
        "batch_ideal_mixing_series": {
            "number_conc_m3": {"value": 1.1e14, "src": "Fig 8.7-5 caption, pdf 133 / printed 128"},
            "gsd": {"value": 1.475, "src": "Fig 8.7-5 caption"},
            "count_median_nm": {"value": 214, "src": "Fig 8.7-5 caption"},
            "count_mean_nm": {"value": 233, "src": "Fig 8.7-5 caption"},
            "dp_over_Cu_weighted_mean_nm": {"value": 241, "src": "Fig 8.7-7 caption, pdf 134 / printed 129 (size used in the analytic model)"},
            "distribution_fig_8_7_5": dict(size_dist(133, (150, 180, 470, 352), (160.56, 10, 468.0, 1000),
                                                     (345.96, 0, 192.24, 4.5)),
                                           src="Fig 8.7-5, pdf 133 / printed 128, vector_extracted; y = % of number "
                                               "per SMPS class (64 channels/decade)"),
        },
        "continuous_esp_series": {
            "number_conc_m3": {"value": 2.85e14, "src": "Sec. 8.8 and Fig 8.8-2 caption, pdf 143 / printed 138"},
            "distribution_fig_8_8_2": dict(size_dist(143, (160, 440, 470, 592), (164.76, 10, 458.64, 1000),
                                                     (589.92, 0, 449.04, 4.0)),
                                           src="Fig 8.8-2, pdf 143 / printed 138, vector_extracted (median/GSD are "
                                               "derived here: the caption gives only N)"),
        },
        "no_mixing_series": {"number_conc_m3": 1.44e14, "gsd": 1.51, "count_median_nm": 190, "count_mean_nm": 210,
                             "src": "Fig 8.7-11 caption, pdf 137 / printed 132 (measured BEFORE a 13 s wait in which "
                                    "coagulation roughly halves N)"},
        "typical_conc": {"value": "about 1e8 /cm3, GSD about 1.4", "src": "Sec. 8.4, pdf 122 / printed 117"},
    }
    d["continuous_esp"] = {
        "_what": "continuously operated wire-tube ESP with a high-concentration aerosol (Sec. 8.8, pdf 142-145 / printed 137-140)",
        "tube_inner_diameter_m": {"value": 0.10, "src": "Fig 8.8-1 caption, pdf 142 / printed 137"},
        "wire_diameter_m": {"value": 1.0e-3, "src": "Fig 8.8-1 caption and Sec. 8.8 text, pdf 142 / printed 137"},
        "measured_section_length_m": {"value": 1.0, "src": "Sec. 8.8, pdf 143 / printed 138 (isolated 1 m tube)"},
        "active_wire_length_m": {"value": 0.86, "method": "fit of Eq 5.1-16 to the clean V-I with U_on = 7.4 kV, "
                                 "Z_i = 1.55e-4 (insulator reaches 12 cm into the tube and shields the wire)",
                                 "src": "Sec. 8.8, pdf 143 / printed 138"},
        "onset_voltage_kV": {"value": 7.4, "src": "Sec. 8.8, pdf 143 / printed 138 (from Fig 8.8-3)"},
        "ion_mobility_m2_Vs": {"value": 1.55e-4, "src": "taken over from the batch ESP (Sec. 8.8, pdf 143)"},
        "gas_velocity_m_s": {"value": 0.6, "Re": 4000, "src": "Sec. 8.8, pdf 143 / printed 138"},
        "inlet": {"value": "perforated plate (6 x 20 mm holes) + flow turn in the upper tee for turbulent inflow",
                  "src": "Sec. 8.8, pdf 143"},
        "polarity": {"value": "+ (assumed: chapter 8 states all experiments are positive, Sec. 8.7 pdf 129)"},
        "residence_time_s": {"value": round(0.86 / 0.6, 3), "derived": "0.86 m / 0.6 m/s (plug flow, as the thesis assumes)"},
        "measured_current_relation": {"value": "I_mess = I_zu - rho_ip * Vdot (Eq 8.8-2); I_zu = L/tau * int_0^tau i(t) dt "
                                      "(Eq 8.8-1): the collecting-electrode current misses the charge carried out by "
                                      "the aerosol", "src": "pdf 145 / printed 140"},
        "onset_plausibility_note": "U_on = 7.4 kV for a smooth 1 mm wire in a 10 cm tube implies a surface onset field "
                                   "of 7.4e3/(5e-4 ln 100) = 3.2 MV/m, at the uniform-field breakdown strength; Peek "
                                   "gives 7.4 MV/m (17 kV). The onset is a measured input here, not something a "
                                   "Peek-based model can reproduce.",
    }

    # ---- measured datasets
    d["fig_8_7_1_clean_VI_batch"] = dict(fig_8_7_1(), units="i per metre of wire, uA/m", method="vector_extracted",
                                         src="Fig 8.7-1, pdf 130 / printed 125",
                                         note="the solid 'Theorie' curve is Eq 5.1-16 with U_on=8.0 kV, Z=1.55e-4")
    d["fig_8_7_2_quenched_space_charge_vs_U"] = dict(fig_8_7_2(), method="vector_extracted",
                                                     src="Fig 8.7-2, pdf 131 / printed 126",
                                                     theory="rho = 4 eps0 (U - U_on) / R^2 (Eq 6.1-4)",
                                                     note="8-20 kV, quenched state, FCE flow 0.382 L/min")
    d["fig_8_7_6_current_transients"] = dict(fig_8_7_6(), method="vector_extracted",
                                             src="Fig 8.7-6, pdf 134 / printed 129",
                                             note="t_5pct/t_50pct/t_95pct = first time after 0.3 s the curve reaches "
                                                  "5/50/95 % of its own final plateau; derived from the extracted "
                                                  "polylines. 16 kV: only one measured curve separable.")
    d["fig_8_7_7_quench_time"] = dict(fig_8_7_7(), method="vector_extracted", src="Fig 8.7-7, pdf 134 / printed 129",
                                      definition="time from switch-on to 5 % of the clean-gas current (Sec. 6.1.3, "
                                                 "pdf 81 / printed 76; Sec. 8.7.3)")
    d["fig_8_7_8_particle_charge"] = dict(fig_8_7_8(), method="vector_extracted", src="Fig 8.7-8, pdf 135 / printed 130",
                                          note="analytic (Eq 6.1-12 / 6.1-28), not measured")
    d["fig_8_7_10_space_charge_transients"] = dict(fig_8_7_10(), method="vector_extracted",
                                                   src="Fig 8.7-10, pdf 136 / printed 131")
    d["fig_8_8_3_continuous_VI"] = dict(fig_8_8_3(), method="vector_extracted", src="Fig 8.8-3 (log) / 8.8-4 (linear), "
                                        "pdf 144 / printed 139",
                                        note="I in uA on the 1 m measured section (active wire 0.86 m). Points with "
                                             "at_axis_floor=true sit on the 0.1 uA axis floor of the log plot: "
                                             "upper bounds (<= 0.1 uA), not values. 5% of clean current is marked "
                                             "by the thesis at 16.5 kV on the analytic curve.")
    d["fig_8_7_9_coagulation"] = {"value": "19 kV simulation: coagulation is ~11 % of the number loss; uncharged "
                                  "coagulation rate at t=0 ~9.5e12 m^-3 s^-1", "src": "Fig 8.7-9, pdf 135 / printed 130",
                                  "kind": "simulation"}
    d["qualitative_no_mixing"] = {"value": "with fans off (Figs 8.7-12/13) the current curves look like the mixed "
                                  "case but the wall space charge shows a first maximum ~1 s after switch-on above "
                                  "the ideal-mixing value and a second 'laminar' maximum before current recovers "
                                  "(EHD convection; the thesis discusses these only qualitatively)",
                                  "src": "Sec. 8.7.4, pdf 137-142 / printed 132-137"}
    d["not_reported"] = ["gas temperature, pressure, humidity", "particle charge measurements (only computed)",
                         "collection efficiency vs size (only the total number decay is implied by the quench time)",
                         "electric field (field mill rejected because of the ion current, Sec. 8.5 pdf 122)",
                         "uncertainty bars on the V-I or quench time data"]

    # ---- quench criteria / scaling laws
    d["theory"] = {
        "clean_VI_Eq_5_1_16": {
            "eq": "U = U_E/ln(rR/rD) * [ sqrt(1 + I c (rR^2 - rD^2)) - sqrt(1 - I c rD^2) ... ] (Townsend/White coaxial "
                  "Kaptsov solution, c = ln^2(rR/rD) / (2 pi eps0 L Z_i U_E^2), Eq 5.1-17)",
            "field": "E(r) = (1/r) sqrt( I/(2 pi eps0 L Z_i) (r^2 - rD^2) + (U_E/ln(rR/rD))^2 ) (Eq 5.1-15)",
            "src": "Sec. 5.1.2, pdf 51-52 / printed 46-47"},
        "quench_space_charge_Eq_6_1_4": {
            "eq": "rho_ip = 4 eps0 dU / rR^2,  dU = U - U_E (homogeneous particle space charge that holds the wire "
                  "field at onset; ion space charge neglected)", "src": "Sec. 6.1.2, pdf 77 / printed 72"},
        "quenched_field_Eq_6_1_7_8": {
            "eq": "E(r) = U_E/(r ln(rR/rD)) + 2 dU r / rR^2;  E_NE = U_E/(rR ln(rR/rD)) + 2 dU/rR",
            "src": "pdf 78 / printed 73"},
        "quenched_deposition_rate_Eq_6_1_9": {
            "eq": "dc/dt = - 8 dU eps0 Cu / (3 pi eta dp rR^4) * ( U_E/ln(rR/rD) + 2 dU ) = const (zeroth order in c; "
                  "independent of the charge distribution)", "src": "pdf 78 / printed 73"},
        "quench_time_Eq_6_1_11_13": {
            "eq": "t(c) = 3 pi eta dp rR^4 (c0 - c) / (8 dU eps0 Cu (U_E/ln(rR/rD) + 2 dU)); with c = 4 dU eps0/(n e rR^2) "
                  "(Eq 6.1-12): t(n) = 3 pi eta dp rR^4 c0 [1 - 4 dU eps0/(c0 n e rR^2)] ln(rR/rD) / "
                  "(8 dU eps0 Cu (U_E + 2 dU ln(rR/rD)))  -- t_q ~ rR^4 (Sec. 8.1)",
            "src": "pdf 79-80 / printed 74-75"},
        "with_coagulation_Eq_6_1_15_16": {"eq": "dc/dt = (dc/dt)_quenched - K0 c^2; arctan solution for t(n)",
                                          "src": "pdf 81 / printed 76"},
        "quench_definition_Sec_6_1_3": {"eq": "quenched while the current is below 5 % of the clean-gas current at the "
                                        "same voltage (practical definition); conceptual: the inflection of n(t), "
                                        "where the charging rate switches from deposition-limited to Coulomb-limited",
                                        "src": "pdf 81 / printed 76"},
        "ion_extinction_Eq_6_1_23": {"eq": "I(rR) = I(rD) exp( -(c/Z_i) int_rD^rR Lambda/E(r) dr ), Lambda = ion-particle "
                                     "combination coefficient (Lawless model preferred)", "src": "pdf 83 / printed 78"},
        "current_vs_charge_Eq_6_1_28": {"eq": "I(rD)/(L n e) [1 - exp(-4 dU eps0/(n e rR^2 Z_i) int Lambda/E dr)] = "
                                        "(8/3) dU eps0 Cu/(rR^2 eta dp) (U_E/(rR ln(rR/rD)) + 2 dU/rR); set I(rD) = 5% "
                                        "of the clean current -> charge at quench end", "src": "pdf 85 / printed 80"},
        "Deutsch_1931_and_others": {"value": "Deutsch 1931 neglects field distortion: factor 2-4 error in the quench "
                                    "time; Cooperman 1963 potential right, current wrong", "src": "Ch. 6 intro pdf 75"},
        "optimum_tube": {"value": "quenched deposition rate / mechanical mobility is maximal at rR ~ 4-5 cm "
                         "(1 mm wire, E_mean 0.6 MV/m, E_NE 0.8 MV/m)", "src": "Fig 6.1-1, pdf 79 / printed 74; Ch. 9"},
        "luebbert_1D_simulation": {"value": "radial 1D, Lawless charging per size class, turbulent diffusion D_eff "
                                   "(10-30 cm2/s), coagulation; reproduces Figs 8.7-6/8.7-10 and 8.8-3",
                                   "src": "Ch. 7, pdf 91-118"},
    }
    return d


if __name__ == "__main__":
    data = build()
    (HERE / "data.json").write_text(json.dumps(data, indent=1, ensure_ascii=False))
    print("wrote", HERE / "data.json")
    print(json.dumps({k: data[k] for k in ("fig_8_7_7_quench_time",)}, indent=1))
    print(json.dumps(data["fig_8_7_6_current_transients"]["measured"]["28kV"][0], indent=None)[:400])
