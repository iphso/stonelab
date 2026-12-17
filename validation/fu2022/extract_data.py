"""Builds data.json: every number in Fu, Xu, Liu, Yan (2022), Separations 9:169,
doi:10.3390/separations9070169 (CC BY 4.0), with its source.

Full text: validation/literature/fu2022_separations_9_169.pdf (Wayback Machine
copy of the MDPI PDF, version=1657099810; mdpi.com itself returns 403 to
scripts) and .htm (Wayback copy of the HTML article).

Bar charts (Figs. 7, 9, 10, 11, 13) print their values on the bars: those
labels are transcribed. Line plots (Figs. 6, 8) are vector graphics in the
PDF: the polyline vertices were read from `pdftocairo -svg` of pages 5 and 8
and mapped through the axis frame (exact to the plotting precision, not a
pixel digitization). The raw path coordinates are kept below.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# ---- Fig. 6 (page 5): frame 173.3396 x 148.8615 local units = 0..-25 kV x 0..3.0 mA
FIG6_FRAME = dict(w=173.339603, h=148.86151, V_max_kV=25.0, I_max_mA=3.0)
FIG6_PATHS = {   # (x, y) local units, all three share the frame's transform
    "7": [(0.00013, 0.000992), (36.059559, 0.000992), (55.501144, 8.15934), (69.361732, 19.739814),
          (83.218408, 36.240327), (97.078996, 57.778209), (110.939583, 83.520417), (124.80017, 114.421236)],
    "50": [(0.00013, 0.000992), (31.198185, 0.000992), (55.501144, 5.941803), (83.218408, 24.961),
           (110.939583, 54.899712), (138.660758, 94.498597), (152.521345, 119.220034)],
    "90": [(0.00013, 0.000992), (31.198185, 0.000992), (55.501144, 4.318737), (83.218408, 20.158291),
           (110.939583, 45.180875), (138.660758, 81.658781), (152.521345, 102.058562), (166.381932, 127.499623)],
}
# ---- Fig. 8 (page 8): frame bottom at screen y 418.857539 (45 C), height 148.921256 local (x0.998785) = 20 C
FIG8 = dict(frame_y0=418.857539, frame_h=148.921256, scale=0.998785, T0=45.0, T_span=20.0, w=173.341272,
            lines={"80": (306.434273, [0.000680, 0.000680, -4.500882, -14.399626, -26.160005, -36.359896, -41.639747]),
                   "70": (344.428063, [-0.001626, -0.001626, -0.901157, -10.021611, -18.3012, -24.480581, -29.521861])},
            x=[0.0018, 31.199853, 55.498902, 83.220077, 110.941252, 138.658515, 152.519103])


def fig6():
    out = {}
    for rh, pts in FIG6_PATHS.items():
        V = [round(-x / FIG6_FRAME["w"] * FIG6_FRAME["V_max_kV"], 2) for x, _ in pts]
        I = [round(y / FIG6_FRAME["h"] * FIG6_FRAME["I_max_mA"], 4) for _, y in pts]
        out[rh] = dict(V_kV=V, I_mA=I)
    return out


def fig8():
    f = FIG8
    V = [round(-x / f["w"] * 25.0, 2) for x in f["x"]]
    out = {}
    for T_in, (ty, ys) in f["lines"].items():
        T = [round(f["T0"] + f["T_span"] * (f["frame_y0"] - (ty - f["scale"] * y)) / (f["frame_h"] * f["scale"]), 2)
             for y in ys]
        out[T_in] = dict(V_kV=V, T_out_C=T)
    return out


FIG7 = {  # kg/h, labels on bars; inlet 70 C, RH 67 %, cooling water 20 C
    "0.72": [1.96, 3.13, 3.20, 3.34, 3.31],
    "1.08": [1.71, 2.40, 2.69, 3.04, 2.81],
    "1.38": [1.43, 1.75, 1.89, 2.34, 2.31],
    "1.54": [1.26, 1.57, 1.71, 1.86, 1.96],
}
FIG7_V = [0, -12, -16, -20, -22]
FIG13 = {  # kg/kWh, eta = 1000 N / (U I) (Eq. 3) with N the TOTAL collection rate (checked below)
    "0.72": [659, 225, 108, 76.1],
    "1.08": [427, 157, 80.2, 53.6],
    "1.38": [351, 122, 68.9, 48.1],
    "1.54": [253, 94.2, 47.7, 36.3],
}
FIG13_V = [-12, -16, -20, -22]


def psat(T):   # Pa, Magnus (Alduchov-Eskridge), as stonelab.corona_air
    return 610.94 * np.exp(17.625 * T / (T + 243.04))


def inlet_inventory(U, T=70.0, RH=0.67, R=0.052, P=101325.0):
    """Water carried in by the stated inlet state (vapor only): Eq. 1 humidity, ideal gas."""
    pv = RH * psat(T)
    H = 0.622 * pv / (P - pv)                       # kg/kg dry air
    rho_da = (P - pv) / (287.05 * (T + 273.15))
    Q = U * np.pi * R ** 2
    m_da = rho_da * Q * 3600                        # kg/h dry air
    return dict(Q_m3_h=Q * 3600, dry_air_kg_h=m_da, H_g_per_kg=H * 1e3, vapor_kg_h=H * m_da)


def main():
    f6 = fig6()
    f8 = fig8()
    derived_I = {}
    for u, etas in FIG13.items():
        N = dict(zip(FIG7_V, FIG7[u]))
        derived_I[u] = dict(V_kV=FIG13_V, I_mA=[round(N[V] / (e * 1e-3) / abs(V), 4) for V, e in zip(FIG13_V, etas)],
                            note="I = N / (eta * |U|) from Eq. 3 with N = Fig. 7 total collection (kg/h), eta (kg/kWh) "
                                 "= Fig. 13; Fig. 9/10 at 0.72 m/s give the same eta with the same N, which "
                                 "confirms eta uses the total N, not the increment over 0 kV.")
    inv = {u: inlet_inventory(float(u)) for u in FIG7}
    # mass balance: the most the wall could condense if the gas left saturated at the measured outlet T
    T_out0 = f8["70"]["T_out_C"][0]
    mb = {}
    for u, d in inv.items():
        pv_o = psat(T_out0)
        H_o = 0.622 * pv_o / (101325.0 - pv_o)
        cond_max = max(d["H_g_per_kg"] * 1e-3 - H_o, 0) * d["dry_air_kg_h"]
        mb[u] = dict(vapor_in_kg_h=round(d["vapor_kg_h"], 3),
                     condensable_if_saturated_at_Tout_0kV_kg_h=round(cond_max, 3),
                     measured_0kV_kg_h=FIG7[u][0], measured_max_kg_h=max(FIG7[u]),
                     min_inlet_liquid_kg_h=round(max(max(FIG7[u]) - cond_max, 0.0), 3),
                     min_inlet_liquid_g_m3=round(max(max(FIG7[u]) - cond_max, 0.0) / d["Q_m3_h"] * 1e3, 1))
    data = {
        "source": dict(citation="Fu, H.; Xu, W.; Liu, Z.; Yan, K. Fog Droplet Collection by Corona Discharge in a "
                                "Needle-Cylinder Electrostatic Precipitator with a Water Cooling System. Separations "
                                "2022, 9, 169.", doi="10.3390/separations9070169", license="CC BY 4.0",
                       files=["validation/literature/fu2022_separations_9_169.pdf",
                              "validation/literature/fu2022_separations_9_169.htm"],
                       retrieved_from="web.archive.org snapshot of www.mdpi.com/2297-8739/9/7/169/pdf?version=1657099810 "
                                      "(mdpi.com returns 403 to scripted clients; Europe PMC/Unpaywall list no copy)"),
        "geometry": {
            "table1_tube_side_mm": dict(ID=104, OD=108, wall=2, length=1100, src="Table 1"),
            "table1_shell_side_mm": dict(ID=129, OD=133, wall=2, length=950, src="Table 1 (water jacket = cooled length)"),
            "electrode": dict(support_tube_diameter_mm=8, support_length_mm=950, n_needles=86, needle_diameter_mm=1.2,
                              needle_length_mm=10, same_direction_pitch_mm=42, tip_curvature_um=150,
                              arrangement="cross-needle (needles in four directions, Fig. 4 photo), stainless",
                              src="Sec. 2.1, Figs. 4-5"),
            "derived": dict(tip_radius_from_axis_mm=14, tip_to_wall_gap_mm=38,
                            active_length_mm_est=round(86 / 4 * 42), note="derived here, not stated; the paper calls "
                            "42 mm 'the same as the discharge gap', whereas 52 - 4 - 10 = 38 mm tip to wall"),
            "flow": "vertical tube, wet air in at the bottom, out at the top; condensate drained at the bottom; "
                    "cooling water in at the bottom of the jacket, out at the top (Fig. 2)",
            "power_supply": "negative DC 0-60 kV, current resolution 1 uA (Sec. 2.1)",
        },
        "fig6_VI": dict(conditions="inlet 70 C, 0.72 m/s, negative polarity, RH (at 70 C) 7/50/90 %", curves=f6,
                        src="Fig. 6 vector polylines (page 5 of the PDF)",
                        text_check="Sec. 3.1: at -16 kV 1683/1107/910 uA at RH 7/50/90 % -- matches the polylines"),
        "onset_breakdown": dict(onset_wet_kV=4.5, onset_dry_kV=5.2, breakdown_kV={"7": 20, "50": 24, "90": 26},
                                last_plotted_kV={"7": 18, "50": 22, "90": 24},
                                src="Sec. 3.1 text ('corona voltage about 4.5 kV in wet air, 0.7 kV lower than in dry "
                                    "air'; 'breakdown voltage about 20, 24 and 26 kV'); Fig. 6 first non-zero point: "
                                    "-5.2 kV at RH 7 %, -8 kV (first point after -4.5 kV) at 50/90 %"),
        "fig7_collection": dict(conditions="inlet 70 C, RH 67 %, cooling water ~20 C; 0 kV = cooled wall only",
                                V_kV=FIG7_V, N_kg_h=FIG7, src="Fig. 7a-d bar labels",
                                text_check="Sec. 3.2: +60/40/22/25 % at -12 kV vs 0 kV (= labels); text quotes 3.16 -> "
                                           "3.37 kg/h for -12 -> -20 kV at 0.72 m/s where the bars read 3.13 -> 3.34"),
        "fig8_outlet_T": dict(conditions="0.72 m/s, RH 67 %, cooling water ~20 C", curves=f8,
                              src="Fig. 8 vector polylines (page 8)",
                              text_check="Sec. 3.3 says the outlet temperature drop (0 -> -22 kV) was 5.88 C (70 C inlet) "
                                         "and 3.97 C (80 C); the plotted lines give 3.97 C for 70 C and 5.59 C for 80 C"),
        "fig9_inlet_T": dict(conditions="0.72 m/s, RH 67 %", V_kV=[0, -8, -12, -16, -20, -22],
                             N_kg_h={"70": [1.96, 2.56, 3.13, 3.20, 3.34, 3.31], "80": [1.64, 2.26, 2.78, 3.08, 3.33, 3.46]},
                             src="Fig. 9 bar labels"),
        "fig10_energy_eff_inlet_T": dict(V_kV=FIG13_V, eta_kg_kWh={"70": [659, 225, 108, 76.1], "80": [565, 210, 100, 76.4]},
                                         src="Fig. 10 bar labels"),
        "fig11_particles": dict(conditions="1.22 m/s, inlet 70 C, RH 67 %, cooling water ~20 C at 100 L/h; moxa smoke "
                                           "30 nm-10 um", V_kV=[0, -8, -12, -16, -20, -22],
                                N_kg_h={"without": [1.44, 1.58, 1.68, 1.93, 2.17, 2.38], "with": [1.51, 1.70, 1.79, 2.02, 2.26, 2.44]},
                                src="Fig. 11 bar labels (rotated)"),
        "fig13_energy_eff": dict(V_kV=FIG13_V, eta_kg_kWh=FIG13, src="Fig. 13 bar labels",
                                 text_check="Sec. 3.5 quotes 645/219/102 kg/kWh at 0.72 m/s where the bars read 659/225/108"),
        "table2_economics": dict(V_kV=[-12, -16, -20], eta_kg_kWh=[659, 225, 108], water_CNY_t=4.10,
                                 income_CNY_kWh=[2.70, 0.92, 0.44], power_CNY_kWh=0.50, net_CNY_kWh=[2.20, 0.42, -0.06],
                                 src="Table 2 (Sec. 3.5 text quotes 2.64 / 2.14 CNY at -12 kV)"),
        "derived_current_during_collection": dict(by_velocity=derived_I, conditions="RH 67 %, 70 C inlet, fog present"),
        "conditions_misc": dict(cooling_water_C=20, cooling_water_L_h=dict(value=100, stated_only_for="Sec. 3.4 runs"),
                                inlet_RH_pct=67, inlet_T_C=[70, 80], velocities_m_s=[0.72, 1.08, 1.38, 1.54],
                                velocity_definition="not stated; taken as the bulk velocity in the 104 mm tube"),
        "not_reported": ["inlet liquid (fog) loading", "fog droplet size distribution", "how the fog/steam is metered",
                         "wall or cooling-water outlet temperatures", "RH at the outlet (measured but not reported)",
                         "currents during the collection runs (only derivable from Eq. 3)",
                         "measurement uncertainty / repeats", "whether Fig. 6 was taken with the cooling on"],
        "mass_balance_derived": dict(by_velocity=mb, inventory=inv, T_out_0kV_C=T_out0,
                                     note="Vapor carried by the stated inlet state (70 C, RH 67 %) vs collected water. "
                                          "Even if the gas left saturated at the measured 0 kV outlet temperature, the "
                                          "wall can condense at most 'condensable...'; everything collected beyond that "
                                          "must have entered as liquid. At 0.72 m/s the collection at -20 kV exceeds the "
                                          "whole inlet vapor flow. The inlet liquid loading is therefore large "
                                          "(order 100 g/m^3 at 0.72 m/s) and unreported. Only the 0.72 m/s outlet temperature is measured (Fig. 8); "
                                          "it is used for every velocity, and since faster flow leaves warmer, the "
                                          "minimum liquid at higher velocity is a lower bound."),
    }
    (HERE / "data.json").write_text(json.dumps(data, indent=1))
    print(json.dumps(dict(fig6=f6, fig8=f8, I=derived_I, mb=mb), indent=1))


if __name__ == "__main__":
    main()
