# Rung 23: heat transfer in a wide, shallow water channel heated on one side (Forrest 2014)

The channel of a battery or power-module cold plate is wide, shallow and heated from one face. This rung
puts the turbulent heat-transfer model (SST, thermal wall function "auto", Kays Pr_t) against 463
tabulated local measurements in such a channel.

**Data.** Forrest, E.C., *Study of turbulent single-phase heat transfer and onset of nucleate boiling in
high aspect ratio mini-channels to support the MITR LEU conversion*, MIT PhD thesis 2014
(hdl:1721.1/92100); J. Heat Transfer 138(2) 021704 (2016). Appendix C, Table C1, transcribed from the PDF
text layer into `data/table_c1.json` (P, G, q'', z/D_h, T_b, T_w, Pr, Re, ε_Re, Nu, ε_Nu). Every row's Nu
recomputes from its q'', T_w and T_b (water conductivity at T_b) within 5%.
- **Test section:** gap 1.96 mm, width 55.9 mm (29:1, D_h 3.91 mm), channel 482.6 mm, vertical upflow; one
  wall (316 stainless, 1.52 mm) Joule-heated at uniform flux over 51 mm × 304.8 mm; the facing wall unheated.
- **Range:** Re 3 765 - 65 922, Pr 2.2 - 5.6, z/D_h 43.5 - 84.0, 66 conditions of 7 thermocouples.
- **Uncertainty:** each point's 95% band on Nu (about ±7-18%).

**Model** (`run_forrest.ts`): the channel's transverse centre as a 2-D plane channel, the heated wall at
uniform flux over the heated length (assumed centred: the thesis gives the lengths, not the offset), the
other wall adiabatic, constant properties at each condition's mean Re and Pr, uniform inflow with 5%
intensity at the channel inlet. 80 cells across the gap (first cell y+ 0.5-4.6).

## Results: all conditions (2026-12-16; `run_2026-12-16_all.log`, `run_2026-12-16_rerun_53_56_60.log`)

All 69 table rows (66 seven-thermocouple conditions plus three single-point repeats), 463 points.
Three conditions (Re 27 515, 43 995, 48 360) went NaN in the first run: the steady SIMPLEC spin-up
diverged at alpha_U 0.8 within a few SST updates, and the solver's own backoff restarted each short
chunk from a start that was already diverging. `cht.ts` now restarts the whole RANS spin-up (flow,
k, omega, nu_t) at 0.7x the momentum relaxation; the three converge, to the same Nu a fresh start at
alpha_U 0.6 gives (cond 53: 1.098 both ways). The rerun log replaces those three rows.

Geometric mean of Nu model / measured, by Reynolds number (Gnielinski's correlation for comparison):

| Re | Points | Model / exp | Range | In the 95% band | Within ±10% | Gnielinski / exp |
|---|---|---|---|---|---|---|
| < 5 000 (transitional) | 14 | 1.45 | 1.04-1.94 | 1 | 1 | 1.25 |
| 5 000 - 10 000 | 77 | 1.07 | 0.93-1.21 | 40 (52%) | 51 | 1.02 |
| 10 000 - 30 000 | 224 | 1.06 | 0.87-1.31 | 134 (60%) | 160 | 1.06 |
| >= 30 000 | 148 | 1.07 | 0.82-1.29 | 103 (70%) | 81 | 1.14 |
| **all Re >= 5 000** | **449** | **1.07** | 0.82-1.31 | **277 (62%)** | **292 (65%)** | 1.08 |

By Prandtl number (Re >= 5 000): Pr 5.4 0.98, 4.3 1.07, 3.6 1.10, 3.0 1.14, 2.6 1.08, 2.2 1.03; Gnielinski
0.94, 1.06, 1.11, 1.17, 1.12, 1.08.

- **Fully turbulent:** 7% above the measurements on average, the same offset as Gnielinski (8%); at
  Re >= 30 000 closer than Gnielinski (1.07 vs 1.14). 62% of points inside the measured 95% band.
- **The Pr 3.0 series** sits 14% high for both the model and the correlation, i.e. it is that data
  series (or its property evaluation) that differs, not something the model alone gets wrong.
- **Re < 5 000:** the measured Nu is transitional; SST, with no transition model, is fully turbulent
  there. A model limit shared by any SST code, not a discretisation error.
- The model's local Nu varies <2% over the thermocouple positions; the measured scatter is ±5-10% and
  partly position-to-position (thermocouple 6 reads low in nearly every condition).

## Earlier: 7 conditions (2026-12-15; `run_2026-12-15_7cond.log`)

| Re | Pr | Nu model / exp | Points in the 95% band | Gnielinski / exp |
|---|---|---|---|---|
| 3 859 | 5.4 | 1.83 | 0/7 | 1.53 |
| 5 066 | 5.4 | 1.08 | 2/7 | 0.96 |
| 7 529 | 5.4 | 1.02 | 7/7 | 0.95 |
| 30 260 | 5.4 | 0.91 | 7/7 | 0.92 |
| 32 546 | 3.6 | 1.12 | 4/7 | 1.14 |
| 33 982 | 2.6 | 1.14 | 1/7 | 1.17 |
| 55 034 | 2.2 | 0.94 | 7/7 | 1.06 |

- Fully turbulent (Re >= 7 500): within ±14%, tracking the Gnielinski correlation; 26 of 35 points inside
  the measured band.
- Re 3 859: the measured Nu (~18) is transitional; SST, with no transition model, is fully turbulent there.
  A model limit shared by any SST code, not a discretisation error.
