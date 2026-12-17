# El-Morsi (2002) spray-cooler validation: results

Blind: no constant tuned. Inputs from data.json; assumptions in run.py docstrings. Temperatures in C, humidity ratio w in g/kg dry air, dp in Pa. Measured w_out from exit dry/wet bulb (ASHRAE psychrometer eq., 101.325 kPa, as El-Morsi). Measured dp spans the whole 3.48 m test section incl. straighteners and screens (Fig. 3-13, digitized); StoneLab dp is the 1.82 m domain's static drop -- NOT like for like (see dp-increment row).

## Findings

- Both presets under-predict the transfer badly and almost identically: air-side cooling ~70-82% short, evaporation (runs 1-4) ~80-86% short, water-side heat in the condensation run (T3-6) 53% short (680 vs 1460 W).
- Cause in the model: the 33 deg full cone from an on-axis nozzle reaches the 0.1 m wall within ~0.3 m; 97-99% of the spray is captured by the wall film, and the film carries 80-90% of the absorbed heat. Turbulence model and drop model (hifi vs plain) therefore do not matter here.
- Measured-input uncertainty does not close the gap: D32 +-30%, GSD, v0 (continuity..Bernoulli) and cone half-angle 25-40 deg move T_air_out by <0.5 K against 3.5-8.5 K errors.
- The diagnostic rows show that even drops kept airborne the whole chamber, at the measured D32 (~3 mm), deliver ~1/3 of the measured heat; only El-Morsi's own 1.168 mm (D20) single size, kept airborne, approaches the measured water-side heat. The experiment's performance therefore depends on physics this case cannot isolate (wall splash/rebound -- El-Morsi needed a 50/50 reflect/escape bracket -- the wetted screen 5 cm past the nozzle, transverse gravity in the horizontal duct, and a photographic D32 that may miss fine drops).
- Horizontal rig (2026-10-25): CFDConfig.gravity now takes a vector. With gravity transverse to the duct (on the 3-D spray parcels; the axisymmetric gas has none along its axis) every run moves by <0.2 K (rows 'horizontal', 'horizontal_local' below): the 2-13 mm drops reach the wall within ~0.3 m either way. molecular_props='local' moves them <0.2 K too. What axisymmetry cannot represent -- the duct-floor rivulet, stratification and secondary flow of a horizontal duct -- would REDUCE the wetted-film area, not add transfer.
- 1-D wall-dominated bound (wall_check.py; table below): a water film covering the whole 1.52 m chamber wall at the water INLET temperature, Gnielinski Nu/Sh + Stefan, cools the air to within 0.1-0.6 K of the CFD and gives only 14-28 % of the measured air temperature drop (18-52 % of the air-side enthalpy duty in runs 2-4 and T3-6; run 1 is near-isenthalpic). The model is therefore doing what a wall-dominated exchanger can do; the rig was not wall-dominated. Its transfer happened on drops in flight (fine drops the photographs miss, splash/rebound off the film and the screen), which needs a drop-impact model and a measured drop-size distribution, not wall heat-transfer physics.
- T3-6's measured air-side split (SHR 0.92: 12 K of cooling with 0.4 g/kg of condensation onto 0.6-3.4 C water) is off the Lewis-analogy line the model follows (~0.28 g/kg per K); the measured exit humidity (wet bulb downstream of the spray, drift present) is the least trustworthy number.

## Outlet state, measured vs predicted

| run | quantity | inlet | measured | plain | hifi | El-Morsi reflect / escape |
|---|---|---|---|---|---|---|
| T3-5_run1 | T_air_out | 27.34 | 22.32 | 25.80 | 25.83 |  |
| | w_out | 7.18 | 9.19 | 7.61 | 7.60 | |
| | T_water_out | 14.83 | 14.83 | 14.98 | 14.97 |  |
| | dp (domain) | | 58.0 | 1.96 | 1.93 | |
| T3-5_run2 | T_air_out | 27.36 | 18.28 | 25.58 | 25.63 |  |
| | w_out | 7.18 | 10.42 | 7.64 | 7.63 | |
| | T_water_out | 14.57 | 14.72 | 14.69 | 14.68 |  |
| | dp (domain) | | 60.0 | 2.40 | 2.38 | |
| T3-5_run3 | T_air_out | 26.35 | 16.02 | 24.45 | 24.49 |  |
| | w_out | 6.89 | 10.65 | 7.50 | 7.48 | |
| | T_water_out | 14.70 | 14.84 | 14.75 | 14.74 |  |
| | dp (domain) | | 65.0 | 3.27 | 3.18 | |
| T3-5_run4 | T_air_out | 24.79 | 15.03 | 22.83 | 22.87 |  |
| | w_out | 7.08 | 10.19 | 7.65 | 7.64 | |
| | T_water_out | 14.07 | 14.29 | 14.12 | 14.12 |  |
| | dp (domain) | | 66.0 | 4.05 | 3.87 | |
| T3-6_cool_dehum | T_air_out | 30.52 | 18.56 | 26.77 | 26.89 | 10.26 / 25.96 |
| | w_out | 12.13 | 11.73 | 11.09 | 11.12 | |
| | T_water_out | 0.58 | 3.37 | 1.94 | 1.90 | 5.10 / 1.88 |
| | dp (domain) | | - | 3.24 | 3.21 | |

## Errors (predicted - measured)

Air-side cooling is normalized as the fraction of the measured air temperature drop: dT_err / (T_in - T_out,meas). w error as fraction of |w_in - w_out,meas| is shown too (tiny denominators in runs 1-4 are humidification).

| run | preset | dT_air K | dT_air / drop | dw g/kg | dw / change | dT_water K | dT_w / rise | Q_water meas / pred W | status |
|---|---|---|---|---|---|---|---|---|---|
| T3-5_run1 | plain | +3.48 | +69% | -1.586 | -79% | +0.15 | - | 7 / 48 | converged |
| T3-5_run1 | hifi | +3.51 | +70% | -1.593 | -79% | +0.14 | - | 7 / 46 | converged |
| T3-5_run2 | plain | +7.30 | +80% | -2.775 | -86% | -0.03 | - | 77 / 54 | converged |
| T3-5_run2 | hifi | +7.35 | +81% | -2.785 | -86% | -0.04 | - | 77 / 52 | converged |
| T3-5_run3 | plain | +8.43 | +82% | -3.152 | -84% | -0.09 | - | 91 / 27 | converged |
| T3-5_run3 | hifi | +8.47 | +82% | -3.164 | -84% | -0.10 | - | 91 / 26 | converged |
| T3-5_run4 | plain | +7.80 | +80% | -2.543 | -82% | -0.17 | - | 160 / 33 | converged |
| T3-5_run4 | hifi | +7.84 | +80% | -2.549 | -82% | -0.17 | - | 160 / 32 | converged |
| T3-6_cool_dehum | plain | +8.21 | +69% | -0.642 | -161% | -1.43 | -51% | 1460 / 702 | converged |
| T3-6_cool_dehum | hifi | +8.33 | +70% | -0.609 | -153% | -1.47 | -53% | 1460 / 680 | converged |

El-Morsi's FLUENT model on T3-6_cool_dehum: T_air_out error reflect -8.30 K, escape +7.40 K, mean of the two -0.45 K; T_water_out reflect +1.73, escape -1.49, mean +0.12 K.

dp increment relative to run 1 (spray-driven part; air flow also changes between runs): measured +2.0, +7.0, +8.0 Pa; hifi +0.4, +1.2, +1.9 Pa; plain +0.4, +1.3, +2.1 Pa.

## Spray inputs used (baseline)

| run | Q l/s | p kPa | D32 mm | sigma_ln | bins mm | v0 m/s | cone half deg | U air m/s |
|---|---|---|---|---|---|---|---|---|
| T3-5_run1 | 0.0820 | 24.0 | 3.94 | 0.85 | 1.89, 3.83, 6.59, 13.36 | 5.89 | 30.0 | 2.75 |
| T3-5_run2 | 0.1162 | 48.2 | 3.27 | 0.84 | 1.57, 3.18, 5.44, 10.99 | 8.35 | 31.8 | 2.34 |
| T3-5_run3 | 0.1526 | 83.2 | 2.63 | 0.83 | 1.28, 2.55, 4.34, 8.65 | 10.98 | 34.4 | 1.90 |
| T3-5_run4 | 0.1730 | 106.9 | 2.37 | 0.81 | 1.16, 2.29, 3.85, 7.58 | 12.44 | 34.3 | 1.65 |
| T3-6_cool_dehum | 0.1235 | 54.4 | 3.12 | 0.84 | 1.51, 3.04, 5.20, 10.48 | 8.88 | 32.6 | 3.01 |

## Sensitivity (hifi)

| run | variant | T_air_out | dT vs base | w_out g/kg | T_water_out | dT_w vs base | wall/bottom/top fate | status |
|---|---|---|---|---|---|---|---|---|
| T3-5_run1 | baseline | 25.83 | +0.00 | 7.600 | 14.97 | +0.00 | 0.97/0.03/0.00 | converged |
| T3-5_run1 | grid | 25.80 | -0.03 | 7.609 | 14.97 | +0.00 | 0.97/0.03/0.00 | converged |
| T3-5_run1 | seed1 | 25.84 | +0.01 | 7.597 | 14.97 | -0.00 | 0.99/0.01/0.00 | converged |
| T3-5_run1 | seed2 | 25.83 | -0.00 | 7.601 | 14.97 | +0.00 | 0.98/0.02/0.00 | converged |
| T3-5_run1 | d32_x0.7 | 25.68 | -0.15 | 7.650 | 14.98 | +0.01 | 0.97/0.03/0.00 | converged |
| T3-5_run1 | d32_x1.3 | 25.89 | +0.06 | 7.578 | 14.97 | -0.00 | 0.97/0.03/0.00 | converged |
| T3-5_run1 | gsd_1.5 | 25.86 | +0.02 | 7.591 | 14.97 | -0.00 | 0.97/0.03/0.00 | converged |
| T3-5_run1 | v0_continuity | 25.79 | -0.04 | 7.614 | 14.97 | +0.00 | 0.97/0.03/0.00 | converged |
| T3-5_run1 | v0_bernoulli | 25.85 | +0.02 | 7.592 | 14.97 | -0.00 | 0.97/0.02/0.00 | converged |
| T3-5_run1 | cone_half_25 | 25.82 | -0.01 | 7.605 | 14.97 | -0.00 | 0.96/0.04/0.00 | converged |
| T3-5_run1 | cone_half_40 | 25.83 | -0.00 | 7.598 | 14.98 | +0.00 | 0.98/0.02/0.00 | converged |
| T3-5_run1 | horizontal | 25.82 | -0.01 | 7.601 | 14.97 | +0.00 | 0.99/0.01/0.00 | converged |
| T3-5_run1 | horizontal_local | 25.89 | +0.06 | 7.605 | 14.95 | -0.02 | 0.99/0.01/0.00 | converged |
| T3-5_run1 | vertical_local | 25.90 | +0.07 | 7.603 | 14.95 | -0.02 | 0.97/0.03/0.00 | converged |
| T3-5_run2 | baseline | 25.63 | +0.00 | 7.631 | 14.68 | +0.00 | 0.98/0.02/0.00 | converged |
| T3-5_run2 | grid | 25.60 | -0.03 | 7.639 | 14.68 | +0.00 | 0.97/0.02/0.00 | converged |
| T3-5_run2 | seed1 | 25.64 | +0.01 | 7.627 | 14.68 | -0.00 | 0.99/0.01/0.00 | converged |
| T3-5_run2 | seed2 | 25.62 | -0.01 | 7.633 | 14.68 | +0.00 | 0.98/0.02/0.00 | converged |
| T3-5_run2 | d32_x0.7 | 25.40 | -0.23 | 7.703 | 14.69 | +0.01 | 0.98/0.02/0.00 | converged |
| T3-5_run2 | d32_x1.3 | 25.73 | +0.10 | 7.598 | 14.68 | -0.00 | 0.98/0.02/0.00 | converged |
| T3-5_run2 | gsd_1.5 | 25.67 | +0.04 | 7.619 | 14.68 | -0.00 | 0.98/0.02/0.00 | converged |
| T3-5_run2 | v0_continuity | 25.57 | -0.06 | 7.650 | 14.68 | +0.00 | 0.98/0.02/0.00 | converged |
| T3-5_run2 | v0_bernoulli | 25.66 | +0.03 | 7.621 | 14.68 | -0.00 | 0.98/0.02/0.00 | converged |
| T3-5_run2 | cone_half_25 | 25.60 | -0.03 | 7.645 | 14.68 | +0.00 | 0.96/0.03/0.00 | converged |
| T3-5_run2 | cone_half_40 | 25.65 | +0.02 | 7.623 | 14.68 | +0.00 | 0.99/0.01/0.00 | converged |
| T3-5_run2 | horizontal | 25.62 | -0.01 | 7.635 | 14.68 | +0.00 | 0.99/0.01/0.00 | converged |
| T3-5_run2 | horizontal_local | 25.69 | +0.06 | 7.639 | 14.67 | -0.01 | 0.99/0.01/0.00 | converged |
| T3-5_run2 | vertical_local | 25.71 | +0.07 | 7.634 | 14.67 | -0.01 | 0.98/0.02/0.00 | converged |
| T3-5_run3 | baseline | 24.49 | +0.00 | 7.485 | 14.74 | +0.00 | 0.98/0.01/0.00 | converged |
| T3-5_run3 | grid | 24.46 | -0.04 | 7.498 | 14.75 | +0.00 | 0.98/0.02/0.00 | converged |
| T3-5_run3 | seed1 | 24.52 | +0.02 | 7.477 | 14.74 | -0.00 | 0.99/0.01/0.00 | converged |
| T3-5_run3 | seed2 | 24.49 | -0.01 | 7.488 | 14.74 | +0.00 | 0.98/0.01/0.00 | converged |
| T3-5_run3 | d32_x0.7 | 24.15 | -0.35 | 7.612 | 14.75 | +0.00 | 0.98/0.01/0.00 | converged |
| T3-5_run3 | d32_x1.3 | 24.65 | +0.15 | 7.428 | 14.74 | -0.00 | 0.98/0.01/0.00 | converged |
| T3-5_run3 | gsd_1.5 | 24.55 | +0.06 | 7.464 | 14.74 | -0.00 | 0.98/0.01/0.00 | converged |
| T3-5_run3 | v0_continuity | 24.41 | -0.08 | 7.516 | 14.75 | +0.00 | 0.98/0.02/0.00 | converged |
| T3-5_run3 | v0_bernoulli | 24.54 | +0.04 | 7.468 | 14.74 | -0.00 | 0.98/0.01/0.00 | converged |
| T3-5_run3 | cone_half_25 | 24.40 | -0.10 | 7.525 | 14.74 | +0.00 | 0.97/0.03/0.00 | converged |
| T3-5_run3 | cone_half_40 | 24.53 | +0.03 | 7.471 | 14.74 | +0.00 | 0.99/0.01/0.00 | converged |
| T3-5_run3 | horizontal | 24.49 | -0.00 | 7.487 | 14.74 | -0.00 | 0.99/0.01/0.00 | converged |
| T3-5_run3 | horizontal_local | 24.56 | +0.07 | 7.490 | 14.74 | -0.01 | 0.99/0.01/0.00 | converged |
| T3-5_run3 | vertical_local | 24.57 | +0.07 | 7.488 | 14.74 | -0.01 | 0.98/0.01/0.00 | converged |
| T3-5_run4 | baseline | 22.87 | +0.00 | 7.644 | 14.12 | +0.00 | 0.98/0.01/0.00 | converged |
| T3-5_run4 | grid | 22.84 | -0.03 | 7.654 | 14.12 | +0.00 | 0.98/0.02/0.00 | converged |
| T3-5_run4 | seed1 | 22.91 | +0.04 | 7.630 | 14.12 | -0.00 | 0.99/0.01/0.00 | converged |
| T3-5_run4 | seed2 | 22.87 | +0.00 | 7.643 | 14.12 | -0.00 | 0.99/0.01/0.00 | converged |
| T3-5_run4 | d32_x0.7 | 22.46 | -0.41 | 7.779 | 14.12 | +0.01 | 0.98/0.01/0.00 | converged |
| T3-5_run4 | d32_x1.3 | 23.07 | +0.20 | 7.576 | 14.11 | -0.00 | 0.98/0.01/0.00 | converged |
| T3-5_run4 | gsd_1.5 | 22.93 | +0.06 | 7.622 | 14.12 | -0.00 | 0.98/0.01/0.00 | converged |
| T3-5_run4 | v0_continuity | 22.77 | -0.10 | 7.677 | 14.12 | +0.00 | 0.98/0.02/0.00 | converged |
| T3-5_run4 | v0_bernoulli | 22.92 | +0.05 | 7.626 | 14.12 | -0.00 | 0.98/0.01/0.00 | converged |
| T3-5_run4 | cone_half_25 | 22.75 | -0.12 | 7.687 | 14.12 | +0.00 | 0.97/0.03/0.00 | converged |
| T3-5_run4 | cone_half_40 | 22.93 | +0.06 | 7.621 | 14.12 | -0.00 | 0.99/0.01/0.00 | converged |
| T3-5_run4 | horizontal | 22.88 | +0.01 | 7.641 | 14.12 | -0.00 | 0.99/0.01/0.00 | converged |
| T3-5_run4 | horizontal_local | 22.95 | +0.08 | 7.643 | 14.11 | -0.01 | 0.99/0.01/0.00 | converged |
| T3-5_run4 | vertical_local | 22.94 | +0.08 | 7.646 | 14.11 | -0.01 | 0.98/0.01/0.00 | converged |
| T3-6_cool_dehum | baseline | 26.89 | +0.00 | 11.119 | 1.90 | +0.00 | 0.98/0.02/0.00 | converged |
| T3-6_cool_dehum | grid | 26.84 | -0.05 | 11.106 | 1.91 | +0.02 | 0.98/0.02/0.00 | converged |
| T3-6_cool_dehum | seed1 | 26.92 | +0.03 | 11.128 | 1.88 | -0.01 | 0.99/0.01/0.00 | converged |
| T3-6_cool_dehum | seed2 | 26.88 | -0.01 | 11.117 | 1.90 | +0.00 | 0.99/0.02/0.00 | converged |
| T3-6_cool_dehum | d32_x0.7 | 26.45 | -0.44 | 10.996 | 2.06 | +0.16 | 0.98/0.02/0.00 | converged |
| T3-6_cool_dehum | d32_x1.3 | 27.08 | +0.20 | 11.174 | 1.82 | -0.07 | 0.98/0.02/0.00 | converged |
| T3-6_cool_dehum | gsd_1.5 | 26.96 | +0.07 | 11.140 | 1.87 | -0.03 | 0.98/0.02/0.00 | converged |
| T3-6_cool_dehum | v0_continuity | 26.77 | -0.12 | 11.085 | 1.94 | +0.04 | 0.98/0.02/0.00 | converged |
| T3-6_cool_dehum | v0_bernoulli | 26.95 | +0.06 | 11.136 | 1.87 | -0.02 | 0.98/0.02/0.00 | converged |
| T3-6_cool_dehum | cone_half_25 | 26.84 | -0.05 | 11.105 | 1.91 | +0.02 | 0.97/0.03/0.00 | converged |
| T3-6_cool_dehum | cone_half_40 | 26.93 | +0.04 | 11.130 | 1.88 | -0.01 | 0.99/0.01/0.00 | converged |
| T3-6_cool_dehum | horizontal | 26.89 | -0.00 | 11.118 | 1.90 | +0.00 | 0.99/0.01/0.00 | converged |
| T3-6_cool_dehum | horizontal_local | 27.05 | +0.16 | 11.111 | 1.87 | -0.03 | 0.99/0.01/0.00 | converged |
| T3-6_cool_dehum | vertical_local | 27.05 | +0.16 | 11.111 | 1.87 | -0.03 | 0.98/0.02/0.00 | converged |

## Diagnostic (NOT blind, not a fit): near-axial cone, drops kept off the wall

| run | variant | T_air_out (meas) | w_out g/kg (meas) | T_water_out (meas) | Q_drops W | Q_film W | wall/bottom fate |
|---|---|---|---|---|---|---|---|
| T3-5_run1 | baseline | 25.83 (22.32) | 7.60 (9.19) | 14.97 (14.83) | 3 | 43 | 0.97/0.03 |
| T3-5_run1 | diag_cone_half_5 | 26.20 (22.32) | 7.55 (9.19) | 14.90 (14.83) | 12 | 9 | 0.10/0.90 |
| T3-5_run1 | diag_cone_half_12 | 25.85 (22.32) | 7.61 (9.19) | 14.96 (14.83) | 7 | 34 | 0.85/0.15 |
| T3-5_run1 | diag_elmorsi_d1.168 | 24.97 (22.32) | 7.89 (9.19) | 15.02 (14.83) | 18 | 42 | 0.97/0.02 |
| T3-5_run1 | diag_elmorsi_d1.168_cone5 | 23.43 (22.32) | 8.44 (9.19) | 15.08 (14.83) | 65 | 12 | 0.12/0.88 |
| T3-5_run2 | baseline | 25.63 (18.28) | 7.63 (10.42) | 14.68 (14.72) | 6 | 46 | 0.98/0.02 |
| T3-5_run2 | diag_cone_half_5 | 25.58 (18.28) | 7.71 (10.42) | 14.65 (14.72) | 23 | 15 | 0.22/0.78 |
| T3-5_run2 | diag_cone_half_12 | 25.48 (18.28) | 7.70 (10.42) | 14.68 (14.72) | 13 | 37 | 0.87/0.13 |
| T3-5_run2 | diag_elmorsi_d1.168 | 24.72 (18.28) | 7.91 (10.42) | 14.72 (14.72) | 24 | 45 | 0.98/0.02 |
| T3-5_run2 | diag_elmorsi_d1.168_cone5 | 22.56 (18.28) | 8.60 (10.42) | 14.81 (14.72) | 89 | 18 | 0.18/0.82 |
| T3-5_run3 | baseline | 24.49 (16.02) | 7.48 (10.65) | 14.74 (14.84) | 3 | 23 | 0.98/0.01 |
| T3-5_run3 | diag_cone_half_5 | 23.77 (16.02) | 7.79 (10.65) | 14.74 (14.84) | 13 | 9 | 0.26/0.74 |
| T3-5_run3 | diag_cone_half_12 | 24.07 (16.02) | 7.66 (10.65) | 14.75 (14.84) | 7 | 19 | 0.88/0.12 |
| T3-5_run3 | diag_elmorsi_d1.168 | 23.66 (16.02) | 7.79 (10.65) | 14.76 (14.84) | 8 | 23 | 0.98/0.01 |
| T3-5_run3 | diag_elmorsi_d1.168_cone5 | 21.03 (16.02) | 8.72 (10.65) | 14.80 (14.84) | 42 | 11 | 0.20/0.80 |
| T3-5_run4 | baseline | 22.87 (15.03) | 7.64 (10.19) | 14.12 (14.29) | 6 | 26 | 0.98/0.01 |
| T3-5_run4 | diag_cone_half_5 | 21.78 (15.03) | 8.04 (10.19) | 14.13 (14.29) | 27 | 11 | 0.27/0.73 |
| T3-5_run4 | diag_cone_half_12 | 22.29 (15.03) | 7.85 (10.19) | 14.12 (14.29) | 15 | 21 | 0.88/0.11 |
| T3-5_run4 | diag_elmorsi_d1.168 | 22.08 (15.03) | 7.90 (10.19) | 14.13 (14.29) | 15 | 26 | 0.98/0.01 |
| T3-5_run4 | diag_elmorsi_d1.168_cone5 | 19.37 (15.03) | 8.76 (10.19) | 14.18 (14.29) | 63 | 13 | 0.21/0.79 |
| T3-6_cool_dehum | baseline | 26.89 (18.56) | 11.12 (11.73) | 1.90 (3.37) | 115 | 565 | 0.98/0.02 |
| T3-6_cool_dehum | diag_cone_half_5 | 27.04 (18.56) | 11.17 (11.73) | 1.84 (3.37) | 461 | 189 | 0.22/0.78 |
| T3-6_cool_dehum | diag_cone_half_12 | 26.67 (18.56) | 11.06 (11.73) | 1.97 (3.37) | 270 | 450 | 0.87/0.13 |
| T3-6_cool_dehum | diag_elmorsi_d1.168 | 25.29 (18.56) | 10.67 (11.73) | 2.47 (3.37) | 428 | 551 | 0.98/0.02 |
| T3-6_cool_dehum | diag_elmorsi_d1.168_cone5 | 21.39 (18.56) | 9.65 (11.73) | 3.85 (3.37) | 1459 | 231 | 0.20/0.80 |

## Closure

| run | preset | tag | water residual | energy residual | spray fates wall/bottom/top/hover | momentum no. | heat to drops / film W | mean deposition z m (nozzle 1.50) | s |
|---|---|---|---|---|---|---|---|---|---|
| T3-5_run1 | plain | baseline | +1.1e-05 | -1.3e-06 | 0.97/0.03/0.00/0.000 | 0.23 | 4 / 44 | 1.16 | 2 |
| T3-5_run1 | hifi | baseline | +1.1e-05 | -1.3e-06 | 0.97/0.03/0.00/0.000 | 0.23 | 3 / 43 | 1.16 | 3 |
| T3-5_run2 | plain | baseline | +1.2e-05 | -1.3e-06 | 0.98/0.02/0.00/0.000 | 0.52 | 7 / 47 | 1.18 | 2 |
| T3-5_run2 | hifi | baseline | +1.2e-05 | -1.3e-06 | 0.98/0.02/0.00/0.000 | 0.51 | 6 / 46 | 1.19 | 3 |
| T3-5_run3 | plain | baseline | +1.8e-05 | -6.9e-07 | 0.98/0.02/0.00/0.000 | 1.26 | 3 / 24 | 1.21 | 2 |
| T3-5_run3 | hifi | baseline | +1.7e-05 | -6.8e-07 | 0.98/0.01/0.00/0.000 | 1.22 | 3 / 23 | 1.21 | 3 |
| T3-5_run4 | plain | baseline | +1.7e-05 | -8.0e-07 | 0.98/0.01/0.00/0.000 | 2.16 | 7 / 26 | 1.20 | 2 |
| T3-5_run4 | hifi | baseline | +1.7e-05 | -7.9e-07 | 0.98/0.01/0.00/0.000 | 2.08 | 6 / 26 | 1.21 | 3 |
| T3-6_cool_dehum | plain | baseline | -1.4e-05 | -3.0e-05 | 0.98/0.02/0.00/0.000 | 0.39 | 123 / 578 | 1.19 | 2 |
| T3-6_cool_dehum | hifi | baseline | -1.3e-05 | -2.9e-05 | 0.98/0.02/0.00/0.000 | 0.39 | 115 / 565 | 1.19 | 3 |
| T3-5_run1 | hifi_fine | grid | +1.3e-05 | -1.4e-06 | 0.97/0.03/0.00/0.000 | 0.23 | 3 / 44 | 1.16 | 18 |
| T3-5_run2 | hifi_fine | grid | +1.5e-05 | -1.5e-06 | 0.97/0.02/0.00/0.000 | 0.51 | 6 / 47 | 1.18 | 18 |
| T3-5_run3 | hifi_fine | grid | +2.3e-05 | -7.5e-07 | 0.98/0.02/0.00/0.000 | 1.23 | 3 / 24 | 1.20 | 18 |
| T3-5_run4 | hifi_fine | grid | +2.3e-05 | -9.3e-07 | 0.98/0.02/0.00/0.000 | 2.11 | 6 / 26 | 1.20 | 18 |
| T3-6_cool_dehum | hifi_fine | grid | -1.5e-05 | -3.4e-05 | 0.98/0.02/0.00/0.000 | 0.39 | 118 / 570 | 1.19 | 19 |
| T3-5_run1 | hifi | seed1 | +1.0e-05 | -1.3e-06 | 0.99/0.01/0.00/0.000 | 0.22 | 3 / 43 | 1.17 | 5 |
| T3-5_run1 | hifi | seed2 | +1.1e-05 | -1.3e-06 | 0.98/0.02/0.00/0.000 | 0.23 | 3 / 43 | 1.17 | 6 |
| T3-5_run2 | hifi | seed1 | +1.2e-05 | -1.3e-06 | 0.99/0.01/0.00/0.000 | 0.49 | 5 / 46 | 1.20 | 5 |
| T3-5_run2 | hifi | seed2 | +1.2e-05 | -1.3e-06 | 0.98/0.02/0.00/0.000 | 0.52 | 6 / 46 | 1.19 | 4 |
| T3-5_run3 | hifi | seed1 | +1.8e-05 | -6.8e-07 | 0.99/0.01/0.00/0.000 | 1.17 | 2 / 23 | 1.22 | 4 |
| T3-5_run3 | hifi | seed2 | +1.8e-05 | -6.8e-07 | 0.98/0.01/0.00/0.000 | 1.24 | 3 / 23 | 1.22 | 3 |
| T3-5_run4 | hifi | seed1 | +1.7e-05 | -7.9e-07 | 0.99/0.01/0.00/0.000 | 2.00 | 6 / 26 | 1.22 | 3 |
| T3-5_run4 | hifi | seed2 | +1.7e-05 | -8.0e-07 | 0.99/0.01/0.00/0.000 | 2.12 | 6 / 26 | 1.22 | 3 |
| T3-6_cool_dehum | hifi | seed1 | -1.3e-05 | -2.9e-05 | 0.99/0.01/0.00/0.000 | 0.37 | 109 / 565 | 1.20 | 3 |
| T3-6_cool_dehum | hifi | seed2 | -1.4e-05 | -3.0e-05 | 0.99/0.02/0.00/0.000 | 0.39 | 118 / 563 | 1.20 | 3 |
| T3-5_run1 | hifi | d32_x0.7 | +1.1e-05 | -1.3e-06 | 0.97/0.03/0.00/0.000 | 0.36 | 5 / 43 | 1.16 | 3 |
| T3-5_run1 | hifi | d32_x1.3 | +1.1e-05 | -1.3e-06 | 0.97/0.03/0.00/0.000 | 0.16 | 2 / 43 | 1.16 | 3 |
| T3-5_run1 | hifi | gsd_1.5 | +1.1e-05 | -1.3e-06 | 0.97/0.03/0.00/0.000 | 0.22 | 3 / 43 | 1.16 | 3 |
| T3-5_run1 | hifi | v0_continuity | +1.1e-05 | -1.3e-06 | 0.97/0.03/0.00/0.000 | 0.23 | 4 / 43 | 1.16 | 3 |
| T3-5_run1 | hifi | v0_bernoulli | +1.1e-05 | -1.3e-06 | 0.97/0.02/0.00/0.000 | 0.23 | 3 / 43 | 1.17 | 3 |
| T3-5_run1 | hifi | cone_half_25 | +1.1e-05 | -1.3e-06 | 0.96/0.04/0.00/0.000 | 0.27 | 4 / 42 | 1.10 | 3 |
| T3-5_run1 | hifi | cone_half_40 | +1.0e-05 | -1.3e-06 | 0.98/0.02/0.00/0.000 | 0.17 | 2 / 45 | 1.25 | 3 |
| T3-5_run2 | hifi | d32_x0.7 | +1.3e-05 | -1.3e-06 | 0.98/0.02/0.00/0.000 | 0.79 | 10 / 46 | 1.19 | 3 |
| T3-5_run2 | hifi | d32_x1.3 | +1.2e-05 | -1.3e-06 | 0.98/0.02/0.00/0.000 | 0.37 | 4 / 46 | 1.19 | 3 |
| T3-5_run2 | hifi | gsd_1.5 | +1.2e-05 | -1.3e-06 | 0.98/0.02/0.00/0.000 | 0.48 | 5 / 46 | 1.19 | 3 |
| T3-5_run2 | hifi | v0_continuity | +1.2e-05 | -1.3e-06 | 0.98/0.02/0.00/0.000 | 0.49 | 7 / 46 | 1.18 | 3 |
| T3-5_run2 | hifi | v0_bernoulli | +1.2e-05 | -1.3e-06 | 0.98/0.02/0.00/0.000 | 0.53 | 5 / 46 | 1.19 | 3 |
| T3-5_run2 | hifi | cone_half_25 | +1.2e-05 | -1.3e-06 | 0.96/0.03/0.00/0.000 | 0.64 | 7 / 44 | 1.11 | 3 |
| T3-5_run2 | hifi | cone_half_40 | +1.2e-05 | -1.3e-06 | 0.99/0.01/0.00/0.000 | 0.41 | 5 / 47 | 1.24 | 3 |
| T3-5_run3 | hifi | d32_x0.7 | +1.7e-05 | -6.9e-07 | 0.98/0.01/0.00/0.000 | 1.87 | 5 / 23 | 1.21 | 3 |
| T3-5_run3 | hifi | d32_x1.3 | +1.8e-05 | -6.7e-07 | 0.98/0.01/0.00/0.000 | 0.88 | 2 / 23 | 1.21 | 3 |
| T3-5_run3 | hifi | gsd_1.5 | +1.8e-05 | -6.8e-07 | 0.98/0.01/0.00/0.000 | 1.16 | 2 / 23 | 1.21 | 3 |
| T3-5_run3 | hifi | v0_continuity | +1.8e-05 | -6.9e-07 | 0.98/0.02/0.00/0.000 | 1.11 | 3 / 23 | 1.21 | 3 |
| T3-5_run3 | hifi | v0_bernoulli | +1.7e-05 | -6.7e-07 | 0.98/0.01/0.00/0.000 | 1.30 | 2 / 23 | 1.21 | 3 |
| T3-5_run3 | hifi | cone_half_25 | +1.9e-05 | -6.8e-07 | 0.97/0.03/0.00/0.000 | 1.63 | 3 / 22 | 1.11 | 3 |
| T3-5_run3 | hifi | cone_half_40 | +1.7e-05 | -6.7e-07 | 0.99/0.01/0.00/0.000 | 1.05 | 2 / 24 | 1.25 | 3 |
| T3-5_run4 | hifi | d32_x0.7 | +1.5e-05 | -7.7e-07 | 0.98/0.01/0.00/0.000 | 3.20 | 10 / 26 | 1.21 | 3 |
| T3-5_run4 | hifi | d32_x1.3 | +1.7e-05 | -7.9e-07 | 0.98/0.01/0.00/0.000 | 1.51 | 4 / 26 | 1.21 | 3 |
| T3-5_run4 | hifi | gsd_1.5 | +1.7e-05 | -7.9e-07 | 0.98/0.01/0.00/0.000 | 1.99 | 5 / 26 | 1.21 | 3 |
| T3-5_run4 | hifi | v0_continuity | +1.7e-05 | -7.9e-07 | 0.98/0.02/0.00/0.000 | 1.87 | 7 / 26 | 1.21 | 3 |
| T3-5_run4 | hifi | v0_bernoulli | +1.7e-05 | -7.9e-07 | 0.98/0.01/0.00/0.000 | 2.24 | 5 / 26 | 1.21 | 3 |
| T3-5_run4 | hifi | cone_half_25 | +1.9e-05 | -8.1e-07 | 0.97/0.03/0.00/0.000 | 2.79 | 8 / 24 | 1.11 | 3 |
| T3-5_run4 | hifi | cone_half_40 | +1.6e-05 | -7.9e-07 | 0.99/0.01/0.00/0.000 | 1.79 | 5 / 26 | 1.25 | 3 |
| T3-6_cool_dehum | hifi | d32_x0.7 | -1.4e-05 | -3.0e-05 | 0.98/0.02/0.00/0.000 | 0.60 | 202 / 561 | 1.20 | 3 |
| T3-6_cool_dehum | hifi | d32_x1.3 | -1.3e-05 | -2.9e-05 | 0.98/0.02/0.00/0.000 | 0.28 | 76 / 566 | 1.19 | 3 |
| T3-6_cool_dehum | hifi | gsd_1.5 | -1.3e-05 | -2.9e-05 | 0.98/0.02/0.00/0.000 | 0.37 | 100 / 565 | 1.19 | 3 |
| T3-6_cool_dehum | hifi | v0_continuity | -1.4e-05 | -3.0e-05 | 0.98/0.02/0.00/0.000 | 0.38 | 139 / 563 | 1.19 | 3 |
| T3-6_cool_dehum | hifi | v0_bernoulli | -1.3e-05 | -2.9e-05 | 0.98/0.02/0.00/0.000 | 0.40 | 103 / 565 | 1.20 | 3 |
| T3-6_cool_dehum | hifi | cone_half_25 | -1.4e-05 | -3.1e-05 | 0.97/0.03/0.00/0.000 | 0.49 | 145 / 543 | 1.11 | 3 |
| T3-6_cool_dehum | hifi | cone_half_40 | -1.3e-05 | -2.9e-05 | 0.99/0.01/0.00/0.000 | 0.32 | 95 / 577 | 1.25 | 3 |
| T3-5_run1 | hifi | diag_cone_half_5 | +2.6e-05 | -1.7e-06 | 0.10/0.90/0.00/0.000 | 0.82 | 12 / 9 | 0.12 | 3 |
| T3-5_run1 | hifi | diag_cone_half_12 | +1.4e-05 | -1.4e-06 | 0.85/0.15/0.00/0.000 | 0.51 | 7 / 34 | 0.75 | 3 |
| T3-5_run2 | hifi | diag_cone_half_5 | +3.6e-05 | -2.1e-06 | 0.22/0.78/0.00/0.000 | 1.93 | 23 / 15 | 0.15 | 3 |
| T3-5_run2 | hifi | diag_cone_half_12 | +1.6e-05 | -1.4e-06 | 0.87/0.13/0.00/0.000 | 1.18 | 13 / 37 | 0.75 | 3 |
| T3-5_run3 | hifi | diag_cone_half_5 | +6.8e-05 | -9.6e-07 | 0.26/0.74/0.00/0.000 | 5.00 | 13 / 9 | 0.18 | 3 |
| T3-5_run3 | hifi | diag_cone_half_12 | +2.3e-05 | -6.7e-07 | 0.88/0.12/0.00/0.000 | 3.02 | 7 / 19 | 0.78 | 3 |
| T3-5_run4 | hifi | diag_cone_half_5 | +9.6e-05 | -1.8e-06 | 0.27/0.73/0.00/0.000 | 8.62 | 27 / 11 | 0.18 | 3 |
| T3-5_run4 | hifi | diag_cone_half_12 | +2.7e-05 | -8.5e-07 | 0.88/0.11/0.00/0.000 | 5.20 | 15 / 21 | 0.78 | 3 |
| T3-6_cool_dehum | hifi | diag_cone_half_5 | -3.3e-05 | -7.5e-05 | 0.22/0.78/0.00/0.000 | 1.48 | 461 / 189 | 0.16 | 3 |
| T3-6_cool_dehum | hifi | diag_cone_half_12 | -1.7e-05 | -3.8e-05 | 0.87/0.13/0.00/0.000 | 0.91 | 270 / 450 | 0.76 | 3 |
| T3-5_run1 | hifi | diag_elmorsi_d1.168 | +1.4e-05 | -1.4e-06 | 0.97/0.02/0.00/0.000 | 0.97 | 18 / 42 | 1.17 | 3 |
| T3-5_run1 | hifi | diag_elmorsi_d1.168_cone5 | +1.3e-04 | -6.3e-06 | 0.12/0.88/0.00/0.000 | 3.08 | 65 / 12 | 0.19 | 3 |
| T3-5_run2 | hifi | diag_elmorsi_d1.168 | +1.4e-05 | -1.4e-06 | 0.98/0.02/0.00/0.000 | 1.67 | 24 / 45 | 1.19 | 3 |
| T3-5_run2 | hifi | diag_elmorsi_d1.168_cone5 | +7.2e-05 | -5.2e-06 | 0.18/0.82/0.00/0.000 | 5.90 | 89 / 18 | 0.20 | 4 |
| T3-5_run3 | hifi | diag_elmorsi_d1.168 | +1.8e-05 | -7.1e-07 | 0.98/0.01/0.00/0.000 | 3.07 | 8 / 23 | 1.21 | 3 |
| T3-5_run3 | hifi | diag_elmorsi_d1.168_cone5 | +3.1e-04 | -2.9e-06 | 0.20/0.80/0.00/0.000 | 12.09 | 42 / 11 | 0.22 | 4 |
| T3-5_run4 | hifi | diag_elmorsi_d1.168 | +1.6e-05 | -7.7e-07 | 0.98/0.01/0.00/0.000 | 4.68 | 15 / 26 | 1.21 | 3 |
| T3-5_run4 | hifi | diag_elmorsi_d1.168_cone5 | +2.7e-04 | -5.4e-06 | 0.21/0.79/0.00/0.000 | 18.60 | 63 / 13 | 0.22 | 4 |
| T3-6_cool_dehum | hifi | diag_elmorsi_d1.168 | -1.6e-05 | -3.3e-05 | 0.98/0.02/0.00/0.000 | 1.20 | 428 / 551 | 1.20 | 3 |
| T3-6_cool_dehum | hifi | diag_elmorsi_d1.168_cone5 | -1.0e-04 | -1.7e-04 | 0.20/0.80/0.00/0.000 | 4.30 | 1459 / 231 | 0.21 | 3 |
| T3-5_run1 | hifi | horizontal | -2.1e-07 | +2.8e-10 | 0.99/0.01/0.00/0.000 | 0.21 | 3 / 43 | 1.17 | 34 |
| T3-5_run1 | hifi | horizontal_local | +4.2e-08 | -1.2e-09 | 0.99/0.01/0.00/0.000 | 0.21 | 3 / 36 | 1.17 | 34 |
| T3-5_run1 | hifi | vertical_local | -6.1e-09 | -2.9e-10 | 0.97/0.03/0.00/0.000 | 0.23 | 3 / 35 | 1.16 | 21 |
| T3-5_run2 | hifi | horizontal | +5.7e-08 | +4.6e-10 | 0.99/0.01/0.00/0.000 | 0.49 | 6 / 46 | 1.19 | 43 |
| T3-5_run2 | hifi | horizontal_local | -1.3e-07 | +5.5e-09 | 0.99/0.01/0.00/0.000 | 0.49 | 6 / 39 | 1.19 | 42 |
| T3-5_run2 | hifi | vertical_local | -8.4e-09 | -5.3e-10 | 0.98/0.02/0.00/0.000 | 0.51 | 6 / 39 | 1.19 | 21 |
| T3-5_run3 | hifi | horizontal | +9.7e-07 | -1.6e-09 | 0.99/0.01/0.00/0.000 | 1.19 | 3 / 23 | 1.21 | 31 |
| T3-5_run3 | hifi | horizontal_local | -3.0e-07 | -4.6e-09 | 0.99/0.01/0.00/0.000 | 1.19 | 3 / 17 | 1.21 | 33 |
| T3-5_run3 | hifi | vertical_local | -2.9e-08 | -9.5e-10 | 0.98/0.01/0.00/0.000 | 1.22 | 3 / 17 | 1.21 | 21 |
| T3-5_run4 | hifi | horizontal | -6.2e-07 | +1.9e-08 | 0.99/0.01/0.00/0.000 | 2.04 | 6 / 26 | 1.21 | 34 |
| T3-5_run4 | hifi | horizontal_local | -1.7e-06 | +6.6e-08 | 0.99/0.01/0.00/0.000 | 2.04 | 6 / 20 | 1.21 | 34 |
| T3-5_run4 | hifi | vertical_local | +6.0e-08 | -2.6e-09 | 0.98/0.01/0.00/0.000 | 2.08 | 6 / 21 | 1.21 | 20 |
| T3-6_cool_dehum | hifi | horizontal | -8.9e-09 | -7.8e-09 | 0.99/0.01/0.00/0.000 | 0.38 | 118 / 562 | 1.19 | 37 |
| T3-6_cool_dehum | hifi | horizontal_local | -5.0e-09 | +1.8e-10 | 0.99/0.01/0.00/0.000 | 0.38 | 118 / 546 | 1.19 | 38 |
| T3-6_cool_dehum | hifi | vertical_local | -3.6e-10 | +4.8e-09 | 0.98/0.02/0.00/0.000 | 0.39 | 115 / 549 | 1.19 | 19 |

## 1-D wall-dominated bound (wall_check.py)

Whole 1.52 m chamber wall wetted, film at the water inlet temperature (optimistic), Gnielinski Nu/Sh with the entry factor, Stefan suction (stonelab.wall_transfer, wet=True). Q_air = air-side enthalpy change (El-Morsi's convention; ~0 for pure evaporative cooling).

| run | T_in | T_water_in | T_air_out meas / wall bound / CFD hifi | Q_air W meas / wall bound / CFD |
|---|---|---|---|---|
| T3-5_run1 | 27.34 | 14.83 | 22.32 / 25.91 / 25.83 | -1 / 43 / 46 |
| T3-5_run2 | 27.36 | 14.57 | 18.28 / 25.85 / 25.63 | 89 / 46 / 52 |
| T3-5_run3 | 26.35 | 14.70 | 16.02 / 24.91 / 24.49 | 70 / 20 / 26 |
| T3-5_run4 | 24.79 | 14.07 | 15.03 / 23.43 / 22.87 | 126 / 23 / 32 |
| T3-6_cool_dehum | 30.52 | 0.58 | 18.56 / 27.19 / 26.89 | 1435 / 637 / 680 |
