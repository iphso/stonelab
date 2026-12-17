# Luebbert (2012) corona quenching: StoneLab blind validation

Data: `data.json` (Luebbert, BTU Cottbus dissertation; figures vector-extracted). Model: `run.py` (docstring: geometry, variants, limitations). Errors are (pred - meas)/meas.

## A. Clean-gas V-I, batch ESP (Fig 8.7-1; wire 0.2 mm, tube 0.2 m)

| variant | model U_on kV | mobility | rms err (U >= 9 kV) | err @10 kV | err @15 kV | err @20 kV |
|---|---|---|---|---|---|---|
| blind | 8.74 | 0.000169 | 22.8 % | -34.2 % | -0.1 % | +4.6 % |
| meas | 8.00 | 0.000155 | 4.5 % | +4.2 % | +5.4 % | +3.9 % |

## B. Space charge that quenches the corona vs voltage (Fig 8.7-2)

StoneLab: uniform particle space charge for which the wire field falls to onset (`off`) / the current falls to 5 % of clean (`5%`). Measured: mean of the two FCE series.

| U kV | meas uC/m3 | blind off | blind 5% | meas-onset off | meas-onset 5% |
|---|---|---|---|---|---|
| 10 | 7.5 | 4.5 | 4.2 | 7.1 | 6.7 |
| 12 | 14.7 | 11.6 | 10.9 | 14.2 | 13.4 |
| 14 | 21.9 | 18.6 | 17.6 | 21.2 | 20.0 |
| 16 | 28.6 | 25.7 | 24.2 | 28.3 | 26.7 |
| 18 | 35.5 | 32.8 | 30.9 | 35.4 | 33.3 |
| 20 | 42.0 | 39.9 | 37.5 | 42.5 | 39.9 |

- blind onset: rho_off rms err (U >= 10 kV) 17.7 %
- meas onset: rho_off rms err (U >= 10 kV) 2.6 %

## C. Batch ESP: quench time, current recovery, quenched space charge (Figs 8.7-6/7/10)

t_q = switch-on to 5 % of the clean current (thesis definition; model: of its own clean current). t_50 = to 50 %. wm = ideally mixed (eps_r 2.1); march = Lagrangian march_section (eps_r 80 hard-coded). Measured t_q from Fig 8.7-7; t_50 and plateau from the Fig 8.7-6 polylines.

| U kV | t_q meas | t_q wm-meas | err | t_q wm-blind | err | t_q march | err | Luebbert analytic (with/without coag) | t_50 meas | t_50 wm-meas | err | i_clean meas | wm-meas | wm-blind | rho(1 s) meas | wm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 14 | 28.1 | 39.7 | +41 % | 51.4 | +83 % | 26.7 | -5 % | 22.3 / 48.9 | 33.7 | 45.7 | +36 % | 57 | 68 | 63 | 20.4 | 21.3 |
| 16 | 17.0 | 21.8 | +28 % | 26.5 | +56 % | 17.6 | +3 % | 14.8 / 27.0 | 21.6 | 26.5 | +23 % | 94 | 107 | 103 | 28.9 | 28.3 |
| 19 | 10.3 | 10.9 | +6 % | 12.7 | +23 % | 10.0 | -3 % | 8.8 / 13.5 | 13.2 | 14.5 | +10 % | 169 | 181 | 181 | 38.5 | 39.1 |
| 22 | 6.3 | 6.3 | +1 % | 7.1 | +14 % | 6.4 | +1 % | 5.8 / 7.8 | 8.7 | 9.2 | +6 % | 278 | 272 | 277 | 48.8 | 49.4 |
| 25 | 4.2 | 4.0 | -6 % | 4.4 | +4 % | 3.8 | -10 % | 4.1 / 5.1 | 6.2 | 6.4 | +4 % | 407 | 381 | 393 | 58.7 | 60.4 |
| 28 | 3.2 | 2.6 | -18 % | 2.9 | -10 % | 2.8 | -13 % | 3.0 / 3.4 | 4.8 | 4.7 | -1 % | 537 | 506 | 526 | 68.8 | 70.5 |

wm_meas: quench time mean |err| 17 %, mean signed +9 % over 6 voltages

wm_blind: quench time mean |err| 32 %, mean signed +28 % over 6 voltages

march: quench time mean |err| 6 %, mean signed -5 % over 6 voltages

## D. Continuous ESP (tube 0.1 m, wire 1 mm, 0.6 m/s, N = 2.85e14 /m3): I-V with and without aerosol (Fig 8.8-3)

Measured with aerosol: geometric mean of the two series (log-interpolated). Model current = wall side (ion + deposited particle charge, i.e. Eq 8.8-2's emitted minus convected charge) for wm; for march the range [ion current to the wall, emitted current] (the deposited particle charge per period is not reported by march_section). Clean reference I0_ref above 15 kV: Eq 5.1-16 with L = 0.362 m (fits the measured clean points to 3.5 %).

Clean current, rms error over measured points U >= 8 kV:

- blind: model onset 17.0 kV, L = 0.86 m, rms err 100 %
- meas: model onset 7.4 kV, L = 0.86 m, rms err 143 %
- shield: model onset 7.4 kV, L = 0.362 m, rms err 4 %

| U kV | I meas uA | wm thesis | ratio | wm shield | ratio | march thesis (ion-wall - emitted) | ratio (geo-mean) | march shield | ratio | wm blind | suppression meas I/I0_ref | wm-thesis I/I0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 11.5 | - | 0.65 | - | 0.62 | - | 0.107-0.11 | - | 0.0995-0.103 | - | 0 | - | 0.00418 |
| 12.5 | 0.207 | 0.947 | 4.56 | 0.87 | 4.19 | 0.17-0.175 | 0.83 | 0.138-0.142 | 0.68 | 0 | 0.00235 | 0.00443 |
| 13.5 | 0.352 | 1.38 | 3.92 | 1.17 | 3.32 | 0.281-0.289 | 0.81 | 0.24-0.247 | 0.69 | 0 | 0.00305 | 0.00494 |
| 14.5 | 0.66 | 2.08 | 3.15 | 1.57 | 2.38 | 0.728-1.09 | 1.35 | 0.265-0.33 | 0.45 | 0 | 0.00454 | 0.0059 |
| 15.5 | 1.1 | 3.34 | 3.03 | 2.04 | 1.85 | 2.55-3.2 | 2.59 | 0.652-0.66 | 0.59 | 0 | 0.00619 | 0.00773 |
| 16.5 | 2.77 | 7.52 | 2.72 | 2.73 | 0.99 | 28.3-29.6 | 10.43 | 0.521-0.667 | 0.21 | 0 | 0.013 | 0.0145 |
| 17.5 | 5.61 | 23.1 | 4.12 | 3.56 | 0.63 | 77.6-77.8 | 13.85 | 0.821-1.14 | 0.17 | 0.105 | 0.0223 | 0.0377 |
| 18.5 | 23.3 | 60.2 | 2.59 | 4.93 | 0.21 | 118-119 | 5.10 | 2.21-2.59 | 0.10 | 0.34 | 0.0793 | 0.0845 |
| 19.5 | 66.4 | 121 | 1.81 | 7.68 | 0.12 | 186-187 | 2.81 | 3.39-4.3 | 0.06 | 0.629 | 0.197 | 0.147 |
| 20.5 | 180 | 201 | 1.11 | 12.9 | 0.07 | 288-288 | 1.60 | 8.55-9.75 | 0.05 | 0.981 | 0.469 | 0.215 |
| 21.0 | - | 247 | - | 16.9 | - | 352-354 | - | 13.3-14.4 | - | 1.19 | - | 0.249 |

cont_wm_meas: rms log10(pred/meas) = 0.48 (factor 3.02), mean +0.44, n = 9

cont_wm_shield: rms log10(pred/meas) = 0.63 (factor 4.25), mean -0.13, n = 9

cont_march_meas: rms log10(pred/meas) = 0.60 (factor 4.02), mean +0.43, n = 9

cont_march_shield: rms log10(pred/meas) = 0.78 (factor 6.00), mean -0.65, n = 9

suppression I/I0 (wm thesis vs measured / clean reference): rms log10 ratio 0.19 (factor 1.55), mean +0.06, n = 9

## E. Current suppression vs aerosol loading (continuous ESP, thesis inputs, wm; prediction only except the measured point at N = 2.85e14)

| N / 2.85e14 | I/I0 @17.5 kV | I/I0 @19.5 kV |
|---|---|---|
| 0.03 | 0.943 | 0.956 |
| 0.1 | 0.822 | 0.863 |
| 0.3 | 0.545 | 0.643 |
| 0.6 | 0.248 | 0.394 |
| 1.0 | 0.0377 | 0.147 |
| 1.5 | 0.0063 | 0.017 |
| 3.0 | 0.00413 | 0.00431 |

Measured at N = 2.85e14: I/I0 = 0.0223 (17.5 kV), 0.197 (19.5 kV); I0 = clean reference (see D).

## F. Sensitivity (wm; batch 19 kV meas inputs; continuous 19.5 kV thesis inputs)

| case | batch t_q s | dt_q % | batch rho(1 s) | cont I uA | dI % |
|---|---|---|---|---|---|
| base | 10.9 | 0 | 39.1 | 120.54 | 0 |
| K_4_classes | 10.6 | -3 | 38.7 | - | - |
| N_x0.8 | 8.1 | -26 | 39.2 | - | - |
| N_x1.2 | 13.7 | 26 | 39.0 | - | - |
| cmd_x0.85 | 8.1 | -26 | 39.2 | 219.62 | 82 |
| cmd_x1.15 | 13.9 | 27 | 39.1 | 51.62 | -57 |
| coagulation_K0 | 8.8 | -19 | 39.0 | 138.92 | 15 |
| dt_max_0.05 | 11.0 | 0 | 39.0 | - | - |
| eps_r_80 | 11.0 | 1 | 39.3 | 106.19 | -12 |
| grid_fine | 10.9 | -0 | 39.1 | - | - |
| gsd_1.30 | 10.0 | -8 | 38.7 | 154.68 | 28 |
| gsd_1.65 | 12.0 | 10 | 39.4 | 92.10 | -24 |
| mu_1.35e-4 | 10.9 | -0 | 38.8 | 105.58 | -12 |
| mu_blind_0.000169 | 10.9 | 0 | 39.3 | 130.62 | 8 |

## Notes

- Geometry: exact wire-in-tube (rod emitter on the axis, z-periodic cell); no disc approximation.
- B is nearly Gauss's law (rho = 4 eps0 dU / R^2): it tests the Poisson/Kaptsov coupling and the onset, not charging kinetics. With Peek's onset (8.74 vs 8.0 kV measured) it is low by the onset offset.
- C is the real kinetic test (charging + deposition + corona feedback over 3-45 s). wm has no coagulation (StoneLab has none); Luebbert's uncharged-coagulation rate shortens wm's 19 kV t_q by 19 %, the size of wm's low-voltage over-prediction. march's closer t_q comes with eps_r = 80 (worth ~+1 % in wm) and incomplete radial mixing (earlier recovery); it is not evidence that eps_r = 80 is right.
- D: the thesis's stated continuous-ESP parameters do not reproduce its own clean curve (x2.4); the two readings (thesis L = 0.86 m / clean-consistent L = 0.362 m) bracket the measured aerosol-laden current. The suppression ratio I/I0 is predicted to a factor ~1.5 (wm, thesis inputs). Blind Peek onset for the 1 mm wire (17.0 kV vs 7.4 kV measured) makes the blind continuous prediction useless.

