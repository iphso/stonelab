# Corona onset: Peek vs ionization-integral criterion (blind)

Data: `data.json` (built by `extract_data.py`; source table / figure / page on every case). Model: `run.py` docstring. Errors are (pred - meas)/meas in %, on V_on (or on the surface field where the source gives a field). `ionization` = Morrow-Lowke alpha/eta, K = ln 1e4, gamma = 1e-4, humidity 'mixture'.

## Summary statistics

| set | n | Peek mean | Peek MAE | Peek rms | ionization mean | ionization MAE | ionization rms | ion. humid none rms | ion. humid IEC rms | ion. Pedersen rms |
|---|---|---|---|---|---|---|---|---|---|---|
| all threshold | 77 | 1.0 | 3.8 | 5.8 | 7.1 | 7.9 | 12.1 | 12.9 | 20.2 | 11.0 |
| peek_dc_radius | 14 | -4.7 | 4.8 | 9.4 | 0.0 | 4.1 | 5.8 | 5.8 | 5.8 | 10.2 |
| peek_dc_density | 17 | -0.9 | 2.5 | 3.6 | 3.5 | 4.1 | 5.2 | 5.2 | 5.2 | 5.1 |
| whitehead_dc_field | 24 | 2.1 | 2.8 | 3.2 | 6.6 | 6.6 | 7.2 | 7.2 | 7.2 | 7.8 |
| peek_ac_parallel | 19 | 4.2 | 4.4 | 5.3 | 9.5 | 9.5 | 10.1 | 10.1 | 10.1 | 9.1 |
| needle | 3 | 8.4 | 9.6 | 11.1 | 48.4 | 48.4 | 49.0 | 53.7 | 95.4 | 38.3 |
| fitted_V0 | 3 | 20.1 | 20.1 | 21.5 | 25.9 | 25.9 | 26.9 | 27.0 | 28.6 | 24.9 |
| nouri_humidity | 20 | -20.1 | 21.4 | 24.0 | -15.5 | 17.8 | 20.7 | 20.6 | 20.1 | 23.4 |
| d.c. wires, r <= 1.2 mm, delta = 1 (StoneLab range) | 30 | -0.1 | 4.0 | 6.9 | 4.8 | 6.6 | 7.5 | 7.5 | 7.5 | 9.8 |
| d.c. wires + density, polarity +1 | 27 | 0.4 | 3.6 | 5.8 | 5.6 | 6.6 | 7.5 | 7.5 | 7.5 | 8.7 |
| d.c. wires + density, polarity -1 | 28 | -1.5 | 2.8 | 5.3 | 2.3 | 3.8 | 4.8 | 4.8 | 4.8 | 6.9 |
| all fitted V0 | 23 | -14.9 | 21.2 | 23.7 | -10.1 | 18.9 | 21.6 | 21.6 | 21.4 | 23.6 |

## Every case

| case | group | pol | measured | Peek | err % | ionization | err % | x_c mm | h g/m3 |
|---|---|---|---|---|---|---|---|---|---|
| peek_t2_r0.0038_p | peek_dc_radius | +1 | 6.4 kV | 4.83 | -24.5 | 5.55 | -13.3 | 0.265 | 0.0 |
| peek_t2_r0.0038_n | peek_dc_radius | -1 | 6.4 kV | 4.83 | -24.5 | 5.51 | -14.0 | 0.263 | 0.0 |
| peek_t2_r0.0129_p | peek_dc_radius | +1 | 8.4 kV | 8.35 | -0.6 | 8.83 | +5.1 | 0.457 | 0.0 |
| peek_t2_r0.0129_n | peek_dc_radius | -1 | 8.3 kV | 8.35 | +0.6 | 8.75 | +5.4 | 0.452 | 0.0 |
| peek_t2_r0.0573_p | peek_dc_radius | +1 | 17.2 kV | 16.8 | -2.1 | 17.7 | +2.8 | 1.02 | 0.0 |
| peek_t2_r0.0573_n | peek_dc_radius | -1 | 17.2 kV | 16.8 | -2.1 | 17.5 | +1.6 | 1 | 0.0 |
| peek_t2_r0.13_p | peek_dc_radius | +1 | 25.2 kV | 24.9 | -1.1 | 26.3 | +4.2 | 1.63 | 0.0 |
| peek_t2_r0.13_n | peek_dc_radius | -1 | 25.2 kV | 24.9 | -1.1 | 25.9 | +2.8 | 1.6 | 0.0 |
| peek_t2_r0.239_p | peek_dc_radius | +1 | 33.8 kV | 33 | -2.4 | 34.7 | +2.7 | 2.34 | 0.0 |
| peek_t2_r0.239_n | peek_dc_radius | -1 | 33.8 kV | 33 | -2.4 | 34.2 | +1.2 | 2.27 | 0.0 |
| peek_t2_r0.635_p | peek_dc_radius | +1 | 49 kV | 48.2 | -1.6 | 50 | +2.0 | 4.18 | 0.0 |
| peek_t2_r0.635_n | peek_dc_radius | -1 | 49 kV | 48.2 | -1.6 | 49.1 | +0.3 | 4 | 0.0 |
| peek_t2_r1.11_p | peek_dc_radius | +1 | 54.8 kV | 54 | -1.4 | 55.2 | +0.7 | 5.78 | 0.0 |
| peek_t2_r1.11_n | peek_dc_radius | -1 | 54.8 kV | 54 | -1.4 | 54.2 | -1.1 | 5.49 | 0.0 |
| peek_t3_d1.0_p | peek_dc_density | +1 | 30 kV | 29.7 | -0.9 | 31.3 | +4.3 | 2.34 | 0.0 |
| peek_t3_d1.0_n | peek_dc_density | -1 | 30 kV | 29.7 | -0.9 | 30.8 | +2.8 | 2.27 | 0.0 |
| peek_t3_d0.915_p | peek_dc_density | +1 | 27.8 kV | 27.7 | -0.4 | 29.1 | +4.8 | 2.43 | 0.0 |
| peek_t3_d0.915_n | peek_dc_density | -1 | 27.8 kV | 27.7 | -0.4 | 28.7 | +3.3 | 2.36 | 0.0 |
| peek_t3_d0.857_n | peek_dc_density | -1 | 26.2 kV | 26.3 | +0.3 | 27.3 | +4.1 | 2.43 | 0.0 |
| peek_t3_d0.797_n | peek_dc_density | -1 | 25.1 kV | 24.8 | -1.2 | 25.8 | +2.6 | 2.51 | 0.0 |
| peek_t3_d0.72_p | peek_dc_density | +1 | 23.1 kV | 22.9 | -0.9 | 24.1 | +4.4 | 2.69 | 0.0 |
| peek_t3_d0.68_n | peek_dc_density | -1 | 22.1 kV | 21.9 | -0.9 | 22.7 | +2.9 | 2.68 | 0.0 |
| peek_t3_d0.55_p | peek_dc_density | +1 | 19.2 kV | 18.6 | -3.3 | 19.6 | +1.9 | 3.01 | 0.0 |
| peek_t3_d0.55_n | peek_dc_density | -1 | 19.3 kV | 18.6 | -3.8 | 19.3 | +0.0 | 2.94 | 0.0 |
| peek_t3_d0.435_p | peek_dc_density | +1 | 15.7 kV | 15.5 | -1.1 | 16.3 | +4.1 | 3.32 | 0.0 |
| peek_t3_d0.435_n | peek_dc_density | -1 | 16 kV | 15.5 | -2.9 | 16.1 | +0.9 | 3.25 | 0.0 |
| peek_t3_d0.357_p | peek_dc_density | +1 | 13.5 kV | 13.4 | -0.8 | 14.1 | +4.3 | 3.61 | 0.0 |
| peek_t3_d0.26_p | peek_dc_density | +1 | 10.9 kV | 10.6 | -2.6 | 11.1 | +2.3 | 4.13 | 0.0 |
| peek_t3_d0.26_n | peek_dc_density | -1 | 11.6 kV | 10.6 | -8.5 | 11 | -5.0 | 4.06 | 0.0 |
| peek_t3_d0.082_p | peek_dc_density | +1 | 4.4 kV | 4.8 | +9.1 | 5.03 | +14.3 | 6.96 | 0.0 |
| peek_t3_d0.082_n | peek_dc_density | -1 | 4.6 kV | 4.8 | +4.3 | 4.98 | +8.3 | 6.87 | 0.0 |
| whitehead_D0.074_WB_p | whitehead_dc_field | +1 | 7.6 MV/m | 7.97 | +4.9 | 8.35 | +9.8 | 0.797 | 0.0 |
| whitehead_D0.074_F_p | whitehead_dc_field | +1 | 7.57 MV/m | 7.97 | +5.3 | 8.35 | +10.2 | 0.797 | 0.0 |
| whitehead_D0.074_WB_n | whitehead_dc_field | -1 | 8.08 MV/m | 7.97 | -1.4 | 8.26 | +2.2 | 0.783 | 0.0 |
| whitehead_D0.074_F_n | whitehead_dc_field | -1 | 7.69 MV/m | 7.97 | +3.6 | 8.26 | +7.4 | 0.783 | 0.0 |
| whitehead_D0.09_WB_p | whitehead_dc_field | +1 | 7.19 MV/m | 7.51 | +4.5 | 7.87 | +9.5 | 0.888 | 0.0 |
| whitehead_D0.09_F_p | whitehead_dc_field | +1 | 7.16 MV/m | 7.51 | +4.9 | 7.87 | +9.9 | 0.888 | 0.0 |
| whitehead_D0.09_WB_n | whitehead_dc_field | -1 | 7.61 MV/m | 7.51 | -1.3 | 7.78 | +2.3 | 0.872 | 0.0 |
| whitehead_D0.09_F_n | whitehead_dc_field | -1 | 7.2 MV/m | 7.51 | +4.3 | 7.78 | +8.1 | 0.872 | 0.0 |
| whitehead_D0.107_WB_p | whitehead_dc_field | +1 | 6.89 MV/m | 7.14 | +3.6 | 7.49 | +8.7 | 0.978 | 0.0 |
| whitehead_D0.107_F_p | whitehead_dc_field | +1 | 6.83 MV/m | 7.14 | +4.6 | 7.49 | +9.7 | 0.978 | 0.0 |
| whitehead_D0.107_WB_n | whitehead_dc_field | -1 | 7.24 MV/m | 7.14 | -1.4 | 7.41 | +2.3 | 0.963 | 0.0 |
| whitehead_D0.107_F_n | whitehead_dc_field | -1 | 6.98 MV/m | 7.14 | +2.3 | 7.41 | +6.1 | 0.963 | 0.0 |
| whitehead_D0.125_WB_p | whitehead_dc_field | +1 | 6.62 MV/m | 6.84 | +3.2 | 7.18 | +8.4 | 1.07 | 0.0 |
| whitehead_D0.125_F_p | whitehead_dc_field | +1 | 6.55 MV/m | 6.84 | +4.4 | 7.18 | +9.6 | 1.07 | 0.0 |
| whitehead_D0.125_WB_n | whitehead_dc_field | -1 | 6.93 MV/m | 6.84 | -1.4 | 7.09 | +2.4 | 1.05 | 0.0 |
| whitehead_D0.125_F_n | whitehead_dc_field | -1 | 6.72 MV/m | 6.84 | +1.7 | 7.09 | +5.6 | 1.05 | 0.0 |
| whitehead_D0.166_WB_p | whitehead_dc_field | +1 | 6.19 MV/m | 6.33 | +2.3 | 6.66 | +7.7 | 1.26 | 0.0 |
| whitehead_D0.166_F_p | whitehead_dc_field | +1 | 6.11 MV/m | 6.33 | +3.7 | 6.66 | +9.1 | 1.26 | 0.0 |
| whitehead_D0.166_WB_n | whitehead_dc_field | -1 | 6.42 MV/m | 6.33 | -1.3 | 6.58 | +2.5 | 1.23 | 0.0 |
| whitehead_D0.166_F_n | whitehead_dc_field | -1 | 6.29 MV/m | 6.33 | +0.7 | 6.58 | +4.6 | 1.23 | 0.0 |
| whitehead_D0.231_WB_p | whitehead_dc_field | +1 | 5.76 MV/m | 5.83 | +1.3 | 6.15 | +6.7 | 1.53 | 0.0 |
| whitehead_D0.231_F_p | whitehead_dc_field | +1 | 5.66 MV/m | 5.83 | +3.1 | 6.15 | +8.6 | 1.53 | 0.0 |
| whitehead_D0.231_WB_n | whitehead_dc_field | -1 | 5.91 MV/m | 5.83 | -1.3 | 6.07 | +2.6 | 1.49 | 0.0 |
| whitehead_D0.231_F_n | whitehead_dc_field | -1 | 5.87 MV/m | 5.83 | -0.6 | 6.07 | +3.3 | 1.49 | 0.0 |
| peek_par_D0.0196 | peek_ac_parallel | +1 | 11.6 MV/m | 12.6 | +8.7 | 13.5 | +16.0 | 0.4 | 0.0 |
| peek_par_D0.0343 | peek_ac_parallel | +1 | 9.9 MV/m | 10.3 | +3.8 | 10.8 | +9.1 | 0.528 | 0.0 |
| peek_par_D0.0351 | peek_ac_parallel | +1 | 9.4 MV/m | 10.2 | +8.5 | 10.7 | +13.9 | 0.534 | 0.0 |
| peek_par_D0.0508 | peek_ac_parallel | +1 | 8.4 MV/m | 8.99 | +7.0 | 9.41 | +12.0 | 0.649 | 0.0 |
| peek_par_D0.0577 | peek_ac_parallel | +1 | 8.2 MV/m | 8.62 | +5.1 | 9.02 | +10.1 | 0.695 | 0.0 |
| peek_par_D0.0635 | peek_ac_parallel | +1 | 8.1 MV/m | 8.36 | +3.2 | 8.75 | +8.1 | 0.732 | 0.0 |
| peek_par_D0.078 | peek_ac_parallel | +1 | 7.6 MV/m | 7.84 | +3.2 | 8.21 | +8.1 | 0.819 | 0.0 |
| peek_par_D0.0813 | peek_ac_parallel | +1 | 7.4 MV/m | 7.74 | +4.6 | 8.11 | +9.6 | 0.839 | 0.0 |
| peek_par_D0.1637 | peek_ac_parallel | +1 | 6.4 MV/m | 6.36 | -0.7 | 6.69 | +4.5 | 1.25 | 0.0 |
| peek_par_D0.166 | peek_ac_parallel | +1 | 6.4 MV/m | 6.33 | -1.0 | 6.66 | +4.1 | 1.26 | 0.0 |
| peek_par_D0.2043 | peek_ac_parallel | +1 | 5.9 MV/m | 6.01 | +1.9 | 6.33 | +7.3 | 1.42 | 0.0 |
| peek_par_D0.256 | peek_ac_parallel | +1 | 5.7 MV/m | 5.69 | -0.1 | 6 | +5.3 | 1.62 | 0.0 |
| peek_par_D0.32 | peek_ac_parallel | +1 | 5.4 MV/m | 5.41 | +0.3 | 5.71 | +5.7 | 1.85 | 0.0 |
| peek_par_D0.323 | peek_ac_parallel | +1 | 5.05 MV/m | 5.4 | +7.0 | 5.69 | +12.8 | 1.86 | 0.0 |
| peek_par_D0.513 | peek_ac_parallel | +1 | 4.9 MV/m | 4.92 | +0.4 | 5.17 | +5.5 | 2.45 | 0.0 |
| peek_par_D0.518 | peek_ac_parallel | +1 | 4.6 MV/m | 4.91 | +6.7 | 5.16 | +12.2 | 2.46 | 0.0 |
| peek_par_D0.655 | peek_ac_parallel | +1 | 4.4 MV/m | 4.7 | +6.9 | 4.93 | +12.1 | 2.82 | 0.0 |
| peek_par_D0.826 | peek_ac_parallel | +1 | 4.25 MV/m | 4.52 | +6.4 | 4.73 | +11.2 | 3.25 | 0.0 |
| peek_par_D0.928 | peek_ac_parallel | +1 | 4.1 MV/m | 4.44 | +8.2 | 4.63 | +12.9 | 3.48 | 0.0 |
| luebbert_batch | fitted_V0 | +1 | 8 kV | 8.74 | +9.2 | 9.31 | +16.3 | 0.4 | 0.0 |
| luebbert_cont (anomalous) | fitted_V0 | +1 | 7.4 kV | 17 | +129.3 | 17.8 | +140.5 | 0.934 | 0.0 |
| aitsaid_p | fitted_V0 | +1 | 11.5 kV | 14.6 | +27.1 | 15.3 | +33.1 | 0.565 | 7.7 |
| aitsaid_n | fitted_V0 | -1 | 11.8 kV | 14.6 | +23.9 | 15.2 | +28.4 | 0.558 | 7.7 |
| nouri_1W_rh10_p | nouri_humidity | +1 | 12.6 kV | 8.06 | -35.9 | 8.59 | -31.7 | 0.404 | 1.9 |
| nouri_1W_rh20_p | nouri_humidity | +1 | 12.5 kV | 8.06 | -35.5 | 8.59 | -31.3 | 0.404 | 3.9 |
| nouri_1W_rh30_p | nouri_humidity | +1 | 12.3 kV | 8.06 | -34.3 | 8.59 | -30.1 | 0.404 | 5.8 |
| nouri_1W_rh40_p | nouri_humidity | +1 | 10.9 kV | 8.06 | -26.3 | 8.58 | -21.5 | 0.404 | 7.7 |
| nouri_1W_rh50_p | nouri_humidity | +1 | 9.56 kV | 8.06 | -15.6 | 8.58 | -10.3 | 0.404 | 9.7 |
| nouri_1W_rh60_p | nouri_humidity | +1 | 9.54 kV | 8.06 | -15.4 | 8.57 | -10.1 | 0.404 | 11.6 |
| nouri_1W_rh70_p | nouri_humidity | +1 | 9.5 kV | 8.06 | -15.1 | 8.57 | -9.8 | 0.403 | 13.6 |
| nouri_1W_rh80_p | nouri_humidity | +1 | 9.2 kV | 8.06 | -12.3 | 8.57 | -6.8 | 0.403 | 15.5 |
| nouri_1W_rh90_p | nouri_humidity | +1 | 8.97 kV | 8.06 | -10.1 | 8.56 | -4.5 | 0.403 | 17.4 |
| nouri_1W_rh99_p | nouri_humidity | +1 | 7.16 kV | 8.06 | +12.7 | 8.56 | +19.6 | 0.403 | 19.2 |
| nouri_1W_rh10_n | nouri_humidity | -1 | 13.3 kV | 8.06 | -39.5 | 8.52 | -36.1 | 0.4 | 1.9 |
| nouri_1W_rh20_n | nouri_humidity | -1 | 12.9 kV | 8.06 | -37.5 | 8.51 | -34.0 | 0.4 | 3.9 |
| nouri_1W_rh30_n | nouri_humidity | -1 | 11.8 kV | 8.06 | -31.9 | 8.51 | -28.2 | 0.4 | 5.8 |
| nouri_1W_rh40_n | nouri_humidity | -1 | 11.1 kV | 8.06 | -27.4 | 8.51 | -23.5 | 0.399 | 7.7 |
| nouri_1W_rh50_n | nouri_humidity | -1 | 10.3 kV | 8.06 | -21.8 | 8.5 | -17.5 | 0.399 | 9.7 |
| nouri_1W_rh60_n | nouri_humidity | -1 | 9.52 kV | 8.06 | -15.3 | 8.5 | -10.7 | 0.399 | 11.6 |
| nouri_1W_rh70_n | nouri_humidity | -1 | 9.4 kV | 8.06 | -14.2 | 8.49 | -9.7 | 0.399 | 13.6 |
| nouri_1W_rh80_n | nouri_humidity | -1 | 9.34 kV | 8.06 | -13.7 | 8.49 | -9.1 | 0.399 | 15.5 |
| nouri_1W_rh90_n | nouri_humidity | -1 | 9.22 kV | 8.06 | -12.5 | 8.49 | -7.9 | 0.399 | 17.4 |
| nouri_1W_rh99_n | nouri_humidity | -1 | 8.17 kV | 8.06 | -1.3 | 8.48 | +3.8 | 0.398 | 19.2 |
| fu_dry_rh7 | needle | -1 | 5.2 kV | 5.11 | -1.8 | 7.17 | +37.8 | 0.379 | 13.9 |
| fu_wet_rh50 | needle | -1 | 4.5 kV | 5.11 | +13.5 | 6.99 | +55.4 | 0.373 | 99.3 |
| fu_wet_rh90 | needle | -1 | 4.5 kV | 5.11 | +13.5 | 6.84 | +52.1 | 0.367 | 178.7 |

## Humidity trends (relative change of onset)

| trend | measured | Peek | ionization (mixture) | humid none | humid IEC | Pedersen |
|---|---|---|---|---|---|---|
| nouri_+1_rh10_to_90 | -28.7 % | +0.0 % | -0.4 % | +0.0 % | +3.1 % | -0.3 % |
| nouri_-1_rh10_to_90 | -30.8 % | +0.0 % | -0.4 % | +0.0 % | +3.1 % | -0.3 % |
| fu_dry_to_wet_rh50 | -13.5 % | +0.0 % | -2.4 % | +0.0 % | +19.4 % | -1.8 % |
| fu_dry_to_wet_rh90 | -13.5 % | +0.0 % | -4.5 % | +0.0 % | +37.4 % | -3.4 % |

## Clean V-I above onset (Luebbert, exact coaxial Kaptsov, blind mobility corona_air +, 20 C, 50 % RH)

| rig | onset used | V_on kV | rms err | mean err | errors at U (kV) | Townsend V0 of the model curve kV |
|---|---|---|---|---|---|---|
| luebbert_batch (n=35) | peek | 8.74 | 22.1 % | -14.7 % | 10: -35 %, 12: -10 %, 15: -2 %, 20: +2 % | 9.19 |
| luebbert_batch (n=35) | ionization | 9.31 | 41.8 % | -32.7 % | 10: -67 %, 12: -29 %, 15: -13 %, 20: -4 % | 9.69 |
| luebbert_batch (n=35) | measured_onset | 8.00 | 11.2 % | +10.9 % | 10: +12 %, 12: +15 %, 15: +12 %, 20: +10 % | 8.55 |
| luebbert_batch | measured Townsend V0 (fit of I/U vs U) | 8.61 | | | | |
| luebbert_cont (n=15) | peek | 16.97 | 100.0 % | -100.0 % | 12.5: -100 % | nan |
| luebbert_cont (n=15) | ionization | 17.80 | 100.0 % | -100.0 % | 12.5: -100 % | nan |
| luebbert_cont (n=15) | measured_onset | 7.40 | 10.2 % | +9.5 % | 12.5: +8 % | 7.60 |
| luebbert_cont | measured Townsend V0 (fit of I/U vs U) | 7.66 | | | | |

## Notes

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
