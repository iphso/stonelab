// Deposit temperature: the plastic leaving the nozzle is colder than the heater set point, more so at high flow, because
// the filament's core has little time to heat (Peclet number of the liquefier). How much depends on the hot end and on
// how the temperature is measured, and the published PLA values disagree by several times at the same flow:
//
//   at 7.5 mm^3/s and a 210 C set point:  ZHANG21 ~8 K,  BADARINATH22 ~29 K,  HUTCHINSON24 ~45 K below set.
//
// So none is THE deposit temperature of a printer we have not measured. They bracket it. Each is used inside the
// range its source covered, flat beyond it (no extrapolation in flow). Q in mm^3/s, temperatures in degC.
//
// Ramos 2023 (10.1016/j.jmapro.2023.03.030) is NOT one of these: its 175 C (set 210, about 3 mm^3/s) is the first
// peak of a thermocouple the new road was laid on, so a contact reading between road and part, not the extrudate.

export type MeltModel = (Tset: number, Q: number) => number;

/** Interpolates a drop fraction f(Q) = (Tset - Tout) / (Tset - Tin), zero at zero flow, flat past the last point. */
const fraction = (Q: readonly number[], f: readonly number[], Tin = 25): MeltModel => (Tset, q) => {
  let g = f[f.length - 1]!;
  if (q <= 0) g = 0;
  else if (q < Q[0]!) g = (f[0]! * q) / Q[0]!;
  else for (let i = 1; i < Q.length; i++) if (q <= Q[i]!) { const s = (q - Q[i - 1]!) / (Q[i]! - Q[i - 1]!); g = f[i - 1]! + s * (f[i]! - f[i - 1]!); break; }
  return Tset - g * (Tset - Tin);
};

/** The set point: what the code assumed before this module (and the default). */
export const SETPOINT: MeltModel = (T) => T;

/** Zhang et al. 2021, 10.1089/3dp.2020.0339 ("Temperature analyses in FFF: from filament entering the hot-end to the
 *  printed parts"): E3D v6, 1.0 mm nozzle, ColorFabb PLA, set 200 C, IR (emissivity 1) on the road just deposited;
 *  values read from their Fig. 6b (+-2 K camera): 199, 195, 192, 189 C at 14.2, 21.4, 28.3, 38.3 cm^3/h. One set
 *  point, so the drop is scaled with (Tset - 25 C), an assumption. A 1 mm nozzle: a 0.4 mm one adds shear and time. */
export const ZHANG21: MeltModel = fraction([3.94, 5.94, 7.86, 10.64], [1 / 175, 5 / 175, 8 / 175, 11 / 175]);

/** Badarinath & Prabhu 2022, 10.3390/ma15020618: Bondtech BMG, 0.6 mm nozzle, IR just below the nozzle
 *  (emissivity 0.92), their response surface for PLA (R^2 0.9996) over set 185-235 C and 3-13 mm^3/s:
 *  Tout = -5.98 + 0.9187 Tset + 2.361 Q - 0.06197 Q^2 - 0.01159 Tset Q. It is 20-25 K below set even at low flow,
 *  which the authors partly attribute to the stock thermistor reading above the melt; at emissivity 0.82 the IR
 *  reading matches an in-nozzle thermocouple instead, about 10 K hotter. */
export const BADARINATH22: MeltModel = (Tset, q) => {
  const T = Math.min(235, Math.max(185, Tset)), Q = Math.min(13, Math.max(3, q));
  return Tset - T + (-5.98 + 0.9187 * T + 2.361 * Q - 0.06197 * Q * Q - 0.01159 * T * Q);
};

/** Hutchinson et al. 2024, 10.1007/s42452-024-05884-4 (CC BY): CFD of an E3D v6 (standard) validated against IR of
 *  the extruded strand; mean outlet temperature drop read from their Fig. 11 at filament feeds 0.83-3.33 mm/s,
 *  taken as 1.75 mm filament (2-8 mm^3/s; the paper's own flow formula is ambiguous): at 215 C, 6, 20, 36, 51 K
 *  (190 and 240 C scale with Tset - 25 C within 2 K). CFD, so the hot end as drawn, not a measurement at each point. */
export const HUTCHINSON24: MeltModel = fraction([2.0, 4.0, 6.0, 8.0], [6 / 190, 20 / 190, 36 / 190, 51 / 190]);

export const MELT_MODELS: Record<string, MeltModel> = { setpoint: SETPOINT, zhang21: ZHANG21, badarinath22: BADARINATH22, hutchinson24: HUTCHINSON24 };
