/**
 * Particle (R_N) and energy (R_E) reflection coefficients of hydrogen isotopes on a wall, vs impact energy, for the
 * target recycling split (reflected fast atoms vs D2 released after implantation) and the reflected atoms' energy.
 *
 * D_ON_W_NORMAL: D on W at normal incidence, Eckstein IPP 9/132 (2002) values as plotted on the EIRENE reflection
 * database page (https://www.eirene.de/cgi-bin/trim/trim.cgi?dat=d_on_w, plots donw_rn_0 / donw_re_0, "TRIM-Code,
 * section 3" points). READ BY EYE off those plots (2026-12-08), +-0.01: not a table from the source. Oblique incidence
 * reflects more (R_N ~0.8-0.85 at 60 deg over 10-300 eV, per the 2026-12-05 log), so normal incidence is the low end.
 */
export interface ReflectionTable {
  /** Impact energy (eV), increasing. */
  E: number[];
  rN: number[];
  rE: number[];
  note: string;
}

export const D_ON_W_NORMAL: ReflectionTable = {
  E: [3, 10, 20, 50, 100, 200, 500, 1000, 2000],
  rN: [0.79, 0.76, 0.72, 0.675, 0.645, 0.61, 0.56, 0.515, 0.455],
  rE: [0.58, 0.57, 0.52, 0.465, 0.43, 0.395, 0.345, 0.305, 0.255],
  note: "D on W, normal incidence, Eckstein IPP 9/132 via EIRENE plots, read by eye",
};

/** Linear in log E between the table points; held at the end values outside. */
export function reflectionAt(t: ReflectionTable, E: number): { rN: number; rE: number } {
  const n = t.E.length;
  if (!(E > t.E[0])) return { rN: t.rN[0], rE: t.rE[0] };
  if (E >= t.E[n - 1]) return { rN: t.rN[n - 1], rE: t.rE[n - 1] };
  let k = 1;
  while (t.E[k] < E) k++;
  const w = Math.log(E / t.E[k - 1]) / Math.log(t.E[k] / t.E[k - 1]);
  return { rN: t.rN[k - 1] + w * (t.rN[k] - t.rN[k - 1]), rE: t.rE[k - 1] + w * (t.rE[k] - t.rE[k - 1]) };
}

/**
 * Target recycling of one tube from its target T_e, T_i (eV): impact energy E0 = 2 T_i + 3 T_e (ion thermal energy plus
 * the sheath drop); a share R_N comes back as fast atoms with mean energy (R_E / R_N) E0, the rest is implanted and
 * released as D2 (dissociating into Franck-Condon atoms). Returns the D2 share of the recycled nuclei, 1 - R_N, and the
 * effective temperature of the tube's recycled atoms: the reflected atoms' T = 2/3 (R_E / R_N) E0, capped at T_i (they
 * charge-exchange to it within a few mean free paths), mixed by number with Franck-Condon atoms at fcTemp.
 */
export function recyclingSplit(t: ReflectionTable, Te: number, Ti: number, fcTemp: number): { fMol: number; atomTemp: number; E0: number; rN: number; rE: number } {
  const E0 = 2 * Ti + 3 * Te, { rN, rE } = reflectionAt(t, E0);
  const Trefl = Math.max(Math.min((2 / 3) * (rE / rN) * E0, Ti), fcTemp);
  return { fMol: 1 - rN, atomTemp: rN * Trefl + (1 - rN) * fcTemp, E0, rN, rE };
}
