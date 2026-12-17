// Temperature-dependent properties of blanket liquids for the MHD module: Pb-17Li, Li,
// FLiBe, FLiNaK. T in K, SI units throughout. Each property carries its source; "verified"
// means the correlation was read in the cited document (or a reliable reproduction named
// next to it) during this work, "recalled" means it was not.
//
// FLiNaK has NO electrical conductivity here: none was found in an open source (Sohal 2010
// and Janz 1974 do not give it; Janz 1988 JPCRD 17 Suppl. 2 does, not read). sigma is null
// and the channel front end requires an explicit sigma for it.

export type PropName = "rho" | "mu" | "sigma" | "k" | "cp";

export interface Fluid {
  name: string;
  /** Range over which all the correlations are used (K); narrower per-property ranges are in `sources`. */
  range: [number, number];
  meltK: number;
  rho(T: number): number;   // kg/m^3
  mu(T: number): number;    // Pa s
  /** Electrical conductivity, S/m; null when no sourced value exists. */
  sigma: ((T: number) => number) | null;
  k(T: number): number;     // W/m/K
  cp(T: number): number;    // J/kg/K
  sources: Record<PropName, string>;
}

const R_GAS = 8.314;

/** Pb-17Li (Pb-15.7Li per newer assays). Martelli, Venturini & Utili 2019, "Literature review of
 * lead-lithium thermophysical properties", Fusion Eng. Des. 138:183, Table 1 recommendations
 * (read in the EUROfusion preprint WPEDU-PR(18)21061). */
export const PBLI: Fluid = {
  name: "Pb-17Li",
  range: [508, 880],
  meltK: 508,
  // Stankus 2006 via Martelli eq. 3, 508-880 K (verified). Same as MOOSE / Mas de les Valls 2008.
  rho: (T) => 10520.35 - 1.19051 * T,
  // Schulz 1991 via Martelli eq. 7: 0.187 exp(11640/(R T)) mPa s, fitted 508-625 K (verified);
  // used above 625 K by extrapolation (Arrhenius form, the usual practice).
  mu: (T) => 1.87e-4 * Math.exp(11640 / (R_GAS * T)),
  // Hubberstey 1991, 17 at.% Li, 600-800 K (Martelli Table 10 / eq. 13, verified):
  // rho_el = 103.33 - 6.750e-3 T + 4.180e-5 T^2 microohm cm. 119.1 at 700 K -> 8.40e5 S/m.
  // (Schulz 1991, 102.3 + 0.0426 T, is ~10 % higher in resistivity; see PBLI_SIGMA_SCHULZ.)
  sigma: (T) => 1 / (1e-8 * (103.33 - 6.750e-3 * T + 4.180e-5 * T * T)),
  // Mogahed 1995 via Martelli eq. 6: 0.1451 + 1.9631e-4 T[C] W/cm/K -> 9.148 + 0.019631 T (verified).
  // Author scatter is ~38 %; Mas de les Valls 2008 is commonly quoted as 1.95 + 0.0195 T
  // (recalled, ~30 % lower: 16.0 vs 23.3 W/m/K at 723 K).
  k: (T) => 14.51 + 0.019631 * (T - 273.15),
  // Schulz 1991 via Martelli eq. 4, 508-800 K (verified).
  cp: (T) => 195 - 9.116e-3 * T,
  sources: {
    rho: "Martelli 2019 Table 1 (Stankus 2006), verified",
    mu: "Martelli 2019 Table 1 (Schulz 1991), verified; fitted 508-625 K",
    sigma: "Martelli 2019 Table 10 (Hubberstey 1991, 17 at.%), verified; fitted 600-800 K",
    k: "Martelli 2019 Table 1 (Mogahed 1995), verified; +-38 % author scatter",
    cp: "Martelli 2019 Table 1 (Schulz 1991), verified",
  },
};

/** Schulz 1991 Pb-17Li electrical conductivity, 508-933 K (+-5 %), the form Mas de les Valls 2008
 * quotes (verified via Favuzza 2024 Table 6 / eq. 31). Alternative to the Martelli choice. */
export const PBLI_SIGMA_SCHULZ = (T: number) => 1 / (1e-8 * (102.3 + 0.0426 * T));

/** Liquid lithium. */
export const LI: Fluid = {
  name: "Li",
  range: [454, 1500],
  meltK: 453.7,
  // Jeppson et al. HEDL-TME-78-15: 0.515 - 1.01e-4 (t - 200) g/cm^3, t in C, 200-1600 C, +-0.3 % (verified).
  // Davison 1968 eq. 1 (562 - 0.100 T) agrees within 0.5 %.
  rho: (T) => 1000 * (0.515 - 1.01e-4 * (T - 273.15 - 200)),
  // Ohse 1985 via Zinkle 1998: ln mu = -4.164 - 0.6374 ln T + 292.1/T, 455-1500 K (verified).
  // Davison 1968 eq. 10 is 10-20 % higher.
  mu: (T) => Math.exp(-4.164 - 0.6374 * Math.log(T) + 292.1 / T),
  // Davison 1968 (NASA TN D-4650) eq. 2: 2.256 + 0.06665 T - 4.255e-5 T^2 + 1.398e-8 T^3 microohm cm,
  // 454-1608 K, SD 1.7 % (verified); matches the NIST table (Chi 1979, JPCRD 8:339) within ~2 %.
  sigma: (T) => 1 / (1e-8 * (2.256 + 0.06665 * T - 4.255e-5 * T * T + 1.398e-8 * T * T * T)),
  // Ohse 1985 via Zinkle 1998, 455-1500 K (verified); Davison eq. 9 within ~3 %.
  k: (T) => 22.28 + 0.05 * T - 1.243e-5 * T * T,
  // Ohse 1985 via Zinkle 1998 (verified); Davison gives a constant 4169.
  cp: (T) => 4754 - 0.925 * T + 2.91e-4 * T * T,
  sources: {
    rho: "Jeppson et al. HEDL-TME-78-15, verified",
    mu: "Ohse 1985 via Zinkle 1998, verified",
    sigma: "Davison 1968 NASA TN D-4650 eq. 2, verified",
    k: "Ohse 1985 via Zinkle 1998, verified",
    cp: "Ohse 1985 via Zinkle 1998, verified",
  },
};

/** FLiBe, 2LiF-BeF2. Romatoski & Hu 2017 (Ann. Nucl. Energy 109:635) could not be read here;
 * the values below are the primary sources it draws on. Thermal-model sets with the same
 * numbers live in ../thermal/materials.ts. */
export const FLIBE: Fluid = {
  name: "FLiBe",
  range: [733, 1100],
  meltK: 732,
  // Janz 1974 JPCRD 3:1 Table 50b, 800-1080 K (verified); also Sohal 2010 eq. 2.13 and the value
  // recalled for Romatoski & Hu.
  rho: (T) => 2413 - 0.488 * T,
  // Cantor ORNL-TM-2316, +-15 % (verified); identical to ORNL-4658 Table 8.1.
  mu: (T) => 1.16e-4 * Math.exp(3755 / T),
  // Janz 1974 Table 49b (66 mol% LiF): kappa = -3.9067 + 7.4990e-3 T - 0.5702e-6 T^2 S/cm, ~750-920 K
  // (verified). ~173 S/m at 800 K; Cantor and Janz 1988 agree within a few %.
  sigma: (T) => 100 * (-3.9067 + 7.499e-3 * T - 0.5702e-6 * T * T),
  // Cantor ORNL-TM-2316: 1.0 W/m/K +-10 % (verified; Romatoski recommends ~1.1).
  k: () => 1.0,
  // Cantor: 0.57 cal/g/C = 2386 J/kg/K +-3 % (verified).
  cp: () => 2386,
  sources: {
    rho: "Janz 1974 JPCRD 3:1 Table 50b, verified",
    mu: "Cantor ORNL-TM-2316, verified",
    sigma: "Janz 1974 JPCRD 3:1 Table 49b, verified; fitted ~750-920 K",
    k: "Cantor ORNL-TM-2316, verified (+-10 %)",
    cp: "Cantor ORNL-TM-2316, verified",
  },
};

/** FLiNaK, LiF-NaF-KF 46.5-11.5-42 mol%. Sohal et al. 2010, INL/EXT-10-18297 sec. 2.1.1 (verified). */
export const FLINAK: Fluid = {
  name: "FLiNaK",
  range: [773, 1170],
  meltK: 727,
  // Sohal eq. 2.3 (Janz & Tomkins), 940-1170 K, +-2 %.
  rho: (T) => 2579.3 - 0.624 * T,
  // Sohal eq. 2.7 (Janz), 770-970 K, +-2 %. The other Sohal fits spread ~30 % at 900 K.
  mu: (T) => 2.487e-5 * Math.exp(4478.62 / T),
  sigma: null,
  // Sohal eq. 2.10 (Smirnov), 790-1080 K.
  k: (T) => 0.36 + 5.6e-4 * T,
  // Sohal eq. 2.9.
  cp: (T) => 976.78 + 1.0634 * T,
  sources: {
    rho: "Sohal 2010 eq. 2.3, verified",
    mu: "Sohal 2010 eq. 2.7, verified",
    sigma: "NONE: not in Sohal 2010 or Janz 1974; Janz 1988 not read -- caller must supply",
    k: "Sohal 2010 eq. 2.10, verified",
    cp: "Sohal 2010 eq. 2.9, verified",
  },
};

export const FLUIDS = { PbLi: PBLI, Li: LI, FLiBe: FLIBE, FLiNaK: FLINAK } as const;
export type FluidName = keyof typeof FLUIDS;

/** Wall electrical conductivities, S/m, for c = sigma_w t_w / (sigma a). Order-of-magnitude
 * engineering values, NOT sourced to a primary reference here -- pass your own for design work. */
export const WALL_SIGMA_APPROX = {
  /** Austenitic / RAFM steels (316L, EUROFER97) at 600-800 K: resistivity ~0.8-1.0 microohm m. */
  steel: 1.0e6,
  /** SiC flow-channel inserts: design targets 5-500 S/m. */
  sicFci: 100,
} as const;
