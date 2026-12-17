// Temperature-dependent material properties (solids + molten salt) for the thermal core.
// Every number carries its source and how far it was checked (docs/blanket-thermal.md).
//
// Solid conductivities are polynomials k(T) = sum_n c_n (T - offset)^n, so the
// Kirchhoff transform Theta(T) = integral k dT is a polynomial too: conduction with
// temperature-dependent k through a layer whose heat flux q(x) is known reduces to
// Theta(T(x)) = Theta(T(0)) - integral_0^x q dx, then one Newton inversion. That is
// exact (no spatial discretisation), which is what makes the model both fast and
// checkable against closed forms to machine precision.

export interface Conductivity {
  name: string;
  /** Polynomial coefficients in (T - offsetK), W/m/K. */
  coeffs: readonly number[];
  offsetK: number;
  /** Range the fit was made over (outside it the value is extrapolated). */
  validK: readonly [number, number];
  source: string;
}

export function conductivity(m: Conductivity, T: number): number {
  const u = T - m.offsetK;
  const c = m.coeffs;
  let k = 0;
  for (let n = c.length - 1; n >= 0; n--) k = k * u + c[n];
  return k;
}

/** Kirchhoff potential Theta(T) = integral k dT (W/m), up to a constant. */
export function kirchhoff(m: Conductivity, T: number): number {
  const u = T - m.offsetK;
  const c = m.coeffs;
  let th = 0;
  for (let n = c.length - 1; n >= 0; n--) th = th * u + c[n] / (n + 1);
  return th * u;
}

/** Solve Theta(T) = target for T by Newton (Theta is monotone: k > 0). */
export function invertKirchhoff(m: Conductivity, target: number, guessK: number): number {
  let T = guessK;
  for (let it = 0; it < 60; it++) {
    const k = conductivity(m, T);
    if (!(k > 0)) throw new Error(`thermal: ${m.name} conductivity non-positive at ${T.toFixed(1)} K`);
    const dT = (kirchhoff(m, T) - target) / k;
    T -= dT;
    if (Math.abs(dT) <= 1e-12 * Math.abs(T) + 1e-13) return T;
  }
  throw new Error(`thermal: Kirchhoff inversion did not converge for ${m.name}`);
}

export const constantConductivity = (k: number, name = `k=${k}`): Conductivity => ({
  name, coeffs: [k], offsetK: 0, validK: [0, Infinity], source: "constant (test/verification)",
});

/** Tungsten, unirradiated. ITER Materials Properties Handbook cubic in deg C (as
 * quoted widely, e.g. in FESTIM examples): 172 W/m/K at 300 K, 121 at 1000 K, 100 at
 * 2000 K; agrees with the CRC table (174/118/98) within ~3%. Recalled, not re-read
 * from the handbook in this session. Neutron irradiation lowers it (not modelled). */
export const TUNGSTEN: Conductivity = {
  name: "W",
  coeffs: [174.9274, -0.1067, 5.0067e-5, -7.8349e-9],
  offsetK: 273.15,
  validK: [300, 3000],
  source: "ITER MPH fit, T in degC (recalled; matches CRC values to ~3%)",
};

/** Inconel 718. Linear least-squares fit (residual < 0.12 W/m/K) to the Special
 * Metals INCONEL 718 datasheet thermal-conductivity table (79..172 Btu.in/ft2.h.F
 * over 70..1800 F, i.e. 11.4..24.8 W/m/K over 21..982 C). Table values recalled from
 * the datasheet, not re-read in this session; quote +-5%. */
export const INCONEL718: Conductivity = {
  name: "Inconel 718",
  coeffs: [11.2133, 0.0139237],
  offsetK: 273.15,
  validK: [294, 1255],
  source: "linear fit to Special Metals 718 datasheet (recalled), +-5%",
};

/** Beryllium, unirradiated. Quadratic fit (residual < 3.5 W/m/K) to the CRC Handbook
 * table: 161/139/126/107/89/73 W/m/K at 400/500/600/800/1000/1200 K. Recalled. The
 * outer stack is far from any limit, so its k barely matters. */
export const BERYLLIUM: Conductivity = {
  name: "Be",
  coeffs: [231.8401, -0.2129641, 6.812929e-5],
  offsetK: 0,
  validK: [400, 1200],
  source: "quadratic fit to CRC Handbook values (recalled)",
};

// ---------------------------------------------------------------- FLiBe (liquid)

/** A liquid coolant with T-dependent properties (cp constant: enthalpy = cp T). */
export interface FluidProps {
  name: string;
  rho(T: number): number; // kg/m^3
  cp: number; // J/kg/K, temperature-independent in every set below
  k(T: number): number; // W/m/K
  mu(T: number): number; // Pa.s
  /** Electrical conductivity, S/m (only for the MHD diagnostic). */
  sigma: number;
  freezeK: number;
  source: string;
}

/** Romatoski & Hu, Ann. Nucl. Energy 109 (2017) 635 recommended FLiBe set:
 * rho = 2413 - 0.4884 T, cp = 2386, k = 1.1, mu = 1.16e-4 exp(3755/T).
 * The PDF could not be opened in this session (lit_review.md marks it P), so these
 * are recalled values. mu and cp are identical to ORNL-4658 Table 8.1 (verified, in
 * our literature copy); rho is 1.5% above it at 800 K and k 10% above (within
 * the +-10% the ORNL table quotes). */
export type FlibeProps = FluidProps;

export const FLIBE_ROMATOSKI: FlibeProps = {
  name: "romatoski2017",
  rho: (T) => 2413 - 0.4884 * T,
  cp: 2386,
  k: () => 1.1,
  mu: (T) => 1.16e-4 * Math.exp(3755 / T),
  sigma: 154,
  freezeK: 732.2,
  source: "Romatoski & Hu 2017 (recalled; mu, cp cross-checked against ORNL-4658)",
};

/** ORNL-4658 (Thoma 1971) Table 8.1, Li2BeF4, read from the local OCR copy:
 * mu = 0.116 exp(3755/T) cP (+-7%), k = 0.010 W/cm/C (+-10%), cp = 0.57 cal/g/C (+-3%),
 * rho = 2.214 - 4.2e-4 T[C] g/cm^3 (+-1%), sigma = 1.54 /ohm/cm at 500 C (+-10%),
 * melting point 459.1 C. */
export const FLIBE_ORNL4658: FlibeProps = {
  name: "ornl4658",
  rho: (T) => 1000 * (2.214 - 4.2e-4 * (T - 273.15)),
  cp: 0.57 * 4186.8,
  k: () => 1.0,
  mu: (T) => 1.16e-4 * Math.exp(3755 / T),
  sigma: 154,
  freezeK: 459.1 + 273.15,
  source: "ORNL-4658 Table 8.1 (verified from local copy)",
};

/** The constant properties Sorbom 2015 tabulates (Table 5, FLiBe at 950 K), which the
 * FESTIM-ARC study also uses (1940 / 2400 / 1.0 / 6 mPa.s). For replicating their
 * estimate only: the channel FLiBe actually sits at 800-830 K, where mu is ~2x higher. */
export const FLIBE_SORBOM: FlibeProps = {
  name: "sorbom2015",
  rho: () => 1940,
  cp: 2400,
  k: () => 1.0,
  mu: () => 0.006,
  sigma: 154,
  freezeK: 732,
  source: "Sorbom 2015 Table 5 (constant, 950 K)",
};

export const FLIBE_SETS = {
  romatoski2017: FLIBE_ROMATOSKI,
  ornl4658: FLIBE_ORNL4658,
  sorbom2015: FLIBE_SORBOM,
} as const;
export type FlibeSetName = keyof typeof FLIBE_SETS;

// ---------------------------------------------------------------- other breeders / coolants
// Correlations as commonly quoted; the coefficients are recalled (not re-read from the
// source PDFs in this session), each within the scatter its source states. cp is held at
// the value near the operating point (the FluidProps contract: enthalpy = cp T).

/** FLiNaK (LiF-NaF-KF 46.5-11.5-42 mol%), Sohal et al. 2010 (INL/EXT-10-18297)
 * recommended: rho = 2579.3 - 0.624 T, mu = 4.0e-5 exp(4170/T), k = 0.36 + 5.6e-4 T,
 * cp = 1884. sigma ~ 200 S/m near 900 K (order of magnitude). Melts at 727 K. */
export const FLINAK_SOHAL: FluidProps = {
  name: "flinak",
  rho: (T) => 2579.3 - 0.624 * T,
  cp: 1884,
  k: (T) => 0.36 + 5.6e-4 * T,
  mu: (T) => 4.0e-5 * Math.exp(4170 / T),
  sigma: 200,
  freezeK: 727,
  source: "Sohal 2010 recommended FLiNaK set (recalled)",
};

/** Pb-15.7Li eutectic, Mas de les Valls et al. 2008 (Fusion Eng. Des. 83) / Martelli 2019:
 * rho = 10520.35 - 1.19051 T, cp = 195 - 9.116e-3 T (189 at 700 K, held constant),
 * k = 9.144 + 0.019631 T, mu = 1.87e-4 exp(11640 / (R T)), sigma ~ 7.7e5 S/m near 700 K.
 * Melts at 508 K. */
export const PBLI_MDLV: FluidProps = {
  name: "pbli",
  rho: (T) => 10520.35 - 1.19051 * T,
  cp: 189,
  k: (T) => 9.144 + 0.019631 * T,
  mu: (T) => 1.87e-4 * Math.exp(11640 / (8.314 * T)),
  sigma: 7.7e5,
  freezeK: 508,
  source: "Mas de les Valls 2008 PbLi set (recalled)",
};

/** Liquid lithium, Davison 1968 (NASA TN D-4650) fits: rho = 278.5 - 0.04657 T +
 * 274.6 (1 - T/3500)^0.467, k = 22.28 + 0.0500 T - 1.243e-5 T^2,
 * ln mu = -4.164 - 0.6374 ln T + 292.1 / T, cp ~ 4200 near 800 K; sigma ~ 3.3e6 S/m.
 * Melts at 453.7 K. */
export const LITHIUM_DAVISON: FluidProps = {
  name: "lithium",
  rho: (T) => 278.5 - 0.04657 * T + 274.6 * Math.pow(1 - T / 3500, 0.467),
  cp: 4200,
  k: (T) => 22.28 + 0.05 * T - 1.243e-5 * T * T,
  mu: (T) => Math.exp(-4.164 - 0.6374 * Math.log(T) + 292.1 / T),
  sigma: 3.3e6,
  freezeK: 453.7,
  source: "Davison 1968 lithium fits (recalled)",
};

/** Helium at 8 MPa (HCPB): ideal gas rho = P / (R T), cp = 5193, Petersen (1970)
 * k = 2.682e-3 (1 + 1.123e-3 P[bar]) T^(0.71 (1 - 2e-4 P[bar])), mu = 3.674e-7 T^0.7. */
export const HELIUM_8MPA: FluidProps = {
  name: "helium8mpa",
  rho: (T) => 8e6 / (2077.1 * T),
  cp: 5193,
  k: (T) => 2.682e-3 * (1 + 1.123e-3 * 80) * Math.pow(T, 0.71 * (1 - 2e-4 * 80)),
  mu: (T) => 3.674e-7 * Math.pow(T, 0.7),
  sigma: 0,
  freezeK: 0,
  source: "Petersen 1970 helium correlations, 8 MPa",
};

/** Every coolant the thermal models accept: the FLiBe sets plus the other breeders. */
export const COOLANTS = {
  ...FLIBE_SETS,
  flinak: FLINAK_SOHAL,
  pbli: PBLI_MDLV,
  lithium: LITHIUM_DAVISON,
  helium8mpa: HELIUM_8MPA,
} as const;
export type CoolantName = keyof typeof COOLANTS;
