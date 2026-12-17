/** Plasma formulary in SI (temperatures in eV unless named *_J): the constants and textbook
 * expressions shared by edge, core and exhaust models. Each formula cites where it is from and
 * matches cfspopcon's implementation (github.com/cfs-energy/cfspopcon), which the extended
 * Lengyel references use. Constants are CODATA 2018 (pint / scipy). */

export const E_CHARGE = 1.602176634e-19; // C, and J per eV
export const M_ELECTRON = 9.1093837015e-31; // kg
export const AMU = 1.6605390666e-27; // kg
export const EPS0 = 8.8541878128e-12; // F/m
export const MU0 = 1.25663706212e-6; // H/m
export const K_BOLTZMANN = 1.380649e-23; // J/K

/** Coulomb logarithm, Verdoolaege 2021 p. 6: 30.9 - ln(n_e^0.5 / T_e). n_e in m^-3, T_e in eV. */
export function coulombLog(ne: number, Te: number): number {
  return 30.9 - Math.log(Math.sqrt(ne) / Te);
}

/** Electron-electron collision frequency (1/s), Eich 2020 eq. B1. */
export function nuEE(ne: number, Te: number, lnL: number): number {
  const T = Te * E_CHARGE;
  return ((4 / 3) * Math.sqrt(2 * Math.PI) * ne * E_CHARGE ** 4 * lnL) / ((4 * Math.PI * EPS0) ** 2 * Math.sqrt(M_ELECTRON) * T ** 1.5);
}

/** Electron-ion collision frequency with the Zeff correction used by cfspopcon (Eich 2020). */
export function nuEI(ne: number, Te: number, lnL: number, zeff: number): number {
  const corr = (1 - 0.569) * Math.exp(-(((zeff - 1) / 3.25) ** 0.85)) + 0.569;
  return nuEE(ne, Te, lnL) * corr * zeff;
}

/** Separatrix turbulence parameter alpha_t, Eich 2020 eq. 9 (with the (1 + tau/Z) factor). */
export function alphaT(o: {
  ne: number;
  Te: number;
  qcyl: number;
  majorRadius: number;
  ionMass: number;
  zeff: number;
  meanIonCharge?: number;
  tau?: number;
}): number {
  const Z = o.meanIonCharge ?? 1, tau = o.tau ?? 1;
  const lnL = coulombLog(o.ne, o.Te);
  const cs = Math.sqrt((Z * o.Te * E_CHARGE) / o.ionMass);
  const nu = nuEI(o.ne, o.Te, lnL, o.zeff);
  return ((1.02 * nu) / cs) * (M_ELECTRON / o.ionMass) * o.qcyl ** 2 * o.majorRadius * (1 + tau / Z);
}

/** Larmor radius sqrt(T m) / (e B) (m), Eich 2020 eq. 1. */
export function larmorRadius(T: number, B: number, mass: number): number {
  return Math.sqrt(T * E_CHARGE * mass) / (E_CHARGE * B);
}

/** Mean thermal speed sqrt(8 T / (pi m)), T in J. */
export function meanThermalSpeed(T_J: number, mass: number): number {
  return Math.sqrt(((8 / Math.PI) * T_J) / mass);
}

/** Sound speed sqrt(2 T_e / m_i) for T_i = T_e (m/s). */
export function soundSpeed(Te: number, ionMass: number): number {
  return Math.sqrt((2 * Te * E_CHARGE) / ionMass);
}

/** Total (static + dynamic, e + i) pressure, Stangeby 2018 eq. 20 (Pa). */
export function totalPressure(ne: number, Te: number, tau = 1, z = 1, mach = 0): number {
  return (1 + mach * mach) * ne * Te * E_CHARGE * (1 + tau / z);
}

/** Brown & Goldston 2021 eq. 10: kappa = kappa_e0 / kappa_z(Zeff). */
export function goldstonKappaZ(zeff: number): number {
  return 0.672 + 0.076 * Math.sqrt(zeff) + 0.252 * zeff;
}

/** Spitzer-Harm electron parallel conductivity coefficient, W / (m eV^3.5). */
export const KAPPA_E0 = 2390.0;
