// Faraday bookkeeping: what a mass of deposit per charge passed can and cannot mean.

import { FARADAY } from "./kinetics";

/** Standard atomic weights, g/mol (IUPAC 2021 abridged values). */
export const ATOMIC_MASS: Record<string, number> = {
  Li: 6.94, Na: 22.990, K: 39.098, Mg: 24.305, Ca: 40.078, Fe: 55.845, Cu: 63.546,
  La: 138.91, Ce: 140.12, Pr: 140.91, Nd: 144.24, Sm: 150.36, Gd: 157.25, Tb: 158.93,
  Dy: 162.50, Ho: 164.93, Y: 88.906, W: 183.84, Ta: 180.95, Mo: 95.95,
  C: 12.011, O: 15.999, F: 18.998, Cl: 35.45,
};

/** Grams of element deposited per ampere-hour at 100 % current efficiency from oxidation state n. */
export function gramsPerAmpHour(element: string, n: number): number {
  const M = ATOMIC_MASS[element];
  if (M === undefined) throw new Error(`gramsPerAmpHour: unknown element ${element}`);
  return (M * 3600) / (n * FARADAY);
}

/** A deposit weighed as metal + occluded salt: apparent yield Y (deposit g / Ah) = Y_F CE / (1 - w),
 * w the salt mass fraction of the deposit. Given Y and CE, the salt fraction. */
export function occludedSaltFraction(apparentYield: number, faradayYield: number, ce: number): number {
  return 1 - (ce * faradayYield) / apparentYield;
}

/** The smallest salt fraction consistent with an apparent yield (CE = 1); 0 if Y <= Y_F. */
export function minimumSaltFraction(apparentYield: number, faradayYield: number): number {
  return Math.max(0, occludedSaltFraction(apparentYield, faradayYield, 1));
}

/** Mean current x CE / (1 - w) implied by a deposit mass (g) over t seconds. */
export function impliedEffectiveCurrent(depositGrams: number, seconds: number, faradayYield: number): number {
  return depositGrams / (faradayYield * seconds / 3600);
}
