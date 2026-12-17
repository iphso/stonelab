/** Extended Lengyel model for detachment onset (Body, Kallenbach & Eich, Nucl. Fusion 2025;
 * reference implementation github.com/cfs-energy/extended-lengyel on cfspopcon), as used for the
 * ARC exhaust design in Eich & Body et al., J. Plasma Phys. 92 E66 (2026).
 *
 * Given the upstream scenario (P_sep, n_sep, shape, field) and a target condition (momentum loss
 * at detachment onset -> T_e,target via fits to the Kallenbach model), it returns the seeded
 * impurity concentration c_z needed, with:
 *   - the Lengyel energy integral in the conduction region, split at the divertor entrance with
 *     heat-flux broadening b = lambda_INT / lambda_q in the leg (S correction),
 *   - convection-layer power/momentum losses from fits (cc interface),
 *   - Zeff-dependent conductivity (Goldston kappa_z), iterated to self-consistency,
 *   - lambda_q from Eich 2020 (alpha_t broadening), iterated on alpha_t,
 * then target density, ion flux, divertor neutral pressure and wall-normal heat flux.
 *
 * Port is line-for-line (same iteration counts, same clipping) and is checked point-for-point against the
 * reference implementation's outputs on the example tokamak, every output to 1e-8 (test/plasma/lengyel-example.test.ts;
 * fixture from test/plasma/make_lengyel_reference.py). SI units; temperatures eV. Seed impurities with weights (mixtures) and optional fixed background impurities. */

import type { ImpurityCurve } from "../atomic/radas";
import {
  AMU, E_CHARGE, K_BOLTZMANN, KAPPA_E0, alphaT, goldstonKappaZ, larmorRadius, meanThermalSpeed, soundSpeed, totalPressure,
} from "./formulary";
import { tokamakShape, type ShapeInput } from "./shaping";

/** Stangeby 2018 eq. 33 fits to the Kallenbach model (extended_lengyel/curve_fit.yml). */
export const KALLENBACH_FITS = {
  fdens: { amplitude: 0.5587910467003282, width: 2.020427078509838, shape: 0.9600157520406738 },
  fmom: { amplitude: 0.8858679172531956, width: 3.8263045353064467, shape: 0.8282347762381935 },
  fpow: { amplitude: 0.8532115334413933, width: 5.195481324376164, shape: 0.9642427916765323 },
};
type Fit = { amplitude: number; width: number; shape: number };
const fitFn = (Te: number, f: Fit) => 1 - f.amplitude * Math.pow(1 - Math.exp(-Te / f.width), f.shape);

/** Target T_e at which the Kallenbach fit gives momentum loss f_mom. */
export function targetTempFromMomentumLoss(fmom: number, f: Fit = KALLENBACH_FITS.fmom): number {
  return -f.width * Math.log(1 - Math.pow((1 - fmom) / f.amplitude, 1 / f.shape));
}

/** Weighted impurity mix: c_s = c_z * weight (seed) or weight (fixed). */
export interface ImpurityMix {
  curves: ImpurityCurve[];
  weights: number[];
}

export interface LengyelInput extends ShapeInput {
  /** Average ion mass (amu). */
  averageIonMass: number;
  /** W */
  powerCrossingSeparatrix: number;
  /** m^-3 */
  separatrixElectronDensity: number;
  /** Share of P_sep to the divertor studied, before the (1 - 1/e) first-lambda_q factor. */
  fractionOfPsolToDivertor: number;
  divertorBroadeningFactor: number;
  /** OMP -> target, and OMP -> X-point, parallel lengths (m). */
  parallelConnectionLength: number;
  parallelConnectionLengthOmpToXpt: number;
  /** Momentum loss fraction defining detachment onset (CFS: 0.5). */
  momentumLossFraction: number;
  /** rad */
  targetAngleOfIncidence: number;
  /** K */
  wallTemperature: number;
  sheathHeatTransmissionFactor?: number;
  ratioOfUpstreamToAveragePoloidalField: number;
  conductionPrefactorInDivertor?: number;
  conductionPrefactorInMainChamber?: number;
  SOLConductionFraction?: number;
  iterationsForLengyelModel?: number;
  iterationsForAlphat?: number;
  seed: ImpurityMix;
  fixed?: ImpurityMix;
}

/** Outputs, named as in the cfspopcon dataset. */
export interface LengyelResult {
  impurity_fraction: number;
  radiated_fraction_above_xpt: number;
  divertor_z_effective: number;
  separatrix_z_effective: number;
  divertor_entrance_electron_temp: number;
  separatrix_electron_temp: number;
  separatrix_total_pressure: number;
  SOL_power_loss_fraction: number;
  SOL_radiated_power_fraction: number;
  parallel_heat_flux_at_target: number;
  parallel_heat_flux_at_cc_interface: number;
  alpha_t: number;
  q_parallel: number;
  lambda_q: number;
  target_electron_temp: number;
  electron_temp_at_cc_interface: number;
  SOL_power_loss_fraction_in_convection_layer: number;
  sound_speed_at_target: number;
  electron_density_at_target: number;
  parallel_ion_flux_to_target: number;
  perp_ion_flux_to_target: number;
  neutral_pressure_in_divertor: number;
  heat_flux_perp_to_target: number;
  flux_density_to_pascals_factor: number;
  divertor_parallel_length: number;
  q_star: number;
  cylindrical_safety_factor: number;
  separatrix_average_poloidal_field: number;
  fieldline_pitch_at_omp: number;
}

/** sum_s w_s L_INT,s(a, max(b, a)). */
function mixLint(mix: ImpurityMix | undefined, a: number, b: number): number {
  if (!mix) return 0;
  const hi = Math.max(b, a);
  let s = 0;
  for (let i = 0; i < mix.curves.length; i++) s += mix.weights[i] * mix.curves[i].Lint(a, hi);
  return s;
}
/** sum_s w_s <Z_s>(<Z_s> - 1). */
function mixZ(mix: ImpurityMix | undefined, Te: number): number {
  if (!mix) return 0;
  let s = 0;
  for (let i = 0; i < mix.curves.length; i++) {
    const z = mix.curves[i].charge(Te);
    s += mix.weights[i] * z * (z - 1);
  }
  return s;
}
const zEff = (inp: LengyelInput, Te: number, cz: number) => 1 + cz * mixZ(inp.seed, Te) + mixZ(inp.fixed, Te);

export function extendedLengyel(inp: LengyelInput): LengyelResult {
  const shape = tokamakShape(inp);
  const R = inp.majorRadius, a = inp.minorRadius;
  const mi = inp.averageIonMass * AMU;
  const gamma = inp.sheathHeatTransmissionFactor ?? 7.5;
  const cDiv = inp.conductionPrefactorInDivertor ?? 3.5;
  const cMain = inp.conductionPrefactorInMainChamber ?? 3.5;
  const fCond = inp.SOLConductionFraction ?? 1;
  const nIter = inp.iterationsForLengyelModel ?? 5;
  const nAlpha = inp.iterationsForAlphat ?? 5;
  const ne = inp.separatrixElectronDensity;
  const b = inp.divertorBroadeningFactor;
  const L = inp.parallelConnectionLength;
  const Ldiv = L - inp.parallelConnectionLengthOmpToXpt;

  // Convection layer (fits to the Kallenbach model) at detachment onset.
  const Tt = targetTempFromMomentumLoss(inp.momentumLossFraction);
  const fmomFit = fitFn(Tt, KALLENBACH_FITS.fmom);
  const fpowConv = fitFn(Tt, KALLENBACH_FITS.fpow);
  const fdens = fitFn(Tt, KALLENBACH_FITS.fdens);
  const Tcc = Tt / ((1 - fmomFit) / (2 * fdens));
  const fmom = inp.momentumLossFraction;

  const fShare = (1 - 1 / Math.E) * inp.fractionOfPsolToDivertor;
  let Tsep = 100;
  let alpha = 0;
  let r!: Omit<LengyelResult, "alpha_t" | "q_parallel" | "lambda_q" | "separatrix_z_effective"> & { separatrix_z_effective?: number };
  let qPar = 0, lambdaQ = 0, zSep = 1;

  for (let ia = 0; ia < nAlpha; ia++) {
    const rho = larmorRadius(Tsep, shape.separatrixAveragePoloidalField, mi);
    const lambdaAvg = (2 / 7) * 2.1 * (1 + 2.1 * Math.pow(alpha, 1.7)) * rho;
    lambdaQ = lambdaAvg / ((inp.ratioOfUpstreamToAveragePoloidalField * (R + a)) / R);
    qPar = ((inp.powerCrossingSeparatrix * fShare) / (2 * Math.PI * (R + a) * lambdaQ)) * shape.fieldlinePitchAtOmp;

    // Inner loop: S correction with self-consistent divertor Zeff.
    let zDiv = 1;
    let cz = 0, fradMain = 0, Tdiv = 0, psep = 0, fpow = 0, qt = 0, qcc = 0;
    for (let it = 0; it < nIter; it++) {
      const kappa = KAPPA_E0 / goldstonKappaZ(zDiv);
      Tdiv = Math.pow(Tcc ** 3.5 + (cDiv * fCond * (qPar / b) * Ldiv) / kappa, 2 / 7);
      Tsep = Math.pow(Tdiv ** 3.5 + (cMain * fCond * qPar * (L - Ldiv)) / kappa, 2 / 7);
      psep = totalPressure(ne, Tsep);
      // Two-point model: power loss needed to reach T_t (Stangeby 2018 eq. 15, f_other = 1).
      const TtBasic = ((8 * mi) / gamma ** 2) * (qPar ** 2 / psep ** 2) / E_CHARGE;
      fpow = Math.max(0, 1 - Math.sqrt((Tt / TtBasic) * (1 - fmom) ** 2));
      qt = qPar * (1 - fpow);
      qcc = qt / (1 - fpowConv);

      const LsCcDiv = mixLint(inp.seed, Tcc, Tdiv);
      const LsDivU = mixLint(inp.seed, Tdiv, Tsep);
      const LsCcU = mixLint(inp.seed, Tcc, Tsep);
      const LfCcDiv = mixLint(inp.fixed, Tcc, Tdiv);
      const LfDivU = mixLint(inp.fixed, Tdiv, Tsep);
      const LfCcU = mixLint(inp.fixed, Tcc, Tsep);
      const k = 2 * kappa * ne * ne * Tsep * Tsep;
      let qDiv2 = (LsDivU * (qcc ** 2 + k * LfCcDiv) + LsCcDiv * (qPar ** 2 - k * LfDivU)) / (LsDivU / b ** 2 + LsCcDiv);
      qDiv2 = Math.max(qDiv2, 0);
      fradMain = 1 - Math.sqrt(qDiv2) / qPar;
      cz = (qPar ** 2 + (1 / b ** 2 - 1) * qDiv2 - qcc ** 2) / (k * LsCcU) - LfCcU / LsCcU;
      zDiv = zEff(inp, Tdiv, cz);
    }
    zSep = zEff(inp, Tsep, cz);
    alpha = Math.max(
      0,
      alphaT({ ne, Te: Tsep, qcyl: shape.cylindricalSafetyFactor, majorRadius: R, ionMass: mi, zeff: zSep, meanIonCharge: 1 }),
    );
    r = {
      impurity_fraction: cz,
      radiated_fraction_above_xpt: fradMain,
      divertor_z_effective: zDiv,
      divertor_entrance_electron_temp: Tdiv,
      separatrix_electron_temp: Tsep,
      separatrix_total_pressure: psep,
      SOL_power_loss_fraction: fpow,
      SOL_radiated_power_fraction: 1 - b * (1 - fpow),
      parallel_heat_flux_at_target: qt,
      parallel_heat_flux_at_cc_interface: qcc,
      target_electron_temp: Tt,
      electron_temp_at_cc_interface: Tcc,
      SOL_power_loss_fraction_in_convection_layer: fpowConv,
    } as typeof r;
  }
  if (!(r.impurity_fraction > 0)) {
    r.impurity_fraction = NaN;
    r.divertor_z_effective = NaN;
  }

  // Target and divertor quantities.
  const cs = soundSpeed(Tt, mi);
  const neT = r.parallel_heat_flux_at_target / (gamma * Tt * E_CHARGE * cs);
  const sinT = Math.sin(inp.targetAngleOfIncidence);
  const gPar = neT * cs;
  const kT = K_BOLTZMANN * inp.wallTemperature;
  // Pressure of a one-sided Maxwellian flux of D2 molecules at the wall temperature.
  const fluxToPa = (2 * 1e20 * 0.25 * meanThermalSpeed(kT, 2 * mi)) / (1e20 * kT);
  return {
    ...(r as LengyelResult),
    separatrix_z_effective: zSep,
    alpha_t: alpha,
    q_parallel: qPar,
    lambda_q: lambdaQ,
    sound_speed_at_target: cs,
    electron_density_at_target: neT,
    parallel_ion_flux_to_target: gPar,
    perp_ion_flux_to_target: gPar * sinT,
    neutral_pressure_in_divertor: (gPar * sinT) / fluxToPa,
    heat_flux_perp_to_target: r.parallel_heat_flux_at_target * sinT,
    flux_density_to_pascals_factor: fluxToPa,
    divertor_parallel_length: Ldiv,
    q_star: shape.qStar,
    cylindrical_safety_factor: shape.cylindricalSafetyFactor,
    separatrix_average_poloidal_field: shape.separatrixAveragePoloidalField,
    fieldline_pitch_at_omp: shape.fieldlinePitchAtOmp,
  };
}
