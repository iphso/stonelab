/** Example design points, as inputs for the 0-D models. */

import type { LengyelInput } from "./lengyel";

/** StoneLab's example tokamak (test/magnetics/fixtures/geqdsk-example): a high-field, ARC-class machine with round
 * parameters of our own, not a model of any device. The connection lengths scale as 10 MA / I_p (L ~ q ~ 1/I_p).
 * Seed impurities are left to the caller. */
export function exampleTokamak(over: Partial<Omit<LengyelInput, "seed">> & Pick<LengyelInput, "seed">): LengyelInput {
  const Ip = over.plasmaCurrent ?? 10e6;
  const base: LengyelInput = {
    majorRadius: 4.5,
    minorRadius: 1.2,
    magneticFieldOnAxis: 11,
    plasmaCurrent: Ip,
    arealElongation: 1.6,
    elongationRatioArealToPsi95: 1.03,
    triangularityPsi95: 0.35,
    averageIonMass: 2.5,
    powerCrossingSeparatrix: 100e6,
    separatrixElectronDensity: 1.0e20,
    fractionOfPsolToDivertor: 0.5,
    divertorBroadeningFactor: 3.0,
    parallelConnectionLength: 100 * (10e6 / Ip),
    parallelConnectionLengthOmpToXpt: 40 * (10e6 / Ip),
    momentumLossFraction: 0.5,
    targetAngleOfIncidence: (3 * Math.PI) / 180,
    wallTemperature: 900,
    sheathHeatTransmissionFactor: 7.5,
    ratioOfUpstreamToAveragePoloidalField: 1.4,
    conductionPrefactorInDivertor: 7 / 4,
    conductionPrefactorInMainChamber: 7 / 4,
    SOLConductionFraction: 0.9,
    iterationsForLengyelModel: 5,
    iterationsForAlphat: 50,
    seed: over.seed,
  };
  return { ...base, ...over, plasmaCurrent: Ip };
}
