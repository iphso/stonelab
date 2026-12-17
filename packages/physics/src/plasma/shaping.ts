/** 0-D tokamak shaping and field estimates (ITER Physics Basis ch. 1 app. A; cfspopcon). SI. */

import { MU0 } from "./formulary";

export interface ShapeInput {
  majorRadius: number;
  minorRadius: number;
  /** T */
  magneticFieldOnAxis: number;
  /** A */
  plasmaCurrent: number;
  arealElongation: number;
  /** kappa_areal / kappa_95 */
  elongationRatioArealToPsi95: number;
  triangularityPsi95: number;
}

export interface Shape {
  inverseAspectRatio: number;
  elongationPsi95: number;
  fShaping: number;
  qStar: number;
  cylindricalSafetyFactor: number;
  /** Separatrix-averaged poloidal field (T). */
  separatrixAveragePoloidalField: number;
  /** Outboard-midplane fields (T) and the field-line pitch B/Bp there. */
  BpolOmp: number;
  BtorOmp: number;
  fieldlinePitchAtOmp: number;
  surfaceArea: number;
}

const shapeFactor = (kappa: number, delta: number) => (1 + kappa * kappa * (1 + 2 * delta * delta - 1.2 * delta ** 3)) / 2;

export function tokamakShape(s: ShapeInput): Shape {
  const R = s.majorRadius, a = s.minorRadius, B0 = s.magneticFieldOnAxis, Ip = s.plasmaCurrent;
  const eps = a / R;
  const k95 = s.arealElongation / s.elongationRatioArealToPsi95;
  const d = s.triangularityPsi95;
  const fShaping = shapeFactor(s.arealElongation, d) * ((1.17 - 0.65 * eps) / (1 - eps * eps) ** 2);
  const qStar = (5 * (eps * R) ** 2 * B0) / ((Ip / 1e6) * R) * fShaping;
  const c1 = Math.sqrt(shapeFactor(s.arealElongation, d));
  const Bpa = (MU0 * Ip) / (2 * Math.PI * a * c1);
  const c2 = Math.sqrt(shapeFactor(k95, d));
  const circumference = 2 * Math.PI * a * c2;
  const qcyl = (B0 / ((MU0 * Ip) / circumference)) * (a / R) * c2;
  const BpolOmp = (MU0 * Ip) / (2 * Math.PI * a);
  const BtorOmp = B0 * (R / (R + a));
  return {
    inverseAspectRatio: eps,
    elongationPsi95: k95,
    fShaping,
    qStar,
    cylindricalSafetyFactor: qcyl,
    separatrixAveragePoloidalField: Bpa,
    BpolOmp,
    BtorOmp,
    fieldlinePitchAtOmp: Math.hypot(BtorOmp, BpolOmp) / BpolOmp,
    surfaceArea: 2 * Math.PI * R * R * eps * s.arealElongation * (Math.PI + 2 - (Math.PI - 2) * eps),
  };
}
