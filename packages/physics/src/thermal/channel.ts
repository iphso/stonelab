// Single-phase channel energy balance: march a coolant along a heated duct from inlet
// to outlet. The caller supplies, per segment, the heat the walls deliver given the
// local bulk temperature and film state (a closure over its own wall model), so any
// wall model -- a slab, a fixed flux, a fin -- plugs in. Enthalpy is cp*T (cp is
// constant in every fluid set), so T_out = T_in + Q/(mdot cp) closes energy exactly.
//
// Bulk properties at the segment-midpoint temperature (see marchChannel).
// Pressure drop: Darcy friction per segment plus lumped minor losses at the inlet.

import { ductConvection, type ConvectionState, type NusseltCorrelation } from "./convection.js";
import type { FluidProps } from "./materials.js";

export interface ChannelSpec {
  fluid: FluidProps;
  massFlow: number; // kg/s
  inletK: number;
  hydraulicDiameter: number; // m
  correlation: NusseltCorrelation;
  /** Multipliers for uncertainty studies (1 = nominal). */
  hMultiplier?: number;
  muMultiplier?: number;
  kMultiplier?: number;
  /** Sum of minor-loss coefficients, applied with the inlet dynamic pressure. */
  minorLossK?: number;
  /** Flow area for the minor-loss dynamic pressure (default: flowArea(0)). */
  minorLossArea?: number;
  nSegments: number;
  /** Re-evaluate every segment at its corrected midpoint T (2x cost, ~mK effect). */
  corrector?: boolean;
  segmentLength(i: number): number;
  flowArea(i: number): number;
  /** Heat into the fluid over segment i, W, given its bulk T and film state. */
  wallHeat(i: number, bulkK: number, conv: ConvectionState): number;
}

export interface ChannelResult {
  tIn: Float64Array;
  tMid: Float64Array;
  tOut: Float64Array;
  heat: Float64Array; // W per segment
  velocity: Float64Array;
  Re: Float64Array;
  h: Float64Array;
  dpFriction: number; // Pa
  dpMinor: number; // Pa
  outletK: number;
  totalHeat: number; // W
  outOfRange: number; // segments outside the correlation's range
  laminar: number;
}

export function allocChannel(n: number): ChannelResult {
  return {
    tIn: new Float64Array(n), tMid: new Float64Array(n), tOut: new Float64Array(n), heat: new Float64Array(n),
    velocity: new Float64Array(n), Re: new Float64Array(n), h: new Float64Array(n),
    dpFriction: 0, dpMinor: 0, outletK: 0, totalHeat: 0, outOfRange: 0, laminar: 0,
  };
}

export function marchChannel(c: ChannelSpec, r: ChannelResult = allocChannel(c.nSegments)): ChannelResult {
  const f = c.fluid, mdot = c.massFlow, cp = f.cp;
  const hm = c.hMultiplier ?? 1, mum = c.muMultiplier ?? 1, km = c.kMultiplier ?? 1;
  const conv: ConvectionState = { Re: 0, Pr: 0, Nu: 0, h: 0, f: 0, inRange: true, laminar: false };
  let T = c.inletK, qPrev = 0, dp = 0, total = 0;
  r.outOfRange = 0; r.laminar = 0;
  const evalAt = (i: number, Tm: number): number => {
    const rho = f.rho(Tm), v = mdot / (rho * c.flowArea(i));
    ductConvection(c.correlation, rho, v, c.hydraulicDiameter, f.mu(Tm) * mum, cp, f.k(Tm) * km, conv);
    conv.h *= hm;
    r.velocity[i] = v;
    return c.wallHeat(i, Tm, conv);
  };
  for (let i = 0; i < c.nSegments; i++) {
    r.tIn[i] = T;
    // Bulk T at the segment midpoint, predicted from the previous segment's heat (the
    // first segment, and every segment when `corrector` is set, gets a second pass).
    // Only the property/film evaluation point depends on this; energy closes exactly.
    let Tm = T + qPrev / (2 * mdot * cp);
    let Q = evalAt(i, Tm);
    if (i === 0 || c.corrector) { Tm = T + Q / (2 * mdot * cp); Q = evalAt(i, Tm); }
    r.tMid[i] = Tm; r.heat[i] = Q; r.Re[i] = conv.Re; r.h[i] = conv.h;
    if (!conv.inRange) r.outOfRange++;
    if (conv.laminar) r.laminar++;
    dp += (conv.f * c.segmentLength(i) / c.hydraulicDiameter) * 0.5 * f.rho(Tm) * r.velocity[i] * r.velocity[i];
    T += Q / (mdot * cp);
    r.tOut[i] = T;
    total += Q; qPrev = Q;
  }
  const rho0 = f.rho(c.inletK), v0 = mdot / (rho0 * (c.minorLossArea ?? c.flowArea(0)));
  r.dpFriction = dp;
  r.dpMinor = (c.minorLossK ?? 0) * 0.5 * rho0 * v0 * v0;
  r.outletK = T; r.totalHeat = total;
  return r;
}
