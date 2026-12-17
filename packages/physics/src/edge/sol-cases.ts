/** A SOL scenario on independent flux tubes: which tubes, what each carries upstream, how a 1-D leg
 * is set up on each, and the binary layout of precomputed ("baked") solutions. The machine enters as
 * a SolScenario (tube depths, the upstream heat-flux profile, ion mass, target incidence, cells), so
 * an offline bake (node), a browser worker (live solves) and an app (drawing) built on one scenario
 * all run exactly the same model.
 *
 * Assumptions, to be stated wherever a scenario is shown:
 *  - independent tubes: no cross-field transport between them (b_div = 1 in Lengyel terms);
 *  - upstream q_par(r) = q0 exp(-r / lambda_q) (sol.ts upstreamHeatFlux), the share fDiv of P_sep
 *    to the simulated divertor; upstream density flat across the SOL at n_sep;
 *  - the impurity as a fixed fraction of n_e everywhere (no injection or impurity transport). */

import type { HydrogenRates, RateTable } from "../atomic/rates";
import type { Equilibrium } from "../magnetics/equilibrium";
import { Leg1D, type LegDiagnostics } from "./leg1d";
import { buildSolTubes, upstreamHeatFlux, type SolTube } from "./sol";

/** What a SOL scenario needs to know about the machine. */
export interface SolScenario {
  /** Tube depths at the outboard midplane (mm). */
  depthsMm: readonly number[];
  /** Upstream heat-flux decay length (m). */
  lambdaQ: number;
  /** Share of P_sep to the simulated divertor. */
  fDiv: number;
  majorRadius: number;
  minorRadius: number;
  /** B/Bp at the outboard midplane, for q0. */
  pitch: number;
  /** Plasma ion mass (amu). */
  ionMass: number;
  /** Target incidence used for wall-normal heat flux (deg). */
  incidenceDeg: number;
  /** Default cells per leg. */
  nCells: number;
}

/** Midway depths between tubes (m), for the bands each tube is drawn in. */
export function bandEdges(depthsMm: readonly number[]): number[] {
  const d = depthsMm.map((x) => x * 1e-3);
  const e = [Math.max(0.05e-3, d[0] - (d[1] - d[0]) / 2)];
  for (let i = 0; i < d.length - 1; i++) e.push((d[i] + d[i + 1]) / 2);
  e.push(d[d.length - 1] + (d[d.length - 1] - d[d.length - 2]) / 2);
  return e;
}

/** The scenario's tubes, traced from the outboard midplane (direction -1 = against B). */
export function scenarioTubes(eq: Equilibrium, s: Pick<SolScenario, "depthsMm">, direction: 1 | -1 = -1): SolTube[] {
  return buildSolTubes(eq, s.depthsMm.map((x) => x * 1e-3), direction);
}

/** Upstream parallel heat flux at depth (m) for P_sep (W). */
export function scenarioHeatFlux(s: SolScenario, depth: number, Psep: number): number {
  return upstreamHeatFlux(depth, { Psep, fDiv: s.fDiv, lambdaQ: s.lambdaQ, majorRadius: s.majorRadius, minorRadius: s.minorRadius, pitch: s.pitch });
}

export type LegGeometry = "traced" | "uniform";

export interface LegCase {
  Psep: number;
  nsep: number;
  cz: number;
}

/** A Leg1D on one tube: the traced area profile ("traced") or the same length with constant area
 * ("uniform" reference). */
export function legForTube(tube: SolTube, geometry: LegGeometry, c: LegCase, rates: HydrogenRates, argon: RateTable, s: SolScenario, nCells: number = s.nCells, o: { neutralProjection?: boolean } = {}): Leg1D {
  return new Leg1D({
    length: tube.length,
    nCells,
    area: geometry === "traced" ? tube.area : undefined,
    qUpstream: scenarioHeatFlux(s, tube.depth, c.Psep),
    nUpstream: c.nsep,
    hydrogen: rates,
    ionMass: s.ionMass,
    impurity: { cooling: argon, fraction: c.cz },
    ...(o.neutralProjection ? { neutralDiffusionFactor: tube.pitchSq } : {}),
  });
}

/** Per-case scalars stored with each profile. */
export const CASE_SCALARS = [
  "converged", "targetTemp", "targetDensity", "targetFlux", "targetHeatFlux", "qPerpMW", "frontDistance",
  "powerLossFraction", "momentumLossFraction", "upstreamTemp", "radiatedFraction", "energyResidual", "qUpstream",
] as const;
/** Per-cell fields (N each) after the faces (N + 1). */
export const CASE_FIELDS = ["T", "n", "v", "nn", "prad"] as const;

export function caseFloats(n: number): number {
  return CASE_SCALARS.length + (n + 1) + CASE_FIELDS.length * n;
}

/** Pack a solved leg into a Float32Array record (qPerpMW at the scenario's target incidence). */
export function encodeCase(leg: Leg1D, d: LegDiagnostics, converged: boolean, s: Pick<SolScenario, "incidenceDeg">): Float32Array {
  const n = leg.n;
  const out = new Float32Array(caseFloats(n));
  const p = leg.profile();
  const sinT = Math.sin((s.incidenceDeg * Math.PI) / 180);
  const radiated = d.balance.impurity + d.balance.hydrogen;
  const sc: Record<(typeof CASE_SCALARS)[number], number> = {
    converged: converged ? 1 : 0,
    targetTemp: d.targetTemp,
    targetDensity: d.targetDensity / 1e20,
    targetFlux: d.targetFlux / 1e24,
    targetHeatFlux: d.targetHeatFlux / 1e6,
    qPerpMW: (d.targetHeatFlux * sinT) / 1e6,
    frontDistance: d.frontDistance,
    powerLossFraction: d.powerLossFraction,
    momentumLossFraction: d.momentumLossFraction,
    upstreamTemp: d.upstreamTemp,
    radiatedFraction: radiated / d.balance.in,
    energyResidual: d.balance.residual / d.balance.in,
    qUpstream: d.balance.in / 1e9,
  };
  let k = 0;
  for (const key of CASE_SCALARS) out[k++] = sc[key];
  for (let i = 0; i <= n; i++) out[k++] = leg.sf[i];
  const fields = { T: p.T, n: p.n.map((x) => x / 1e20), v: p.v.map((x) => x / 1e3), nn: p.nn.map((x) => x / 1e18), prad: p.pImpurity.map((x, i) => (x + p.pHydrogen[i]) / 1e6) };
  for (const f of CASE_FIELDS) for (let i = 0; i < n; i++) out[k++] = fields[f][i];
  return out;
}

export interface DecodedCase {
  scalars: Record<(typeof CASE_SCALARS)[number], number>;
  /** Faces and centres (m from upstream), and fields: T [eV], n [1e20 m^-3], v [km/s],
   * nn [1e18 m^-3], prad [MW/m^3]. */
  faces: Float32Array;
  centres: Float32Array;
  fields: Record<(typeof CASE_FIELDS)[number], Float32Array>;
}

export function decodeCase(buf: Float32Array, n: number): DecodedCase {
  let k = 0;
  const scalars = {} as DecodedCase["scalars"];
  for (const key of CASE_SCALARS) scalars[key] = buf[k++];
  const faces = buf.subarray(k, k + n + 1);
  k += n + 1;
  const centres = new Float32Array(n);
  for (let i = 0; i < n; i++) centres[i] = 0.5 * (faces[i] + faces[i + 1]);
  const fields = {} as DecodedCase["fields"];
  for (const f of CASE_FIELDS) { fields[f] = buf.subarray(k, k + n); k += n; }
  return { scalars, faces, centres, fields };
}

/** Restore a leg's state from a decoded case (to warm-start a live solve from a baked one). */
export function restoreLeg(leg: Leg1D, c: DecodedCase): void {
  const n = leg.n;
  leg.setFaces(c.faces);
  const e = 1.602176634e-19;
  for (let i = 0; i < n; i++) {
    const ni = c.fields.n[i] * 1e20, T = c.fields.T[i], v = c.fields.v[i] * 1e3;
    const k = i * leg.nv;
    leg.u[k] = ni;
    leg.u[k + 1] = ni * v;
    leg.u[k + 3] = c.fields.nn[i] * 1e18;
    if (leg.nv === 5) { leg.u[k + 2] = 1.5 * ni * T * e; leg.u[k + 4] = 1.5 * ni * T * e; } // baked cases are single-T
    else leg.u[k + 2] = 3 * ni * T * e;
  }
}

/** Bake index: case (tube, geometry, iP, iN, iC) -> record number. */
export interface BakeManifest {
  version: 1;
  created: string;
  nCells: number;
  floatsPerCase: number;
  depthsMm: number[];
  Psep: number[];
  nsep: number[];
  cz: number[];
  geometries: LegGeometry[];
  /** "converged" flag duplicated here for quick scans; -1 = not computed. */
  status: number[];
  notes: string[];
}

export function caseIndex(m: Pick<BakeManifest, "depthsMm" | "geometries" | "Psep" | "nsep" | "cz">, tube: number, geom: number, iP: number, iN: number, iC: number): number {
  return ((((tube * m.geometries.length + geom) * m.Psep.length + iP) * m.nsep.length + iN) * m.cz.length) + iC;
}
