/** Corona collector sections: the section interface marchSection runs on, and the canonical
 * wire-in-tube precipitator (ports of stonelab.ehd_particles.WireTubeSection and march_section). */

import { type CoronaSolution, solveCorona, solveStats } from "./corona";
import { flowAroundEmitters, PipeFlow } from "./flow";
import { ionLossRate, type Parcels, Rng, trackPeriod, uniformInlet } from "./particles";
import { type Conductor, AxiElectrostatics, AxiGrid, discSdf, gradedFaces, peekOnsetField, rodSdf } from "./electrostatics";

/** What marchSection needs of a section: the tube radius, the number of periods, the ion mobility, and
 * one z-periodic emitter cell (grid + electrostatics). Any emitter geometry can provide it. */
export interface CoronaSection {
  R: number;
  nPeriods: number;
  mobility?: number;
  build(): { g: AxiGrid; es: AxiElectrostatics };
}

/** Coaxial wire-in-tube electrostatic precipitator (the canonical tubular ESP): a corona wire of radius
 * `wireRadius` on the axis of a grounded tube of radius R; one period is `period` of uniform wire on `nz`
 * axial cells. */
export interface WireTubeParams {
  R: number; wireRadius: number; period: number; nPeriods: number; voltage: number;
  mobility?: number; relAirDensity?: number;
  nz?: number;          // axial cells per period (default 8)
  wireCells?: number;   // cells per wire radius at the wire surface (default 10)
  hCoarse?: number;     // default R / 50
  growth?: number;      // default 1.12
  onsetScale?: number;  // multiplies Peek's onset field
}

/** One z-periodic cell of the wire-in-tube section (stonelab.ehd_particles.WireTubeSection.build, Peek onset). */
export function wireTubeSection(p: WireTubeParams): CoronaSection {
  return {
    R: p.R, nPeriods: p.nPeriods, mobility: p.mobility,
    build() {
      const r0 = p.wireRadius, nz = p.nz ?? 8;
      const rf = gradedFaces(0, p.R, [r0], r0 / (p.wireCells ?? 10), p.hCoarse ?? p.R / 50, p.growth ?? 1.12);
      const zf = Float64Array.from({ length: nz + 1 }, (_, k) => (k === nz ? p.period : k * (p.period / nz)));   // as np.linspace
      const g = new AxiGrid(rf, zf, true);
      const es = new AxiElectrostatics(g, [{
        name: "wire", sdf: rodSdf(r0), potential: p.voltage, emits: true,
        onsetField: (p.onsetScale ?? 1) * peekOnsetField(r0, p.relAirDensity ?? 1),
      }]);
      return { g, es };
    },
  };
}


/** A rod on the axis of a grounded tube carrying radial spikes (needles, barbs) whose tips stand at
 * `tipRadiusFromAxis` with curvature `tipRadius`, one row every `period`; each row smeared azimuthally into a
 * fin with a fully rounded edge (stonelab.ehd_particles.SpikedRodSection: the ring emits far less than the
 * points it stands for, `onsetScale` is the caller's knob to give it the spikes' current). */
export interface SpikedRodParams {
  R: number; rodRadius: number; tipRadiusFromAxis: number; tipRadius: number; period: number; nPeriods: number;
  voltage: number; mobility?: number; relAirDensity?: number;
  edgeCells?: number;   // cells per tip radius at the fin edge (default 12)
  hCoarse?: number;     // default R / 25
  growth?: number;      // default 1.2
  onsetScale?: number;  // multiplies Peek's onset field
}

/** One z-periodic cell of the spiked-rod section (ehd_particles.SpikedRodSection.build, Peek onset). */
export function spikedRodSection(p: SpikedRodParams): CoronaSection {
  const a = p.tipRadius, rd = p.tipRadiusFromAxis, per = p.period;
  if (!(p.rodRadius >= 0 && p.rodRadius < rd - 2 * a && rd < p.R && 2 * a < per))
    throw new Error("spikedRodSection: need rodRadius < tipRadiusFromAxis - 2 tipRadius, tipRadiusFromAxis < R, 2 tipRadius < period");
  return {
    R: p.R, nPeriods: p.nPeriods, mobility: p.mobility,
    build() {
      const hf = a / (p.edgeCells ?? 12), hc = p.hCoarse ?? p.R / 25, gr = p.growth ?? 1.2;
      const rf = gradedFaces(0, p.R, [p.rodRadius, rd - a, rd + a], hf, hc, gr, [rd]);
      const zf = gradedFaces(0, per, [per / 2 - a, per / 2 + a], hf, hc, gr, [per / 2]);
      const g = new AxiGrid(rf, zf, true);
      const conds: Conductor[] = [{ name: "spike_row", sdf: discSdf(per / 2, rd, 2 * a), potential: p.voltage, emits: true,
        onsetField: (p.onsetScale ?? 1) * peekOnsetField(a, p.relAirDensity ?? 1) }];
      if (p.rodRadius > 0) conds.push({ name: "rod", sdf: rodSdf(p.rodRadius), potential: p.voltage, emits: false, onsetField: Infinity });
      return { g, es: new AxiElectrostatics(g, conds) };
    },
  };
}

export interface SectionResult {
  collectedFrac: Float64Array;   // per class, of the inlet number flow (to the wall)
  emitterFrac: Float64Array;     // per class, onto the discs (fouling)
  escapedFrac: Float64Array;     // per class, out the top
  currentPerPeriod: number[];    // A, wall current per period
  currentNoMist: number;         // A per period, the same corona without particles
  exitCharge: Float64Array;      // per class, mean charge of escaping drops
  wallFieldKVcm: number[];       // mean wall field per period
  periods: { current: number; toParticles: number; converged: boolean; wall: Float64Array }[];
  noMist: CoronaSolution;
  linear: ReturnType<typeof solveStats>;   // factorizations / reuses of the corona's linear solvers
}

export interface MarchOptions {
  qIn?: number[];
  nPerClass?: number;
  couplingIters?: number;
  relax?: number;
  seed?: number;
  parcels?: Parcels;
  /** called after every period (progress reporting) */
  onPeriod?: (p: number, info: { current: number; collected: number; converged: boolean }) => void;
}

/** Two-way coupled corona + droplets through every period of a section (ehd_particles.march_section). */
export async function marchSection(sec: CoronaSection, polarity: number, U: number, radii: number[], numberConc: number[],
                             o: MarchOptions = {}): Promise<SectionResult> {
  const nPerClass = o.nPerClass ?? 1500, couplingIters = o.couplingIters ?? 3, relax = o.relax ?? 0.6, seed = o.seed ?? 0;
  const mobility = sec.mobility ?? 2.1e-4;
  const rng = new Rng(seed);
  const { g, es } = sec.build();
  const flow = new PipeFlow(U, sec.R);
  const Q = U * Math.PI * sec.R ** 2;
  const nf = numberConc.map(c => c * Q);
  let parcels = o.parcels ?? uniformInlet(radii, nf, nPerClass, flow, rng, o.qIn);
  const gv = flowAroundEmitters(es, flow);
  const base = await solveCorona(es, mobility, polarity, { gasVelocity: gv });
  const k = radii.length;
  const wall = new Float64Array(k), emit = new Float64Array(k);
  const currents: number[] = [], fields: number[] = [], periods: SectionResult["periods"] = [];
  let prev = base, streamSeed = seed * 7919 + 1;
  for (let p = 0; p < sec.nPeriods; p++) {
    let rhoP: Float64Array = new Float64Array(g.n), kLoss: Float64Array = new Float64Array(g.n);
    let sol = prev;
    for (let it = 0; it < couplingIters; it++) {
      const res = trackPeriod(es, sol, parcels, flow, mobility, polarity, k, { gasVelocity: gv, seed: streamSeed++ });
      const kl = ionLossRate(res.ionCapture, sol.rhoIon);
      if (it) {
        rhoP = rhoP.map((x, c) => (1 - relax) * x + relax * res.rhoParticles[c]);
        kLoss = kLoss.map((x, c) => (1 - relax) * x + relax * kl[c]);
      } else { rhoP = res.rhoParticles; kLoss = kl; }
      sol = await solveCorona(es, mobility, polarity, { rhoParticles: rhoP, kLoss, gasVelocity: gv, initial: sol });
    }
    const res = trackPeriod(es, sol, parcels, flow, mobility, polarity, k, { gasVelocity: gv, seed: streamSeed++ });
    for (let c = 0; c < k; c++) { wall[c] += res.wallNumber[c]; emit[c] += res.emitterNumber[c]; }
    currents.push(sol.currentWall);
    let ew = 0; for (let j = 0; j < g.nz; j++) ew += sol.Er[(g.nr - 1) * g.nz + j];
    fields.push(ew / g.nz / 1e5);
    periods.push({ current: sol.currentWall, toParticles: sol.currentToParticles, converged: sol.converged, wall: res.wallNumber.slice() });
    let totW = 0, totN = 0; for (let c = 0; c < k; c++) { totW += wall[c]; totN += nf[c]; }
    o.onPeriod?.(p, { current: sol.currentWall, collected: totW / totN, converged: sol.converged });
    parcels = res.exiting;
    prev = sol;
    if (parcels.r.length === 0) break;
  }
  // Periods the drops never reach still run their corona: clean air, i.e. the
  // no-mist solution (same periodic cell). Without them the section's current
  // and power counted only the periods up to the last surviving parcel.
  let ew0 = 0; for (let j = 0; j < g.nz; j++) ew0 += base.Er[(g.nr - 1) * g.nz + j];
  for (let p = currents.length; p < sec.nPeriods; p++) {
    currents.push(base.currentWall);
    fields.push(ew0 / g.nz / 1e5);
    periods.push({ current: base.currentWall, toParticles: 0, converged: base.converged, wall: new Float64Array(k) });
  }
  const esc = new Float64Array(k), qsum = new Float64Array(k), qn = new Float64Array(k);
  for (let t = 0; t < parcels.r.length; t++) { esc[parcels.cls[t]] += parcels.w[t]; qsum[parcels.cls[t]] += parcels.q[t]; qn[parcels.cls[t]]++; }
  return {
    collectedFrac: wall.map((x, c) => x / nf[c]), emitterFrac: emit.map((x, c) => x / nf[c]), escapedFrac: esc.map((x, c) => x / nf[c]),
    currentPerPeriod: currents, currentNoMist: base.currentWall, exitCharge: qsum.map((x, c) => (qn[c] ? x / qn[c] : 0)),
    wallFieldKVcm: fields, periods, noMist: base, linear: solveStats(es),
  };
}
