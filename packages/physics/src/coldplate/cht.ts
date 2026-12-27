// Coupled steady conjugate heat transfer: flow (flow.ts) and energy (energy.ts) on one fin-aligned
// grid, with temperature-dependent coolant viscosity -- the one property whose variation matters at
// cold-plate temperature rises (water's viscosity halves between 15 and 50 C). Picard coupling:
// solve flow with mu(T), solve energy on that flow, update mu from T, repeat until the temperature
// field and pressure drop stop changing. Other properties are constant (the usual cold-plate model
// and the one Qu & Mudawar used).

import type { BoundaryPatch, Material, VolumeSource } from "./conduction.js";
import { assembleEnergy, auditEnergyBalance, solveEnergy, type EnergyAuditResult, type EnergyOperator } from "./energy.js";
import { FlowSolver, type FlowOptions, type FlowPatch, type FlowProblem } from "./flow.js";
import { GpuSimplec, type GpuSimplecOptions } from "./gpuSimplec.js";
import type { Grid3 } from "./grid.js";
import { GpuEnergy } from "./gpuEnergy.js";
import { SstModel, type SstOptions } from "./rans.js";
import { GpuSst } from "./gpuSst.js";
import { nearWallHeat, thermalWallConductivity } from "../turbulence/sst.js";

export interface Coolant {
  name: string;
  rho: number;
  cp: number;
  /** Thermal conductivity, W/(m K): constant, or a function of temperature (K). */
  k: number | ((T: number) => number);
  /** Dynamic viscosity, Pa s, as a function of temperature (K), or constant. */
  mu: number | ((T: number) => number);
}

/** Water thermal conductivity, W/(m K), T in K: quadratic fit to IAPWS 2011 over 0-100 C (within ~0.5%). */
export const waterConductivity = (T: number) => { const t = T - 273.15; return 0.5706 + 1.756e-3 * t - 6.46e-6 * t * t; };

/** Water viscosity, Vogel fit (Pa s, T in K): within ~1% of IAPWS over 0-100 C. */
export const waterViscosity = (T: number) => 2.414e-5 * 10 ** (247.8 / (T - 140));

export interface ChtProblem {
  grid: Grid3;
  /** Material index per cell; `fluidMaterial` marks coolant cells. */
  mat: Uint8Array;
  /** Solid materials (and the coolant's slot, whose k is taken from `coolant`). */
  materials: readonly Material[];
  fluidMaterial: number;
  coolant: Coolant;
  contacts?: readonly { a: number; b: number; R: number }[];
  flowBoundaries: readonly FlowPatch[];
  thermalBoundaries: readonly BoundaryPatch[];
  sources?: readonly VolumeSource[];
  Tin: number;
  /** Cut-cell walls (FlowProblem.wallDist): the flow's wall shear and the conduction's coolant/solid
   *  interface (ConductionProblem.wallDist) both sit at the true wall position. */
  wallDist?: Float32Array;
  /** Cut cells for the flow (geometry.ts cutCellApertures): its flow cells, face open fractions and
   *  cell fluid fractions. The flow then sees curved walls through partial areas (FlowProblem.apert);
   *  cells keep their material for conduction, and the energy equation advects with the same open
   *  face fluxes, so the balance still closes. */
  cut?: { fluid: Uint8Array; apert: [Float32Array, Float32Array, Float32Array]; vfrac: Float32Array };
  /** Periodic axes and streamwise-periodic driving (FlowProblem.periodic / drive): a periodic module of
   *  a plate (a unit cell of a pin array or a channel pitch). Conduction and energy wrap the same axes;
   *  the temperature rises by Q / (m cp) per period along the drive axis. */
  periodic?: readonly [boolean, boolean, boolean];
  drive?: { axis: 0 | 1 | 2; massFlow: number };
  /** Porous zones (FlowProblem.porous): Darcy-Forchheimer regions standing for fins, foams or pin
   *  arrays too fine to resolve; their cells must be flow cells (`cut.fluid` or the fluid material) and
   *  their material's k the effective conductivity. */
  porous?: FlowProblem["porous"];
}

export interface ChtOptions {
  flow?: FlowOptions;
  /** solveChtGpu: run the flow on the GPU (gpuSimplec.ts, f32 + one f64 projection); default true.
   *  `false` keeps the f64 CPU flow solver. */
  gpuFlow?: boolean | (GpuSimplecOptions & { tol?: number; maxOuter?: number });
  maxCoupling?: number;
  /** solveChtGpu: relative energy residual of the final coupling (default 1e-10; earlier couplings
   *  are solved only as far as the coupling change warrants). */
  energyTol?: number;
  /** Stop when the largest temperature change between couplings is below this, K (default 0.01). */
  tolT?: number;
  /** solveChtGpu with a URANS mean (`turbulence.sstAverage`): the same stop, K (default 0.5% of the
   *  largest temperature rise above the inlet; the running mean's sampling noise sets the floor). */
  tolTAverage?: number;
  /** solveChtGpu: k-omega SST (rans.ts). The flow alternates `sstEvery` SIMPLEC iterations with one
   *  SST update until nu_t settles (relative change < `sstTol`, default 1e-4), each coupling; the
   *  coolant conductivity gains rho cp nu_t / Pr_t (Kays' local Pr_t by default), except near walls
   *  on grids that do not resolve the conductive sublayer, where the thermal wall function
   *  (`thermalWallFunction`, "auto" with the momentum wall function) takes the wall face and the
   *  cells within y+ 60 from Kader's temperature law of the wall, capped at the model's own value (so
   *  laminar regions stay laminar). Without it a wall-function grid over-predicts water's wall heat
   *  transfer about 3x (sst_channel/run_heated.ts); applied on a resolved grid it caps
   *  non-equilibrium near-wall transport (impinging_jet: wall-jet Nu 16% low). With `sstDt` (s) the flow is time-stepped
   *  instead (`sstEvery` implicit steps per update, default 5) and the time-stepped state is kept,
   *  with one f64 projection, rather than a steady SIMPLEC finish, which can stall at the f32 floor
   *  and drift (Boutin rung 15). If the stepped flow never settles, `sstAverage` (default 100; 0 keeps
   *  the last snapshot) time-averages
   *  velocity, pressure and nu_t over that many further updates (URANS) and uses the mean; the mean
   *  keeps accumulating over later couplings, each of which continues the stepping from the last
   *  instantaneous state (20 updates to adapt to the new mu(T), then `sstAverage` more), so the
   *  answer converges as the averaging window grows (stop: `tolTAverage`).
   *  `gpuSst` (default true) runs the k-omega update on the GPU (gpuSst.ts) instead of the CPU
   *  SstModel.update; the two agree to ~1e-3 in nu_t. */
  turbulence?: boolean | (SstOptions & { sstEvery?: number; sstTol?: number; maxSst?: number; sstDt?: number; sstFlowTol?: number; sstAverage?: number; gpuSst?: boolean });
  /** solveChtGpu, laminar: when the steady flow solve does not converge (jets into headers above a
   *  port Re of ~1000 shed, and a steady state may not exist), step the flow in time instead --
   *  `warm` implicit steps of `dt`, then the mean velocity and pressure over `average` more steps,
   *  with one f64 projection -- and solve the energy on the mean. Later couplings go straight to
   *  stepping (`warm` / 4 steps, from the last instantaneous state) until the fluctuation falls below
   *  1e-3, then try the steady solve again. While it stays above, the mean keeps accumulating over the
   *  couplings that follow the first (whose mu is the inlet's), and the run stops when the rms
   *  temperature change is below `tolTAverage`: one window's mean differs from the next by several K
   *  at single points however many couplings are run. Default on ({ dt: 2e-3, warm: 200, average: 300 }); `false` keeps the stalled steady
   *  state. The result's `unsteady` says it happened and the last fluctuation: above ~1e-3 of max |u|
   *  the outputs are time-averages of an unsteady flow; below, time-stepping reached the steady state
   *  that SIMPLEC stalled short of. (Each coupling must step on from the instantaneous state: restarting
   *  from the mean damps the unsteadiness itself, and settled the demo Z plate on a steady state its flow
   *  does not keep.) */
  unsteadyAverage?: false | { dt?: number; warm?: number; average?: number };
  log?: (s: string) => void;
}

export interface ChtResult {
  flow: FlowSolver;
  energy: EnergyOperator;
  T: Float64Array;
  audit: EnergyAuditResult;
  couplings: number;
  /** Largest temperature change in the last coupling, K. */
  dT: number;
  /** The SST state when `turbulence` was on. */
  sst?: SstModel;
  /** Set when the laminar flow was time-averaged (see `unsteadyAverage`): steps averaged, and the
   *  largest deviation of the last snapshot from the mean, relative to the largest mean velocity. */
  unsteady?: { steps: number; fluctuation: number };
}

export function solveCht(p: ChtProblem, opts: ChtOptions = {}): ChtResult {
  const g = p.grid;
  const fluid = p.cut?.fluid ?? Uint8Array.from(p.mat, (m, c) => (m === p.fluidMaterial || p.porous?.zone[c] ? 1 : 0)); // porous cells flow too
  const muF = p.coolant.mu;
  const mu = new Float64Array(g.n).fill(typeof muF === "number" ? muF : muF(p.Tin));
  const flow = new FlowSolver({ grid: g, fluid, rho: p.coolant.rho, mu, boundaries: p.flowBoundaries, wallDist: p.wallDist, apert: p.cut?.apert, vfrac: p.cut?.vfrac, periodic: p.periodic, drive: p.drive, porous: p.porous });
  const kF = p.coolant.k;
  const materials = p.materials.map((m, i) => (i === p.fluidMaterial ? { ...m, k: typeof kF === "number" ? kF : kF(p.Tin) } : m));
  const kCell = typeof kF === "number" ? undefined : new Float64Array(g.n).fill(NaN);
  let T: Float64Array = new Float64Array(g.n).fill(p.Tin);
  let energy!: EnergyOperator;
  let dT = Infinity;
  let it = 0;
  const variable = typeof muF !== "number" || typeof p.coolant.k !== "number";
  const maxC = variable ? opts.maxCoupling ?? 12 : 1;
  for (; it < maxC; it++) {
    const t0 = performance.now();
    const fr = flow.solve({ tol: 1e-8, maxOuter: 4000, ...opts.flow });
    const t1 = performance.now();
    energy = assembleEnergy({
      conduction: { grid: g, mat: p.mat, materials, contacts: p.contacts, boundaries: p.thermalBoundaries, sources: p.sources, kCell, wallDist: p.wallDist },
      flow, cp: p.coolant.cp, Tin: p.Tin,
    });
    const t2 = performance.now();
    const er = solveEnergy(energy, { scheme: "vanleer", initial: it > 0 ? T : undefined });
    dT = 0;
    for (let c = 0; c < g.n; c++) dT = Math.max(dT, Math.abs(er.T[c]! - T[c]!));
    T = er.T;
    opts.log?.(`coupling ${it}: flow outer ${fr!.outer} (conv ${fr!.converged}), energy DC ${er.outer}, max dT ${dT.toExponential(2)} K; ${((t1 - t0) / 1e3).toFixed(1)} + ${((t2 - t1) / 1e3).toFixed(1)} + ${((performance.now() - t2) / 1e3).toFixed(1)} s (flow, assembly, energy)`);
    if (!variable || dT < (opts.tolT ?? 1e-2)) {
      it++;
      break;
    }
    if (typeof muF !== "number") for (let c = 0; c < g.n; c++) if (fluid[c]) mu[c] = muF(T[c]!);
    if (kCell && typeof kF !== "number") for (let c = 0; c < g.n; c++) if (fluid[c] && !p.porous?.zone[c]) kCell[c] = kF(T[c]!);
  }
  return { flow, energy, T, audit: auditEnergyBalance(energy, T), couplings: it, dT };
}

/** As solveCht on the GPU: flow by GPU SIMPLEC (unless `gpuFlow: false`), energy linear algebra by
 *  gpuEnergy.ts (f64-refined). The flow is warm-started across couplings; mu(T) is re-uploaded. */
export async function solveChtGpu(device: GPUDevice, p: ChtProblem, opts: ChtOptions = {}): Promise<ChtResult> {
  const g = p.grid;
  const fluid = p.cut?.fluid ?? Uint8Array.from(p.mat, (m, c) => (m === p.fluidMaterial || p.porous?.zone[c] ? 1 : 0)); // porous cells flow too
  const muF = p.coolant.mu;
  const mu = new Float64Array(g.n).fill(typeof muF === "number" ? muF : muF(p.Tin));
  const flow = new FlowSolver({ grid: g, fluid, rho: p.coolant.rho, mu, boundaries: p.flowBoundaries, wallDist: p.wallDist, apert: p.cut?.apert, vfrac: p.cut?.vfrac, periodic: p.periodic, drive: p.drive, porous: p.porous });
  const kF = p.coolant.k;
  const materials = p.materials.map((m, i) => (i === p.fluidMaterial ? { ...m, k: typeof kF === "number" ? kF : kF(p.Tin) } : m));
  const kCell = typeof kF === "number" ? undefined : new Float64Array(g.n).fill(NaN);
  let T: Float64Array = new Float64Array(g.n).fill(p.Tin);
  let energy!: EnergyOperator;
  let dT = Infinity;
  let it = 0;
  const variable = typeof muF !== "number" || typeof p.coolant.k !== "number";
  const maxC = variable ? opts.maxCoupling ?? 12 : 1;
  const gpuOpts = opts.gpuFlow === undefined || opts.gpuFlow === true ? {} : opts.gpuFlow;
  const tight = opts.energyTol ?? 1e-10;
  const gs = gpuOpts ? new GpuSimplec(device, flow, { ...gpuOpts, ...(opts.flow?.alphaU ? { alphaU: opts.flow.alphaU } : {}), ...(opts.flow?.scheme ? { scheme: opts.flow.scheme } : {}) }) : null;
  const tOpts = opts.turbulence === true ? {} : opts.turbulence || null;
  if (tOpts && !gs) throw new Error("solveChtGpu: turbulence needs the GPU flow solver");
  const sst = tOpts ? new SstModel(flow, tOpts) : null;
  // Time-stepped SST: k and omega start at the model's relaxation (0.7) and go to 0.95 once the
  // start-up transient is over (flow change < 1e-3 of max |u| per step), unless `relax` was given.
  // The turbulent step (bfs_driver) settles its outputs in ~1400 updates this way instead of > 3000;
  // 0.95 from the first update diverges there on the finer grid.
  const relaxLate = tOpts && tOpts.sstDt && tOpts.relax === undefined ? 0.95 : null;
  if (sst) sst.applyNearWall(); // mu_eff from the initial (inflow) eddy viscosity into flow.mu
  if (sst && gs) gs.setMu(flow.mu);
  let gsst = sst && gs && tOpts!.gpuSst !== false ? await GpuSst.create(device, gs, sst) : null;
  // Turbulent conductivity needs a per-cell k even for a constant-k coolant.
  const kTurb = sst ? kCell ?? new Float64Array(g.n).fill(NaN) : kCell;
  const kLam = (T: number) => (typeof kF === "number" ? kF : kF(T));
  const kWall = sst && (tOpts!.thermalWallFunction ?? sst.wallFn) ? new Float64Array(g.n).fill(NaN) : undefined;
  const twfAuto = tOpts ? (tOpts.thermalWallFunction ?? "auto") === "auto" : false;
  let sstUpdates = 0, averaged = false;
  // URANS with a running mean across couplings (sstAverage): the instantaneous state each coupling
  // continues from, and the sums of velocity, pressure and nu_t since the last reset.
  let inst: { vel: Float64Array[]; p: Float64Array } | null = null;
  let acc: { vel: Float64Array[]; p: Float64Array; nut: Float64Array; n: number } | null = null;
  let unsteady: ChtResult["unsteady"], stepping = false;
  // The laminar running mean: sums since the last restart, the first window's fluctuation, and the state to step on from.
  let lam: { vel: Float64Array[]; p: Float64Array; n: number; fluct: number } | null = null;
  let lamInst: { vel: Float64Array[]; p: Float64Array } | null = null;
  const ua = opts.unsteadyAverage === false ? null : { dt: 2e-3, warm: 200, average: 300, ...(opts.unsteadyAverage ?? {}) };
  for (; it < maxC; it++) {
    const t0 = performance.now();
    if (gs && it > 0) gs.setMu(mu);
    if (gsst && it > 0) gsst.uploadMuLam();
    if (sst && gs) {
      // Segregated RANS: a few SIMPLEC iterations on the current mu_eff, then one k-omega update.
      const dtS = tOpts!.sstDt ?? 0, nAvgOpt = dtS ? tOpts!.sstAverage ?? 100 : 0;
      // Averaged runs: the flow never settles, so the spin-up is bounded (600 updates, then 20 per
      // later coupling, which continues from the previous instantaneous state).
      const every = tOpts!.sstEvery ?? (dtS ? 5 : 20), maxS = tOpts!.maxSst ?? (nAvgOpt > 0 ? (inst ? 20 : 600) : it === 0 ? 3000 : 600);
      let su: { dNut: number; nutMax: number } = { dNut: Infinity, nutMax: 0 };
      if (dtS) gs.setDt(dtS);
      if (inst) {
        flow.vel.forEach((v, a) => v.set(inst!.vel[a]!));
        flow.p.set(inst.p);
        gs.upload();
      }
      // nu_t can change little per update while the flow is still far from settled (short time steps,
      // or a few SIMPLEC iterations), so the velocity must also have stopped changing: max |du| /
      // max |u| per step or iteration below `sstFlowTol` (default 1e-5).
      let du = Infinity, settled = false;
      const prev = flow.vel.map((v) => Float64Array.from(v));
      // Steady spin-up backoff. Each solve() below is a short chunk that, on divergence, restarts only
      // from its own start; in a start-up transient that start can already be on the diverging path
      // (Forrest 2014 rung, Re 27-48k: NaN at alpha_U 0.8 after 4-7 updates, every chunk's own backoff
      // down to 0.2 failing; the same case from alpha_U 0.6 converges, to the same Nu). So keep the
      // state at the start of the spin-up and, when a chunk ends non-finite, go back to it -- flow,
      // k, omega and nu_t -- at 0.7x the momentum relaxation (down to 0.2).
      const spin = !dtS ? { vel: flow.vel.map((v) => Float64Array.from(v)), p: Float64Array.from(flow.p), d: flow.dcoef.map((d) => Float64Array.from(d)), k: Float64Array.from(sst.k), omega: Float64Array.from(sst.omega), nut: Float64Array.from(sst.nut), mu: Float64Array.from(flow.mu), muWall: Float64Array.from(flow.muWall), alphaU: gs.alphaU } : null;
      for (let s = 0; s < maxS; s++) {
        if (dtS) for (let k = 0; k < every; k++) await gs.step({ tol: 1e-5, maxOuter: 30 });
        else {
          const fr = await gs.solve({ tol: 1e-9, maxOuter: every, stall: 1e9, project: false });
          const last = fr.history[fr.history.length - 1];
          if (spin && last && !(Number.isFinite(last[0]) && Number.isFinite(last[1])) && spin.alphaU > 0.2) {
            spin.alphaU = Math.max(0.2, 0.7 * spin.alphaU);
            opts.log?.(`  SST update ${sstUpdates}: flow diverged; spin-up restarts at alpha_U ${spin.alphaU.toFixed(2)}`);
            flow.vel.forEach((v, a) => { v.set(spin.vel[a]!); prev[a]!.set(spin.vel[a]!); });
            flow.p.set(spin.p);
            flow.dcoef.forEach((d, a) => d.set(spin.d[a]!));
            sst.k.set(spin.k); sst.omega.set(spin.omega); sst.nut.set(spin.nut);
            flow.muWall.set(spin.muWall);
            gs.setMu(spin.mu);
            gs.restart(spin.alphaU);
            // A fresh GPU SST: its k and omega multigrid coarse levels were built from the diverged
            // coefficients (refreshed only every few updates), and would poison the restart.
            if (gsst) { gsst.destroy(); gsst = await GpuSst.create(device, gs, sst); }
            s = -1;
            du = Infinity;
            continue;
          }
        }
        if (gsst) {
          // GPU: the update also measures the flow change since the previous one.
          const r = await gsst.update();
          su = r;
          du = r.du / every;
          if (relaxLate && du < 1e-3) sst.relax = relaxLate;
        } else {
          await gs.download();
          let dm = 0, vm = 0;
          flow.vel.forEach((v, a) => { for (let f = 0; f < v.length; f++) { dm = Math.max(dm, Math.abs(v[f]! - prev[a]![f]!)); vm = Math.max(vm, Math.abs(v[f]!)); } });
          du = dm / Math.max(vm, 1e-30) / every;
          if (relaxLate && du < 1e-3) sst.relax = relaxLate;
          flow.vel.forEach((v, a) => prev[a]!.set(v));
          su = sst.update();
          gs.setMu(mu);
        }
        sstUpdates++;
        if (sstUpdates % 50 === 0) opts.log?.(`  SST update ${sstUpdates}: nu_t max ${su.nutMax.toExponential(2)} m2/s, change ${su.dNut.toExponential(1)}, flow change/step ${du.toExponential(1)} (${((performance.now() - t0) / 1e3).toFixed(0)} s)`);
        if (su.dNut < (tOpts!.sstTol ?? 1e-4) && du < (tOpts!.sstFlowTol ?? 1e-5)) { settled = true; break; }
      }
      if (gsst) await gsst.download();
      const nAvg = !settled ? nAvgOpt : 0;
      if (nAvg > 0) {
        // URANS: the flow does not settle (e.g. header jets at high flow); average velocity, pressure
        // and nu_t over nAvg more updates and use the mean state for the energy equation. The mean
        // runs on across couplings (after the first, whose mu(T) is the inlet's), so the Picard iteration on mu(T) and the sampling of the
        // time average converge together instead of each coupling re-drawing a short, noisy window.
        if (!acc || it === 1) acc = { vel: flow.vel.map((v) => new Float64Array(v.length)), p: new Float64Array(flow.p.length), nut: new Float64Array(g.n), n: 0 };
        let fluct = 0;
        for (let m = 0; m < nAvg; m++) {
          for (let k = 0; k < every; k++) await gs.step({ tol: 1e-5, maxOuter: 30 });
          await gs.download();
          flow.vel.forEach((v, a) => { const sv = acc!.vel[a]!; for (let f = 0; f < v.length; f++) sv[f] += v[f]!; });
          for (let c = 0; c < flow.p.length; c++) acc.p[c] += flow.p[c]!;
          if (gsst) {
            su = await gsst.update();
            await gsst.download();
          } else {
            su = sst.update();
            gs.setMu(mu);
          }
          for (let c = 0; c < g.n; c++) acc.nut[c] += sst.nut[c]!;
          acc.n++;
          sstUpdates++;
        }
        inst = { vel: flow.vel.map((v) => Float64Array.from(v)), p: Float64Array.from(flow.p) };
        let vm = 0;
        const N = acc.n;
        flow.vel.forEach((v, a) => { for (let f = 0; f < v.length; f++) { const mean = acc!.vel[a]![f]! / N; fluct = Math.max(fluct, Math.abs(v[f]! - mean)); vm = Math.max(vm, Math.abs(mean)); v[f] = mean; } });
        for (let c = 0; c < flow.p.length; c++) flow.p[c] = acc.p[c]! / N;
        for (let c = 0; c < g.n; c++) sst.nut[c] = acc.nut[c]! / N;
        sst.applyNearWall(); // mu_eff from the averaged nu_t (and the near-wall layer) into flow.mu
        gs.setMu(mu);
        gs.upload();
        unsteady = { steps: N * every, fluctuation: fluct / Math.max(vm, 1e-30) };
        opts.log?.(`coupling ${it}: URANS mean over ${N} updates (${(N * every * dtS).toFixed(3)} s) of which ${nAvg} this coupling; last snapshot differs from the mean by up to ${unsteady.fluctuation.toExponential(1)} of max |u|`);
      }
      averaged = nAvg > 0;
      opts.log?.(`coupling ${it}: ${sstUpdates} SST updates so far, nu_t max ${su.nutMax.toExponential(2)} m2/s, change ${su.dNut.toExponential(1)}, flow change/step ${du.toExponential(1)}`);
    }
    const timeStepped = !!(sst && tOpts!.sstDt) && !averaged;
    // Time-stepped: try the steady finish; keep it only if it converges, else restore the stepped state.
    const saved = timeStepped ? { vel: flow.vel.map((v) => Float64Array.from(v)), p: Float64Array.from(flow.p) } : null;
    if (timeStepped || averaged) gs!.setDt(0);
    let fr = averaged
      ? await gs!.solve({ maxOuter: 0 })
      : gs && !stepping
      ? await gs.solve({ tol: gpuOpts ? gpuOpts.tol ?? 1e-6 : 1e-6, maxOuter: (gpuOpts && gpuOpts.maxOuter) || 6000 })
      : gs
      ? null
      : flow.solve({ tol: 1e-8, maxOuter: 4000, ...opts.flow });
    if (gs && !sst && ua && (stepping || !fr!.converged)) {
      // Laminar, no steady convergence: time-step and average (see ChtOptions.unsteadyAverage).
      if (!stepping) opts.log?.(`coupling ${it}: steady flow did not converge (${fr!.outer} outer); time-averaging instead`);
      gs.setDt(ua.dt);
      const warm = stepping ? Math.ceil(ua.warm / 4) : ua.warm;
      if (stepping && lamInst) {
        flow.vel.forEach((v, a) => v.set(lamInst!.vel[a]!));
        flow.p.set(lamInst.p);
        gs.upload();
      }
      for (let s = 0; s < warm; s++) await gs.step({ tol: 1e-5, maxOuter: 30 });
      const sv = flow.vel.map((v) => new Float64Array(v.length)), sp = new Float64Array(flow.p.length);
      for (let m = 0; m < ua.average; m++) {
        await gs.step({ tol: 1e-5, maxOuter: 30 });
        await gs.download();
        flow.vel.forEach((v, a) => { for (let f = 0; f < v.length; f++) sv[a]![f] += v[f]!; });
        for (let c = 0; c < sp.length; c++) sp[c] += flow.p[c]!;
      }
      let vm = 0, fluct = 0;
      flow.vel.forEach((v, a) => { for (let f = 0; f < v.length; f++) { const mean = sv[a]![f]! / ua.average; fluct = Math.max(fluct, Math.abs(v[f]! - mean)); vm = Math.max(vm, Math.abs(mean)); } });
      fluct /= Math.max(vm, 1e-30);
      lamInst = { vel: flow.vel.map((v) => Float64Array.from(v)), p: Float64Array.from(flow.p) };
      // Add this window to the running mean. Restart it instead after the first coupling, when the flow
      // has settled, and while a transient is dying away (a window under half as unsteady as the first).
      if (lam && it > 1 && fluct > 1e-3 && fluct > 0.5 * lam.fluct) {
        for (let a = 0; a < 3; a++) for (let f = 0; f < sv[a]!.length; f++) lam.vel[a]![f] += sv[a]![f]!;
        for (let c = 0; c < sp.length; c++) lam.p[c] += sp[c]!;
        lam.n += ua.average;
      } else lam = { vel: sv, p: sp, n: ua.average, fluct };
      flow.vel.forEach((v, a) => { for (let f = 0; f < v.length; f++) v[f] = lam!.vel[a]![f]! / lam!.n; });
      for (let c = 0; c < sp.length; c++) flow.p[c] = lam.p[c]! / lam.n;
      gs.setDt(0);
      gs.upload();
      fr = await gs.solve({ maxOuter: 0 });
      unsteady = { steps: lam.n, fluctuation: fluct };
      // Settled (the stall was SIMPLEC's, not the flow's): later couplings try the steady solve again
      // from this state; it usually converges from here. Still fluctuating: keep stepping.
      stepping = unsteady.fluctuation > 1e-3;
      opts.log?.(`coupling ${it}: averaged ${ua.average} steps of ${ua.dt} s after ${warm}, ${lam.n} in the mean; last snapshot differs from the mean by up to ${unsteady.fluctuation.toExponential(1)} of max |u|`);
    }
    if (saved && !fr!.converged) {
      flow.vel.forEach((v, a) => v.set(saved.vel[a]!));
      flow.p.set(saved.p);
      gs!.upload();
      fr = await gs!.solve({ maxOuter: 0 });
      opts.log?.(`coupling ${it}: steady finish did not converge; kept the time-stepped state`);
    }
    if (sst) {
      const prt = tOpts!.prt ?? "kays", rcp = flow.prob.rho * p.coolant.cp;
      for (let c = 0; c < g.n; c++) {
        if (!fluid[c] || p.porous?.zone[c]) continue; // porous cells keep their effective k
        const kl = kLam(T[c]!), nt = sst.nut[c]!;
        // Kays (1994): Pr_t = 0.85 + 0.7 / Pe_t, Pe_t = (nu_t / nu) Pr; nu_t / Pr_t written to stay finite as nu_t -> 0.
        const at = prt === "kays" ? (nt * nt * rcp) / (0.85 * nt * rcp + 0.7 * kl) : nt / prt;
        kTurb![c] = kl + rcp * at;
      }
      if (kWall) {
        // Thermal wall function: the wall face of each wall cell by Kader's law (kWall), and the
        // coolant conductivity of every cell within y+ ~ 60 of a wall from the law's slope.
        const us = sst.wallHeatVelocity();
        for (let c = 0; c < g.n; c++) {
          if (!fluid[c]) continue;
          const nu = sst.muLam[c]! / flow.prob.rho, kl = kLam(T[c]!), w = sst.wallCell[c]!;
          // Both may only lower the model's own k + rho cp nu_t / Pr_t: the wall laws assume a
          // turbulent wall layer, and where SST has no nu_t (laminar headers and channels) the
          // coolant must conduct as laminar (the 0.3 L/min SST plate: R 116 instead of 140 without
          // this cap).
          // "auto": the wall law only where the wall cell sits above the conductive sublayer (centre y+ 2 -> 5).
          const fRes = (cw: number) => (twfAuto ? Math.min(1, Math.max(0, ((us[cw]! * sst.yw[cw]!) / (sst.muLam[cw]! / flow.prob.rho) - 2) / 3)) : 1);
          if (us[c]! >= 0) { const f = fRes(c); kWall[c] = f * Math.min(thermalWallConductivity(kl, rcp, us[c]!, nu, sst.yw[c]!), kTurb![c]!) + (1 - f) * kTurb![c]!; }
          if (w < 0 || !(us[w]! >= 0)) continue;
          const nw = nearWallHeat(kl, rcp, us[w]!, nu, sst.y[c]!, sst.hNormal[c]!, sst.yw[c]! > 0);
          const wt = nw.weight * fRes(w);
          if (wt > 0) kTurb![c] = wt * Math.min(nw.k, kTurb![c]!) + (1 - wt) * kTurb![c]!;
        }
      }
    }
    const t1 = performance.now();
    energy = assembleEnergy({
      conduction: { grid: g, mat: p.mat, materials, contacts: p.contacts, boundaries: p.thermalBoundaries, sources: p.sources, kCell: kTurb, kWall, wallDist: p.wallDist },
      flow, cp: p.coolant.cp, Tin: p.Tin,
    });
    const t2 = performance.now();
    const ge = new GpuEnergy(device, energy);
    const t3 = performance.now();
    // Inexact Picard: while mu(T), k(T) are still moving, solve energy only as far as the coupling
    // needs (a relative residual r gives a temperature error of roughly 20 r times the rise, measured
    // on the Qu & Mudawar cell); the last coupling is re-solved to `energyTol` for the f64 audit.
    let range = 0;
    for (let c = 0; c < g.n; c++) range = Math.max(range, T[c]! - p.Tin);
    const loose = variable ? Math.min(1e-5, Math.max(tight, (0.1 * dT) / (20 * Math.max(range, 1e-3)))) : tight;
    let er = await ge.solve({ scheme: "vanleer", initial: it > 0 ? T : undefined, tol: loose, changeTol: loose < tight * 1.01 ? undefined : 1 });
    dT = 0;
    let dT2 = 0;
    for (let c = 0; c < g.n; c++) { const d = Math.abs(er.T[c]! - T[c]!); dT = Math.max(dT, d); dT2 += d * d; }
    const dTrms = Math.sqrt(dT2 / g.n);
    // A time average changes between couplings by its sampling noise as well as by mu(T). The noise
    // falls only as the running mean grows, and at single points in the wakes it stays several K, so
    // averaged runs stop when the rms change is below `tolTAverage` (default 0.5% of the temperature
    // rise), once the mean spans at least two couplings.
    const meanDone = (averaged ? it > 1 && acc !== null : !sst && stepping && lam !== null && lam.n > (ua ? ua.average : 0)) && dTrms < Math.max(opts.tolT ?? 1e-2, opts.tolTAverage ?? 5e-3 * range);
    const done = !variable || dT < (opts.tolT ?? 1e-2) || meanDone || it === maxC - 1;
    let passes = er.outer, ms = er.ms, gms = er.gpuMs;
    if (done && er.residual > tight) {
      er = await ge.solve({ scheme: "vanleer", initial: er.T, tol: tight });
      passes += er.outer; ms += er.ms; gms += er.gpuMs;
    }
    T = er.T;
    opts.log?.(`coupling ${it}: flow outer ${fr!.outer} (conv ${fr!.converged}), energy tol ${loose.toExponential(0)}: ${passes} passes, max dT ${dT.toExponential(2)} K, rms ${dTrms.toExponential(1)}; flow ${((t1 - t0) / 1e3).toFixed(1)} s (projection ${flow.lastProjection ? `${flow.lastProjection.iterations} its ${(flow.lastProjection.ms / 1e3).toFixed(1)} s, mass ${flow.lastProjection.mass.toExponential(0)}` : "-"}), assembly ${((t2 - t1) / 1e3).toFixed(1)}, energy setup ${((t3 - t2) / 1e3).toFixed(1)} + passes ${(ms / 1e3).toFixed(1)} (GPU ${(gms / 1e3).toFixed(1)})`);
    if (done) {
      it++;
      break;
    }
    // mu(T) and k(T); with SST the laminar part moves and mu_eff = mu_lam + rho nu_t.
    if (typeof muF !== "number") for (let c = 0; c < g.n; c++) if (fluid[c]) {
      if (sst) { sst.muLam[c] = muF(T[c]!); mu[c] = sst.muLam[c]! + flow.prob.rho * sst.nutMom[c]!; } else mu[c] = muF(T[c]!);
    }
    if (kCell && typeof kF !== "number" && !sst) for (let c = 0; c < g.n; c++) if (fluid[c] && !p.porous?.zone[c]) kCell[c] = kF(T[c]!);
  }
  return { flow, energy, T, audit: auditEnergyBalance(energy, T), couplings: it, dT, sst: sst ?? undefined, unsteady };
}

/** Trilinear interpolation of a cell-centred field (clamped to the outer cell centres). */
export function sampleCells(g: Grid3, f: Float64Array, x: number, y: number, z: number): number {
  const loc = (c: Float64Array, v: number): [number, number] => {
    if (v <= c[0]!) return [0, 0];
    if (v >= c[c.length - 1]!) return [c.length - 2 < 0 ? 0 : c.length - 2, 1];
    let i = 0;
    while (c[i + 1]! < v) i++;
    return [i, (v - c[i]!) / (c[i + 1]! - c[i]!)];
  };
  const [i, a] = g.nx > 1 ? loc(g.xc, x) : [0, 0];
  const [j, b] = g.ny > 1 ? loc(g.yc, y) : [0, 0];
  const [k, c] = g.nz > 1 ? loc(g.zc, z) : [0, 0];
  const at = (di: number, dj: number, dk: number) => f[g.idx(Math.min(i + di, g.nx - 1), Math.min(j + dj, g.ny - 1), Math.min(k + dk, g.nz - 1))]!;
  let s = 0;
  for (const [di, wa] of [[0, 1 - a], [1, a]] as const)
    for (const [dj, wb] of [[0, 1 - b], [1, b]] as const)
      for (const [dk, wc] of [[0, 1 - c], [1, c]] as const) if (wa * wb * wc !== 0) s += wa * wb * wc * at(di, dj, dk);
  return s;
}
