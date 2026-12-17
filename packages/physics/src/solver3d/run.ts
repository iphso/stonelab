// Drives a Solver3D run to its end time and assembles its outputs (pure: no fs, so the browser
// and the Node runner share it). runner script: packages/physics/scripts/solver3d-run.ts.

import { readBuffers } from "webgpu-compute-kit";
import type { Solver3DConfig } from "./config.js";
import { MASK } from "./geometry.js";
import { initialScalars, initialVelocity } from "./init.js";
import { STAT_SLOTS, ZSTAT_SLOTS } from "./kernels.js";
import { encodeNpz, type NpzEntry } from "./output.js";
import { Solver3D, type Diagnostics } from "./solver.js";
import { E_CHARGE, fieldFromPotential } from "./chargedMist.js";

export const SOLVER3D_VERSION = "0.1.0";

export interface RunResult {
  config: Record<string, unknown>;
  outputs: Record<string, unknown>;
  fields: Uint8Array | null;
  /** The same fields as `fields`, unencoded (browser callers read these instead of parsing the npz). */
  arrays: Record<string, Float32Array | Uint32Array> | null;
}

export interface RunHooks {
  log?: (line: string) => void;
  now?: () => number;
  /** Polled at every diagnostic step; true stops the run there (status "stopped", fields still written). */
  abort?: () => boolean;
  /** Live view: called every `snapshotEvery` diagnostic steps (default 1) with the instantaneous velocity
   * (MAC, vec4 per cell) and, with EHD, the ion charge density (C/m^3 per cell). Read-only: the run's
   * numbers are the same with or without it. */
  snapshot?: (s: { t: number; step: number; tEnd: number; msPerStep: number; vel: Float32Array; rho: Float32Array | null }) => void | Promise<void>;
  snapshotEvery?: number;
}

const finite = (v: number) => (Number.isFinite(v) ? v : null);

export async function runSolver3D(device: GPUDevice, config: Solver3DConfig & { output?: { mac?: boolean } }, hooks: RunHooks = {}): Promise<RunResult> {
  const now = hooks.now ?? (() => performance.now());
  const log = hooks.log ?? (() => {});
  const tSetup0 = now();
  const solver = new Solver3D(device, config);
  const c = solver.config;
  const g = solver.geom;
  await solver.setState(initialVelocity(c, g, solver.mask), initialScalars(c, solver.n));
  const setupSeconds = (now() - tSetup0) / 1000;
  log(`grid ${g.nx}x${g.ny}x${g.nz} = ${(solver.n / 1e6).toFixed(2)} M cells (${(solver.fluidCells / 1e6).toFixed(2)} M fluid), ` +
    `${solver.hierarchy.length} MG levels, ${(solver.bytes / 2 ** 20).toFixed(0)} MiB, setup ${setupSeconds.toFixed(1)} s`);

  // A precursor (open z, inflow "precursor"): a periodic section of the same cross-section at constant
  // flow rate, spun up alone, then stepped with the main solver; its layer 0 is copied into the
  // inflow before every main step.
  let pre: Solver3D | null = null;
  if (c.inflow?.profile === "precursor") {
    const lp = c.inflow.precursorLength;
    let nzp = Math.max(4, Math.round(lp / g.hz));
    nzp += nzp % 2;
    pre = new Solver3D(device, {
      name: `${c.name}/precursor`,
      grid: { nx: g.nx, ny: g.ny, nz: nzp, h: g.h, hz: g.hz, periodicZ: true },
      geometry: { tube: c.geometry.tube },
      fluid: c.fluid,
      forcing: { bulk: c.inflow.bulk },
      sgs: c.sgs,
      wallModel: c.wallModel,
      thetaMin: c.thetaMin,
      init: { type: "turbulent", bulk: c.inflow.bulk, amplitude: 0.3, seed: c.init.seed + 7 },
      time: { tEnd: 1, cfl: c.time.cfl },
      poisson: c.poisson,
    });
    await pre.setState(initialVelocity(pre.config, pre.geom, pre.mask));
    const spin = (config as { inflow?: { precursorSpinup?: number } }).inflow?.precursorSpinup ?? 30 * c.geometry.tube.radius / c.inflow.bulk;
    let dp = await pre.diagnostics();
    pre.setDt(pre.stableDt(Math.max(dp.cflRate, 1e-12)));
    while (pre.t < spin) {
      pre.advance(Math.min(50, Math.ceil((spin - pre.t) / pre.dt)));
      dp = await pre.diagnostics();
      pre.setDt(pre.stableDt(Math.max(dp.cflRate, 1e-12)));
    }
    log(`precursor ${g.nx}x${g.ny}x${nzp} spun up to t=${pre.t.toPrecision(4)}: Ub=${dp.bulk.toPrecision(4)}`);
  }
  const advanceMain = (steps: number, sample: Set<number>) => {
    if (!pre) {
      solver.advance(steps, sample);
      return;
    }
    if (pre.dt !== solver.dt) pre.setDt(solver.dt);
    const enc = device.createCommandEncoder();
    for (let s = 0; s < steps; s++) {
      pre.encodeAdvance(enc, 1);
      solver.encodeInflowFrom(enc, pre.currentVelocity, 0);
      solver.encodeAdvance(enc, 1, sample.has(s) ? new Set([0]) : undefined);
    }
    device.queue.submit([enc.finish()]);
  };

  // Corona EHD: the cold zero-flow ion solve before the first step.
  const ionInit = await solver.initIons();
  if (ionInit) log(`ions: initial solve ${ionInit.converged ? "converged" : "NOT converged"} in ${ionInit.outer} outer (${(ionInit.ms / 1000).toFixed(1)} s), I = ${ionInit.collected.map((v) => v.toExponential(4)).join(" / ")} A`);
  const ionSeries: Record<string, number>[] = [];
  // With body emitters: the Coulomb force's power into the gas and its net components, every 5th ion row (a 2-buffer readback)
  const powerSeries: Record<string, number>[] = [];
  let ionRows = 0;
  const ionRow = async () => {
    const segs = await solver.ionState();
    if (!segs) return;
    const em = segs.filter((q) => q.emits && q.rhoS > 0);
    const I = segs.reduce((a, q) => a + q.emitted, 0), Ic = segs.reduce((a, q) => a + q.collected, 0);
    const Imax = Math.max(0, ...em.map((q) => q.emitted));
    const maxErr = Math.max(0, ...em.filter((q) => q.emitted > 1e-3 * Imax).map((q) => Math.abs(q.ratio - 1)));
    ionSeries.push({ t: solver.t, emitted: I, collected: Ic, maxErr });
    if (c.ehd?.bodyEmitters && ionRows++ % 5 === 0) {
      const pw = await solver.ehdPower();
      if (pw) powerSeries.push({ t: solver.t, P: pw.P, Fx: pw.F[0], Fy: pw.F[1], Fz: pw.F[2], IV: Ic * Math.abs(c.ehd.voltage) });
    }
  };
  await ionRow();
  const series: Diagnostics[] = [];
  const parcelSeries: Record<string, number>[] = [];
  const wallForceSeries: Record<string, number>[] = [];
  let windowStart: { t: number; fates: Record<string, number>[] | null; injected: number; mist: { outlet: number; outletByBin: number[]; wall: Float32Array } | null; fog: { outlet: number } | null; film: { drainKg: number; drainJ: number } | null } | null = null;
  let d = await solver.diagnostics();
  series.push(d);
  if (c.time.dt === null) solver.setDt(solver.stableDt(Math.max(d.cflRate, 1e-12)));
  const diagEvery = c.time.diagEvery;
  const per = Math.max(1, Math.min(c.time.stepsPerSubmit, diagEvery));
  const tRun0 = now();
  let stepsRun = 0;
  let stopped: string | null = null;
  let nextDiag = diagEvery;
  let snaps = 0;
  while (solver.t < c.time.tEnd - 1e-12 * c.time.tEnd) {
    const remaining = Math.ceil((c.time.tEnd - solver.t) / solver.dt - 1e-9);
    const steps = Math.max(1, Math.min(per, nextDiag - stepsRun, remaining));
    const sample = new Set<number>();
    for (let s = 0; s < steps; s++) {
      const step = solver.stepIndex + s + 1;
      const t = solver.t + (s + 1) * solver.dt;
      if (t >= c.time.statsStart && step % c.time.statsEvery === 0) sample.add(s);
    }
    advanceMain(steps, sample);
    stepsRun += steps;
    if (stepsRun >= nextDiag || solver.t >= c.time.tEnd - 1e-12 * c.time.tEnd) {
      nextDiag = stepsRun + diagEvery;
      d = await solver.diagnostics();
      series.push(d);
      if (solver.parcels?.cfg.single) {
        const st = await solver.parcels.readParcels();
        parcelSeries.push({ t: solver.t, x: st.pos[0]!, y: st.pos[1]!, z: st.pos[2]!, state: st.pos[3]!, vx: st.vel[0]!, vy: st.vel[1]!, vz: st.vel[2]! });
      }
      const wall = (now() - tRun0) / 1000;
      log(`step ${d.step} t=${d.t.toPrecision(5)} dt=${d.dt.toPrecision(3)} Ub=${d.bulk.toPrecision(5)} CFL=${(d.cflRate * d.dt).toFixed(2)} ` +
        `div=${d.maxDivergence.toExponential(1)} it=${d.poissonIterations} res=${d.poissonRelResidual.toExponential(1)} s=${d.bulkScalar.toPrecision(4)} ` +
        `${Number.isFinite(d.cfrForce) ? `f=${d.cfrForce.toPrecision(4)} ` : ""}[${(wall / stepsRun * 1000).toFixed(1)} ms/step]`);
      if (!windowStart && solver.t >= c.time.statsStart) {
        // The statistics window's start: the cumulative spray / mist / film totals, to report the window's rates.
        windowStart = {
          t: solver.t,
          fates: solver.parcels ? (await solver.parcels.readFates()).byClass : null,
          injected: solver.parcels?.injected ?? 0,
          mist: solver.mist ? await solver.mist.readFluxes() : null,
          fog: solver.fog ? await solver.fog.readFluxes() : null,
          film: solver.film ? await solver.film.read() : null,
        };
      }
      await ionRow();
      if (hooks.snapshot && ++snaps % Math.max(1, hooks.snapshotEvery ?? 1) === 0) {
        const rho = solver.ions?.rho;
        const [vel, q] = await readBuffers(device, [{ buffer: solver.currentVelocity, byteLength: 16 * solver.n }, ...(rho ? [{ buffer: rho, byteLength: 4 * solver.n }] : [])]);
        await hooks.snapshot({ t: solver.t, step: d.step, tEnd: c.time.tEnd, msPerStep: wall / stepsRun * 1000, vel: vel!, rho: q ?? null });
      }
      if (c.diagWallForce) {
        const F = await solver.wallForce(diagEvery);
        wallForceSeries.push({ t: solver.t, fx: F[0]!, fy: F[1]!, fz: F[2]! });
      }
      if (!Number.isFinite(d.bulk) || !Number.isFinite(d.cflRate)) {
        stopped = "diverged (non-finite)";
        break;
      }
      if (solver.samples > 0) await solver.flushStats();
      // Trim the encoded CG iterations to what the solves need (converged iterations are no-ops on
      // the GPU but still cost their dispatches); grow back when a solve hits the cap unconverged.
      const cap = c.poisson.maxIter;
      const used = d.poissonIterations;
      const opts = solver.poisson.options;
      if (used >= opts.maxIter && d.poissonRelResidual > c.poisson.tol) opts.maxIter = Math.min(cap, Math.max(4, 2 * opts.maxIter));
      else opts.maxIter = Math.min(cap, Math.max(2, Math.ceil(1.5 * used) + 2));
      if (c.time.dt === null) {
        const dt = solver.stableDt(Math.max(d.cflRate, 1e-12));
        // Adjust only on a >10% change (keeps the uniform writes rare); never above the CFL.
        if (dt < solver.dt || dt > 1.1 * solver.dt) solver.setDt(dt);
      }
      if (wall > c.time.wallLimit) {
        stopped = `wall limit ${c.time.wallLimit} s`;
        break;
      }
      if (hooks.abort?.()) {
        stopped = "aborted";
        break;
      }
    }
  }
  await device.queue.onSubmittedWorkDone();
  const runSeconds = (now() - tRun0) / 1000;

  const R = c.geometry.tube.radius;
  const lz = g.nz * g.hz;
  const last = series[series.length - 1]!;
  const msPerStep = (runSeconds * 1000) / Math.max(1, stepsRun);
  const outputs: Record<string, unknown> = {
    solver: "stonelab.solver3d",
    version: SOLVER3D_VERSION,
    status: stopped ?? "completed",
    cells: solver.n,
    fluidCells: solver.fluidCells,
    multigridLevels: solver.hierarchy.map((l) => l.dims),
    gpuBytes: solver.bytes,
    setupSeconds,
    runSeconds,
    steps: stepsRun,
    msPerStep,
    msPerStepPerMcell: msPerStep / (solver.n / 1e6),
    t: solver.t,
    dt: solver.dt,
    bulk: finite(last.bulk),
    bulkScalar: finite(last.bulkScalar),
    maxDivergence: finite(last.maxDivergence),
    poissonIterations: last.poissonIterations,
    statsSamples: solver.samples,
    // A flow-through: one axial period at the bulk velocity.
    flowThroughTime: last.bulk > 0 ? lz / last.bulk : null,
    gpuSecondsPerFlowThrough: last.bulk > 0 ? (lz / last.bulk / solver.dt) * msPerStep / 1000 : null,
    holdup: solver.parcels
      ? await (async () => {
          // the spray in flight at the end: its mass, and its weight per unit tube area (dp's spray part
          // for drops near their terminal speed), and the mass per layer
          const st = await solver.parcels!.readParcels();
          let kg = 0;
          const byLayer = new Float64Array(g.nz);
          for (let k = 0; k < solver.parcels!.capacity; k++) {
            if (st.pos[4 * k + 3] !== 1 || st.vel[4 * k + 3]! < 0) continue;
            const m = st.prop[4 * k + 3]! * 998 * (4 / 3) * Math.PI * st.prop[4 * k]! ** 3;
            kg += m;
            byLayer[Math.min(g.nz - 1, Math.max(0, Math.floor(st.pos[4 * k + 2]! / g.hz)))]! += m;
          }
          return { kg, weightPa: (kg * 9.81) / (Math.PI * c.geometry.tube.radius ** 2), byLayer: Array.from(byLayer) };
        })()
      : null,
    spray: solver.parcels
      ? {
          capacity: solver.parcels.capacity,
          sigma: solver.parcels.sigma,
          injectedKg: solver.parcels.injected,
          classes: solver.parcels.classes,
          fatesKg: (await solver.parcels.readFates()).byClass,
          // without a film: the wall catch per layer (kg, cumulative)
          wallByLayer: solver.film ? null : Array.from((await solver.parcels.readFates()).wall),
          parcel0: parcelSeries.length ? Object.fromEntries(Object.keys(parcelSeries[0]!).map((k) => [k, parcelSeries.map((p) => p[k])])) : null,
        }
      : null,
    ions: ionInit
      ? { init: { converged: ionInit.converged, outer: ionInit.outer, ms: ionInit.ms, emitted: ionInit.emitted, collected: ionInit.collected },
          series: Object.fromEntries(Object.keys(ionSeries[0]!).map((k) => [k, ionSeries.map((p) => p[k])])),
          power: powerSeries.length ? Object.fromEntries(Object.keys(powerSeries[0]!).map((k) => [k, powerSeries.map((p) => p[k])])) : null }
      : null,
    wallForce: wallForceSeries.length ? Object.fromEntries(Object.keys(wallForceSeries[0]!).map((k) => [k, wallForceSeries.map((p) => p[k])])) : null,
    window: windowStart
      ? await (async () => {
          const ws = windowStart!;
          const dt = solver.t - ws.t;
          const out: Record<string, unknown> = { t0: ws.t, duration: dt };
          if (solver.parcels && ws.fates) {
            const now = (await solver.parcels.readFates()).byClass;
            const keys = Object.keys(now[0] ?? {});
            out.sprayFatesKgS = Object.fromEntries(keys.map((k) => [k, now.reduce((s2, cl, i) => s2 + cl[k as keyof typeof cl]! - (ws.fates![i] as Record<string, number>)[k]!, 0) / dt]));
            out.sprayInKgS = (solver.parcels.injected - ws.injected) / dt;
          }
          if (solver.mist && ws.mist) {
            const now = await solver.mist.readFluxes();
            out.mistOutKgS = (now.outlet - ws.mist.outlet) / dt;
            out.mistWallKgS = (Array.from(now.wall).reduce((a, b) => a + b, 0) - Array.from(ws.mist.wall).reduce((a, b) => a + b, 0)) / dt;
          }
          if (solver.fog && ws.fog) out.fogOutKgS = ((await solver.fog.readFluxes()).outlet - ws.fog.outlet) / dt;
          if (solver.film && ws.film) {
            const now = await solver.film.read();
            out.filmDrainKgS = (now.drainKg - ws.film.drainKg) / dt;
            out.filmDrainW = (now.drainJ - ws.film.drainJ) / dt;
          }
          return out;
        })()
      : null,
    film: solver.film ? await (async () => { const f = await solver.film!.read(); return { drainKg: f.drainKg, drainJ: f.drainJ, ntheta: solver.film!.ntheta }; })() : null,
    mist: solver.mist
      ? { bins: solver.mist.bins, d0: solver.mist.d0, Nin: solver.mist.Nin, Min: solver.mist.Min, ...(await solver.mist.readFluxes()), wall: undefined,
          wallKg: Array.from((await solver.mist.readFluxes()).wall) }
      : null,
    fog: solver.fog ? { Nin: solver.fog.Nin, outletKg: (await solver.fog.readFluxes()).outlet } : null,
    series: Object.fromEntries((Object.keys(last) as (keyof Diagnostics)[]).map((k) => [k, series.map((s) => finite(s[k]))])),
  };

  let fields: Uint8Array | null = null;
  let arrays: Record<string, Float32Array | Uint32Array> | null = null;
  if (c.output.fields) {
    const st = await solver.readState();
    const stats = await solver.columnStats();
    const { nx, ny, nz } = g;
    const n = solver.n;
    const shape3 = [nz, ny, nx];
    const xc = Float32Array.from({ length: nx }, (_, i) => g.origin[0] + (i + 0.5) * g.h);
    const yc = Float32Array.from({ length: ny }, (_, j) => g.origin[1] + (j + 0.5) * g.h);
    const zc = Float32Array.from({ length: nz }, (_, k) => g.origin[2] + (k + 0.5) * g.hz);
    const centred = (a: number) => {
      const out = new Float32Array(n);
      for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const cidx = i + nx * (j + ny * k);
        const up = a === 0 ? ((i + 1) % nx) + nx * (j + ny * k) : a === 1 ? i + nx * (((j + 1) % ny) + ny * k) : i + nx * (j + ny * ((k + 1) % nz));
        out[cidx] = 0.5 * (st.vel[4 * cidx + a]! + st.vel[4 * up + a]!);
      }
      return out;
    };
    const comp = (src: Float32Array, a: number) => {
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) out[i] = src[4 * i + a]!;
      return out;
    };
    // Run-store convention (docs/runstore.md, the 3D case): coordinates under grid/<name>/, fields
    // under state/ (3D, (nz, ny, nx)) and stats/ (z- and time-averaged columns, (ny, nx)); every
    // field's grid and location goes into outputs.fieldManifest.
    const xf = Float32Array.from({ length: nx }, (_, i) => g.origin[0] + i * g.h);
    const yf = Float32Array.from({ length: ny }, (_, j) => g.origin[1] + j * g.h);
    const zf = Float32Array.from({ length: nz }, (_, k) => g.origin[2] + k * g.hz);
    const entries: Record<string, NpzEntry> = {
      "grid/cart/x": { data: xc, shape: [nx] },
      "grid/cart/y": { data: yc, shape: [ny] },
      "grid/cart/z": { data: zc, shape: [nz] },
      "grid/cart/xf": { data: xf, shape: [nx] },
      "grid/cart/yf": { data: yf, shape: [ny] },
      "grid/cart/zf": { data: zf, shape: [nz] },
      "grid/plane/x": { data: xc, shape: [nx] },
      "grid/plane/y": { data: yc, shape: [ny] },
    };
    const manifest: Record<string, { grid: string; loc: string }> = {};
    const put = (name: string, data: Float32Array | Uint32Array, loc: string) => {
      const plane = loc === "cell2d";
      entries[name] = { data, shape: plane ? [ny, nx] : shape3 };
      manifest[name] = { grid: plane ? "plane" : "cart", loc };
    };
    put("state/u", centred(0), "cell3d");
    put("state/v", centred(1), "cell3d");
    put("state/w", centred(2), "cell3d");
    put("state/nut", st.nut, "cell3d");
    put("state/phi", st.phi, "cell3d");
    put("state/mask", solver.mask, "cell3d");
    if (solver.ions) {
      const { phi, rho } = await solver.ions.readFields();
      put("state/ehd_phi", phi, "cell3d");
      put("state/ehd_rho", rho, "cell3d");
      if (c.ehd) {
        // the cut-aware cell field and the ion number density, the charged-mist tracker's input (chargedMist.ts)
        const V = Math.abs(c.ehd.voltage);
        const ef = fieldFromPotential(solver.ions.sys, phi, solver.ions.sys.electrodes.map((e) => e.potential * V), rho.map((r) => r / E_CHARGE));
        for (const [a, nm] of ["ehd_Ex", "ehd_Ey", "ehd_Ez", "ehd_n"].entries()) put(`state/${nm}`, comp(ef, a), "cell3d");
      }
    }
    // A scalar whose name collides with a velocity component (the humidity "w") is written as
    // state/scalar_<name> (it had overwritten the velocity's state/w).
    c.scalars.forEach((s, a) => put(["u", "v", "w"].includes(s.name) ? `state/scalar_${s.name}` : `state/${s.name}`, comp(st.scalars, a), "cell3d"));
    const means = await solver.readMeans();
    if (means) {
      for (const [a, nm] of ["u", "v", "w", "uu"].entries()) put(`mean/${nm}`, comp(means.vel, a), "cell3d");
      c.scalars.forEach((s, a) => put(`mean/scalar_${s.name}`, comp(means.scalars, a), "cell3d"));
      const mf = await solver.readMeanFlux();
      if (mf) {
        for (const [a, nm] of ["us0", "vs0", "ws0", "nut"].entries()) put(`mean/${nm}`, comp(mf.X, a), "cell3d");
        for (const [a, nm] of ["uu_", "vv_", "ww_", "s0s0"].entries()) put(`mean/${nm}`, comp(mf.R, a), "cell3d");
      }
    }
    if (solver.mist) {
      const [mb] = await readBuffers(device, [{ buffer: solver.mist.current, byteLength: 32 * n }]);
      for (let k = 0; k < solver.mist.bins; k++) {
        const N = new Float32Array(n), M = new Float32Array(n);
        for (let i = 0; i < n; i++) { N[i] = mb![8 * i + k]!; M[i] = mb![8 * i + 4 + k]!; }
        put(`state/mistN${k}`, N, "cell3d");
        put(`state/mistM${k}`, M, "cell3d");
      }
    }
    if (solver.fog) {
      const [fb] = await readBuffers(device, [{ buffer: solver.fog.current, byteLength: 32 * n, byteOffset: solver.fog.offset }]);
      for (const [k, nm] of ["fogN", "fogV", "fogKV", "fogNccn", "fogM"].entries()) {
        const a = new Float32Array(n);
        const off = k < 4 ? k : 4;
        for (let i = 0; i < n; i++) a[i] = fb![8 * i + off]!;
        put(`state/${nm}`, a, "cell3d");
      }
    }
    if (solver.film) {
      // the film's downward flow per layer (summed over the azimuth, kg/s) at the end: its z-derivative
      // is the wall's catch (deposition + condensation) per layer
      const fs = await solver.film.read();
      const nt = solver.film.ntheta;
      const G = new Float32Array(nz), T = new Float32Array(nz);
      for (let k = 0; k < nz; k++) {
        let gs = 0, gt = 0;
        for (let j = 0; j < nt; j++) { const b = j + nt * k; gs += fs.film[4 * b]!; gt += fs.film[4 * b]! * fs.film[4 * b + 1]!; }
        G[k] = gs;
        T[k] = gs > 0 ? gt / gs : 0;
      }
      entries["film/gamma"] = { data: G, shape: [nz] };
      entries["film/T"] = { data: T, shape: [nz] };
      manifest["film/gamma"] = { grid: "cart", loc: "z" };
      manifest["film/T"] = { grid: "cart", loc: "z" };
    }
    if (config.output?.mac) {
      put("state/u_face", comp(st.vel, 0), "xface");
      put("state/v_face", comp(st.vel, 1), "yface");
      put("state/w_face", comp(st.vel, 2), "zface");
    }
    if (solver.samples > 0) {
      for (const name of STAT_SLOTS) put(`stats/${name}`, Float32Array.from(stats[name]), "cell2d");
      const lz = await solver.layerStats();
      for (const name of ZSTAT_SLOTS) {
        if (name.startsWith("pad")) continue;
        entries[`stats/z/${name}`] = { data: Float32Array.from(lz[name]), shape: [nz] };
        manifest[`stats/z/${name}`] = { grid: "cart", loc: "z" };
      }
    }
    outputs.fieldManifest = manifest;
    fields = encodeNpz(entries);
    arrays = Object.fromEntries(Object.entries(entries).map(([k, e]) => [k, e.data as Float32Array | Uint32Array]));
  }

  solver.destroy();
  pre?.destroy();
  void MASK;
  const configOut = {
    ...c,
    time: { ...c.time, statsStart: finite(c.time.statsStart), wallLimit: finite(c.time.wallLimit) },
    solver: "stonelab.solver3d",
    version: SOLVER3D_VERSION,
    tubeRadius: R,
  };
  return { config: configOut as unknown as Record<string, unknown>, outputs, fields, arrays };
}
