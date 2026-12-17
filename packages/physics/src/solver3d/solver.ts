// Solver3D: the incompressible 3D gas core (see kernels.ts for the method). Owns its buffers,
// encodes whole RK3 steps into compute passes, and reads back diagnostics and statistics. The
// same class runs in the browser and in Node (Dawn); runner.ts drives it from a JSON config.

import { createStorageBuffer, defineKernel, GpuReduction, readBuffers, type BoundReduction, type BoundSpecKernel } from "webgpu-compute-kit";
import { MAX_SCALARS, resolveConfig, type ResolvedConfig, type Solver3DConfig } from "./config.js";
import { buildHierarchy, buildMask, gridGeom, makeSdf, MASK, sdfWgsl, type GridGeom, type PoissonLevel } from "./geometry.js";
import { CFR_SPEC, divergenceSpec, mean3dSpec, meanFluxSpec, FLOW_PARAMS, momentumSpec, projectSpec, scalarSpec, statsSpec, STAT_SLOTS, waleSpec, zStatsSpec, ZSTAT_SLOTS, type FlowParamValues } from "./kernels.js";
import { PeriodicPoisson, SC } from "./poisson.js";
import { ParcelSystem } from "./parcels.js";
import { MistField } from "./mist.js";
import { WallFilm } from "./film.js";
import { buildElectrostatics, discElectrode, rodElectrode, tubeElectrode } from "./electrostatics.js";
import { discEdgeEmitter, IonCorona, type IonSolveResult, type SegmentState } from "./ions.js";
import { bodyKind, buildBodies } from "./bodies.js";

/** Wray's low-storage RK3 (Williamson form): q = A q + dt R; u += B q. */
export const RK3 = { A: [0, -5 / 9, -153 / 128], B: [1 / 3, 15 / 16, 8 / 15] } as const;

export const DIAG = { SUM_W: 0, CFL_RATE: 1, KE: 2, SUM_WS: 3, SUM_W_UNKNOWN: 4, MAX_DIV: 5, SUM_S: 6, CFR_W: 7, CFR_ACC: 8, COUNT: 9 } as const;

export interface Diagnostics {
  step: number;
  t: number;
  dt: number;
  /** Bulk axial velocity Q / (pi R^2). */
  bulk: number;
  /** Max over cells of |u|/h + |v|/h + |w|/hz (1/s): CFL = dt * this. */
  cflRate: number;
  /** Mean kinetic energy per unit mass over the fluid w nodes' volume. */
  kineticEnergy: number;
  /** Velocity-weighted bulk of scalar 0. */
  bulkScalar: number;
  meanScalar: number;
  /** Max |div u| h / U after the step (U: the bulk speed, or the fastest node's speed). */
  maxDivergence: number;
  poissonIterations: number;
  poissonRelResidual: number;
  /** forcing.bulk: the mean driving force per unit mass (m/s^2) the constant flow rate applied since the
   * previous diagnostics (its pressure-gradient equivalent is rho times this); NaN without. */
  cfrForce: number;
}

interface Stage {
  params: GPUBuffer;
  /** [from A, from B] */
  wale: [BoundSpecKernel, BoundSpecKernel];
  momentum: [BoundSpecKernel, BoundSpecKernel];
  scalar: [BoundSpecKernel, BoundSpecKernel];
  divergence: [BoundSpecKernel, BoundSpecKernel];
  project: [BoundSpecKernel, BoundSpecKernel];
}

export class Solver3D {
  readonly config: ResolvedConfig;
  readonly geom: GridGeom;
  readonly mask: Uint32Array;
  readonly hierarchy: PoissonLevel[];
  readonly n: number;
  readonly poisson: PeriodicPoisson;
  readonly fluidW: number;

  t = 0;
  stepIndex = 0;
  dt: number;
  /** Statistics samples taken (on the GPU since the last flush, and in total). */
  private gpuSamples = 0;
  samples = 0;
  /** Host (float64) accumulation of the column statistics, flushed from the GPU periodically. */
  readonly statsHost: Float64Array;

  private readonly vel: [GPUBuffer, GPUBuffer];
  private readonly scl: [GPUBuffer, GPUBuffer];
  private readonly q: GPUBuffer;
  private readonly qs: GPUBuffer;
  private readonly nut: GPUBuffer;
  private readonly phi: GPUBuffer;
  private readonly rhs: GPUBuffer;
  private readonly maskBuf: GPUBuffer;
  private readonly stats: GPUBuffer;
  private readonly diag: GPUBuffer;
  /** Open z: the inflow plane (u, v, w at z = 0 per (i, j)) and its scalars. */
  readonly inflow: GPUBuffer;
  readonly inflowS: GPUBuffer;
  readonly fsrc: GPUBuffer;
  readonly divSrc: GPUBuffer;
  /** The wall's force (kinematic, m^4/s^2 per step: stress x area), summed over the last stage of the
   * steps since the last read (wallForce()). */
  readonly wallF: GPUBuffer;
  readonly parcels: ParcelSystem | null;
  readonly mist: MistField | null;
  /** The fog section on CCN (mist.ts, fog mode; config mist.fog). */
  readonly fog: MistField | null;
  /** Corona ions (config.ehd), quasi-steady, coupled both ways with the gas (on geometry.bodies: built in initIons). */
  ions: IonCorona | null;
  private ionCounter = 0;
  readonly film: WallFilm | null;
  private readonly zstats: GPUBuffer;
  readonly zstatsHost: Float64Array;
  private readonly zstatKernels: [BoundSpecKernel, BoundSpecKernel];
  /** Time-averaged 3D fields (config.output.mean3d): sums of the cell velocity and scalars. */
  readonly meanV: GPUBuffer | null;
  readonly meanS: GPUBuffer | null;
  private readonly meanKernels: [BoundSpecKernel, BoundSpecKernel] | null;
  /** output.meanFlux: second moments (meanFluxSpec). */
  readonly meanX: GPUBuffer | null = null;
  readonly meanR: GPUBuffer | null = null;
  private readonly meanFluxKernels: [BoundSpecKernel, BoundSpecKernel] | null = null;
  private meanSamples = 0;
  private readonly cfr: { reduce: [BoundReduction, BoundReduction]; kernel: [BoundSpecKernel, BoundSpecKernel] } | null;
  private readonly stages: Stage[];
  private readonly statKernels: [BoundSpecKernel, BoundSpecKernel];
  private readonly diagReductions: [BoundReduction[], BoundReduction[]];
  private readonly owned: GPUBuffer[] = [];
  private cur: 0 | 1 = 0;

  constructor(
    readonly device: GPUDevice,
    config: Solver3DConfig,
  ) {
    const c = (this.config = resolveConfig(config));
    this.geom = gridGeom(c);
    const { nx, ny, nz } = this.geom;
    this.n = nx * ny * nz;
    this.mask = buildMask(this.geom, makeSdf(c), !c.grid.periodicZ, c.wallModel.type === "equilibrium", c.geometry.thinWalls);
    this.hierarchy = buildHierarchy(this.geom, this.mask, 10, c.grid.periodicZ, c.poisson.semiCoarsenZ);
    this.fluidW = this.mask.reduce((s, m) => s + (m & MASK.W ? 1 : 0), 0);
    this.statsHost = new Float64Array(nx * ny * 16);

    const n = this.n;
    const buf = (bytes: number, label: string) => {
      const b = createStorageBuffer(device, bytes, 0, label);
      this.owned.push(b);
      return b;
    };
    this.vel = [buf(16 * n, "vel A"), buf(16 * n, "vel B")];
    this.scl = [buf(16 * n, "scalars A"), buf(16 * n, "scalars B")];
    this.q = buf(16 * n, "q");
    this.qs = buf(16 * n, "qs");
    this.nut = buf(4 * n, "nut");
    this.phi = buf(4 * n, "phi");
    this.rhs = buf(4 * n, "rhs");
    this.maskBuf = buf(4 * n, "mask");
    device.queue.writeBuffer(this.maskBuf, 0, this.mask as Uint32Array<ArrayBuffer>);
    this.stats = buf(4 * nx * ny * 16, "stats");
    this.diag = buf(4 * DIAG.COUNT, "diag");
    this.inflow = buf(16 * nx * ny, "inflow");
    this.inflowS = buf(16 * nx * ny, "inflow scalars");
    this.zstats = buf(4 * 16 * nz, "zstats");
    // The spray's force on the gas (m/s^2 per node, vec4 per cell); zero without a spray.
    this.fsrc = buf(16 * n, "spray force");
    this.divSrc = buf(4 * n, "divergence source");
    this.wallF = buf(16, "wall force diagnostic");
    this.zstatsHost = new Float64Array(16 * nz);
    if (c.inflow) this.writeStaticInflow();

    this.film = c.film
      ? new WallFilm(device, this.geom, this.mask, c.geometry.tube.radius, c.film, c.time.dt ?? 1e-3, (c.grid.periodicZ ? nz : nz - 1) * c.grid.hz)
      : null;
    const filmIo = this.film
      ? { cellFilm: this.film.cellFilmBuf, film: this.film.film, filmAcc: this.film.acc }
      : { cellFilm: buf(4 * n, "no film map"), film: buf(16, "no film"), filmAcc: buf(16, "no film acc") };
    if (!this.film) device.queue.writeBuffer(filmIo.cellFilm, 0, new Uint32Array(n).fill(0xffffffff));
    this.poisson = new PeriodicPoisson(device, this.hierarchy, this.phi, this.rhs, { ...c.poisson }, { mask: this.maskBuf, h: c.grid.h, hz: c.grid.hz });

    const sdf = sdfWgsl(c);
    const kW = defineKernel(device, waleSpec(sdf));
    // periodic and filmless: the lean momentum/scalar kernels (no inflow/film bindings; kernels.ts)
    const lean = c.grid.periodicZ && !c.inflow && !this.film;
    const kM = defineKernel(device, momentumSpec(sdf, lean));
    const kS = defineKernel(device, scalarSpec(sdf, lean));
    const kD = defineKernel(device, divergenceSpec(sdf));
    const kP = defineKernel(device, projectSpec(sdf));
    const kSt = defineKernel(device, statsSpec(sdf));
    this.dt = c.time.dt ?? this.stableDt(this.initialSpeedScale());
    this.stages = [0, 1, 2].map((s) => {
      const params = kM.createUniform("P", this.paramValues(s, this.dt));
      this.owned.push(params);
      const pair = <T>(f: (from: 0 | 1) => T): [T, T] => [f(0), f(1)];
      const mask = this.maskBuf;
      const io = { inflow: this.inflow, inflowS: this.inflowS };
      return {
        params,
        wale: pair((a) => kW.bind({ P: params, mask, vin: this.vel[a], ...io, nut: this.nut }, `wale${s}.${a}`)),
        momentum: pair((a) => kM.bind({ P: params, ...(lean ? {} : io), mask, vin: this.vel[a], sclIn: this.scl[a], nut: this.nut, fsrc: this.fsrc, wallF: this.wallF, q: this.q, vout: this.vel[1 - a]! }, `momentum${s}.${a}`)),
        scalar: pair((a) => kS.bind({ P: params, ...(lean ? {} : { ...io, ...filmIo }), mask, vin: this.vel[a], sclIn: this.scl[a], nut: this.nut, qs: this.qs, sclOut: this.scl[1 - a]! } as never, `scalar${s}.${a}`)),
        divergence: pair((a) => kD.bind({ P: params, mask, vin: this.vel[1 - a]!, divSrc: this.divSrc, rhs: this.rhs }, `divergence${s}.${a}`)),
        project: pair((a) => kP.bind({ P: params, mask, phi: this.phi, v: this.vel[1 - a]!, q: this.q }, `project${s}.${a}`)),
      };
    });
    const p0 = this.stages[0]!.params;
    const filmLink = this.film ? { ntheta: this.film.ntheta, acc: this.film.acc } : null;
    // The fog section shares the mist's state and sink buffers (mist.ts): the fog's half starts at 32 n
    // bytes, a multiple of the 256-byte binding alignment since n is a multiple of 8 (even dims).
    const aerosol = c.mist?.fog
      ? { bufs: [buf(64 * n, "mist+fog A"), buf(64 * n, "mist+fog B")] as [GPUBuffer, GPUBuffer], sink: buf(64 * n, "mist+fog sinks") }
      : null;
    this.mist = c.mist ? new MistField(device, sdf, n, nz, p0, this.maskBuf, this.mask, this.vel, this.scl, this.nut, c.mist, filmLink, "mist", aerosol) : null;
    this.fog = c.mist?.fog ? new MistField(device, sdf, n, nz, p0, this.maskBuf, this.mask, this.vel, this.scl, this.nut, c.mist, filmLink, "fog", aerosol) : null;
    this.parcels = c.spray
      ? new ParcelSystem(device, sdf, { nx, ny, nz, h: c.grid.h, hz: c.grid.hz, periodicZ: c.grid.periodicZ, lz: (c.grid.periodicZ ? nz : nz - 1) * c.grid.hz },
          p0, this.maskBuf, this.vel, this.scl, this.divSrc, this.inflow, this.fsrc, c.spray, { rho: c.fluid.rho, mu: c.fluid.nu * c.fluid.rho, gravity: c.gravity }, this.dt,
          this.mist ? { bufs: this.mist.buf, sink: this.mist.sink, bins: this.mist.bins } : null, filmLink, this.fog !== null)
      : null;
    if ((config.output as { mean3d?: boolean } | undefined)?.mean3d) {
      this.meanV = buf(16 * n, "mean velocity");
      this.meanS = buf(16 * n, "mean scalars");
      const kM3 = defineKernel(device, mean3dSpec(sdf));
      this.meanKernels = [0, 1].map((a) => kM3.bind({ P: p0, vin: this.vel[a]!, sclIn: this.scl[a]!, meanV: this.meanV!, meanS: this.meanS! }, `mean3d.${a}`)) as [BoundSpecKernel, BoundSpecKernel];
      if (c.output.meanFlux) {
        this.meanX = buf(16 * n, "mean flux");
        this.meanR = buf(16 * n, "mean second moments");
        const kMF = defineKernel(device, meanFluxSpec(sdf));
        this.meanFluxKernels = [0, 1].map((a) => kMF.bind({ P: p0, vin: this.vel[a]!, sclIn: this.scl[a]!, nut: this.nut, meanX: this.meanX!, meanR: this.meanR! }, `meanFlux.${a}`)) as [BoundSpecKernel, BoundSpecKernel];
      }
    } else {
      this.meanV = null;
      this.meanS = null;
      this.meanKernels = null;
    }
    this.ions = c.ehd && !c.ehd.bodyEmitters ? this.buildIons(c) : null;
    const kZ = defineKernel(device, zStatsSpec(sdf));
    const p2 = this.stages[2]!.params;
    this.zstatKernels = [0, 1].map((a) => kZ.bind({ P: p2, mask: this.maskBuf, vin: this.vel[a]!, sclIn: this.scl[a]!, phi: this.phi, zstats: this.zstats }, `zstats.${a}`)) as [BoundSpecKernel, BoundSpecKernel];
    if (c.forcing.bulk !== null && c.forcing.bulk !== undefined) {
      if (!c.grid.periodicZ) throw new Error("Solver3D: forcing.bulk (constant flow rate) is for a periodic tube");
      const kC = defineKernel(device, CFR_SPEC);
      const u = kC.createUniform("C", { n, slot: DIAG.CFR_W, invCount: 1 / Math.max(1, this.fluidW), goal: c.forcing.bulk });
      this.owned.push(u);
      const sumW = new GpuReduction(device, null, { label: "cfr/sum-w", inputs: [{ name: "v", type: "vec4f" }, { name: "m", type: "u32" }], map: `select(0.0, v[i].z, (m[i] & ${MASK.W}u) != 0u)`, combine: "sum" });
      this.cfr = {
        reduce: [0, 1].map((a) => sumW.bind([this.vel[a]!, this.maskBuf], n, this.diag, DIAG.CFR_W)) as [BoundReduction, BoundReduction],
        kernel: [0, 1].map((a) => kC.bind({ C: u, mask: this.maskBuf, diag: this.diag, v: this.vel[a]! }, `cfr.${a}`)) as [BoundSpecKernel, BoundSpecKernel],
      };
    } else this.cfr = null;
    this.statKernels = [0, 1].map((a) => kSt.bind({ P: p0, vin: this.vel[a]!, sclIn: this.scl[a]!, stats: this.stats }, `stats.${a}`)) as [BoundSpecKernel, BoundSpecKernel];

    const ih = (1 / c.grid.h).toExponential(9);
    const ihz = (1 / c.grid.hz).toExponential(9);
    const red = (label: string, inputs: { name: string; type: string }[], map: string, combine: "sum" | "max", bufs: GPUBuffer[], slot: number) =>
      new GpuReduction(device, null, { label, inputs, map, combine }).bind(bufs, n, this.diag, slot);
    const vm = [{ name: "v", type: "vec4f" }, { name: "m", type: "u32" }];
    const vms = [...vm, { name: "s", type: "vec4f" }];
    this.diagReductions = [0, 1].map((a) => {
      const v = this.vel[a]!;
      const s = this.scl[a]!;
      return [
        red("diag/sum-w", vm, `select(0.0, v[i].z, (m[i] & ${MASK.W}u) != 0u)`, "sum", [v, this.maskBuf], DIAG.SUM_W),
        red("diag/cfl", vm, `abs(v[i].x) * ${ih} + abs(v[i].y) * ${ih} + abs(v[i].z) * ${ihz}`, "max", [v, this.maskBuf], DIAG.CFL_RATE),
        red("diag/ke", vm, `0.5 * dot(v[i].xyz, v[i].xyz)`, "sum", [v, this.maskBuf], DIAG.KE),
        red("diag/sum-ws", vms, `select(0.0, v[i].z * s[i].x, (m[i] & ${MASK.W | MASK.CENTRE}u) == ${MASK.W | MASK.CENTRE}u)`, "sum", [v, this.maskBuf, s], DIAG.SUM_WS),
        red("diag/sum-w-u", vm, `select(0.0, v[i].z, (m[i] & ${MASK.W | MASK.CENTRE}u) == ${MASK.W | MASK.CENTRE}u)`, "sum", [v, this.maskBuf], DIAG.SUM_W_UNKNOWN),
        red("diag/sum-s", vms, `select(0.0, s[i].x, (m[i] & ${MASK.CENTRE}u) != 0u)`, "sum", [v, this.maskBuf, s], DIAG.SUM_S),
      ];
    }) as [BoundReduction[], BoundReduction[]];
    this.maxDiv = new GpuReduction(device, null, { label: "diag/max-div", inputs: [{ name: "r", type: "f32" }], map: "abs(r[i])", combine: "max" }).bind([this.rhs], n, this.diag, DIAG.MAX_DIV);
    this.divNow = [0, 1].map((a) => defineKernel(device, divergenceSpec(sdf)).bind({ P: p0, mask: this.maskBuf, vin: this.vel[a]!, divSrc: this.zeroDiv(), rhs: this.rhs }, `div-now.${a}`)) as [BoundSpecKernel, BoundSpecKernel];
  }

  private readonly maxDiv: BoundReduction;
  private zeroDivBuf?: GPUBuffer;
  /** A zero divergence source (the diagnostic divergence measures div u itself). */
  private zeroDiv(): GPUBuffer {
    if (!this.zeroDivBuf) {
      this.zeroDivBuf = createStorageBuffer(this.device, 4 * this.n, 0, "zero div source");
      this.owned.push(this.zeroDivBuf);
    }
    return this.zeroDivBuf;
  }
  private readonly divNow: [BoundSpecKernel, BoundSpecKernel];

  /** Bytes of GPU memory allocated (fields, the Poisson hierarchy, statistics). */
  get bytes(): number {
    return this.owned.reduce((s, b) => s + b.size, 0) + this.poisson.bytes;
  }

  get cells(): number {
    return this.n;
  }

  /** Cells whose centre is in the fluid. */
  get fluidCells(): number {
    return this.mask.reduce((s, m) => s + (m & MASK.CENTRE ? 1 : 0), 0);
  }

  private initialSpeedScale(): number {
    const c = this.config;
    if (c.init.type === "poiseuille" || c.init.type === "turbulent") return 2 * Math.max(c.init.bulk, 1e-12);
    if (c.init.type === "swirl") return Math.max(c.init.amplitude, 1e-12);
    return 1e-12;
  }

  /** The largest dt within the CFL target for `cflRate` (1/s) and the explicit viscous limit
   * (RK3's real-axis bound ~2.5, with margin, against the Shortley-Weller stencil's worst
   * diagonal at thetaMin). */
  stableDt(cflRate: number): number {
    const c = this.config;
    // An open tube's inflow sets a floor on the rate (the state may start at rest).
    if (c.inflow) cflRate = Math.max(cflRate, (1.5 * Math.abs(c.inflow.bulk)) / Math.min(c.grid.h, c.grid.hz));
    // A spray drives the gas near its nozzles toward the injection speed.
    if (c.spray) for (const j of c.spray.injectors) cflRate = Math.max(cflRate, (j.v0 ?? 10) / Math.min(c.grid.h, c.grid.hz));
    const tm = c.thetaMin;
    const sw = 2 / (tm * (1 + tm));
    const diag = c.fluid.nu * (2 * (sw + 1) / c.grid.h ** 2 + 4 / c.grid.hz ** 2);
    const nuMax = c.fluid.nu; // nu_t is bounded by the CFL in practice; checked by the diagnostics
    const visc = 2.0 / (diag * (nuMax / c.fluid.nu));
    const conv = cflRate > 0 ? c.time.cfl / cflRate : Infinity;
    return Math.min(conv, visc, c.time.tEnd > 0 ? c.time.tEnd : Infinity);
  }

  private paramValues(stage: number, dt: number): FlowParamValues {
    const c = this.config;
    const g = this.geom;
    const ns = c.scalars.length;
    const v4 = (f: (s: (typeof c.scalars)[number]) => number) => [0, 1, 2, 3].map((i) => (i < ns ? f(c.scalars[i]!) : 0));
    const delta = Math.cbrt(g.h * g.h * g.hz);
    return {
      nx: g.nx,
      ny: g.ny,
      nz: g.nz,
      n: this.n,
      origin: g.origin,
      h: g.h,
      invh: [1 / g.h, 1 / g.h, 1 / g.hz],
      hz: g.hz,
      force: [c.forcing.fx, c.forcing.fy, c.forcing.fz],
      nu: c.fluid.nu,
      gravity: c.gravity,
      dt,
      rkA: RK3.A[stage]!,
      rkB: RK3.B[stage]!,
      // WALE: (C_w Delta)^2; Vreman: c Delta^2 with c = 2.5 C_s^2 (sgs.cw holds C_s for Vreman).
      cwDelta2: c.sgs.model === "vreman" ? 2.5 * c.sgs.cw ** 2 * delta * delta : (c.sgs.cw * delta) ** 2,
      thetaMin: c.thetaMin,
      sgs: c.sgs.model === "wale" ? 1 : c.sgs.model === "vreman" ? 2 : 0,
      nScalars: ns,
      wallModel: c.wallModel.type === "equilibrium" ? 1 : 0,
      openZ: c.grid.periodicZ ? 0 : 1,
      uOut: c.outflow.speed,
      nScalarsPad: c.diagWallForce ? 1 : 0,
      pad3: 0,
      matchDist: c.wallModel.matchCells * g.h,
      kappa: v4((s) => s.kappa),
      prtInv: v4((s) => 1 / s.prt),
      wallDirichlet: v4((s) => (s.wall.type === "dirichlet" ? 1 : 0)),
      wallValue: v4((s) => (s.wall.type === "dirichlet" ? s.wall.value : s.wall.flux)),
      src0: v4((s) => s.source[0]),
      src1: v4((s) => s.source[1]),
      buoyBeta: v4((s) => s.buoyancyBeta),
      buoyRef: v4((s) => s.buoyancyRef),
      filmCfg: c.film ? [1, c.film.slotT, c.film.slotW, 0] : [0, 0, 0, 0],
    };
  }

  /** Sets dt (takes effect from the next submitted step). */
  setDt(dt: number): void {
    this.dt = dt;
    this.parcels?.setDt(dt);
    this.film?.setDt(dt, this.config.geometry.tube.radius, this.config.grid.hz);
    this.stages.forEach((s, i) => this.device.queue.writeBuffer(s.params, 0, FLOW_PARAMS.pack(this.paramValues(i, dt))));
  }

  /** Uploads an initial state (velocity as MAC vec4 per cell, scalars vec4 per cell) and projects it. */
  async setState(vel: Float32Array, scalars?: Float32Array): Promise<void> {
    this.cur = 0;
    this.device.queue.writeBuffer(this.vel[0], 0, vel as Float32Array<ArrayBuffer>);
    const s = scalars ?? new Float32Array(4 * this.n);
    this.device.queue.writeBuffer(this.scl[0], 0, s as Float32Array<ArrayBuffer>);
    this.device.queue.writeBuffer(this.scl[1], 0, s as Float32Array<ArrayBuffer>);
    // Project: the project kernel writes the *other* buffer of a pair, so copy A into B, project B
    // (stage 0's bindings from A), and make B current.
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.vel[0], 0, this.vel[1], 0, 16 * this.n);
    const pass = enc.beginComputePass();
    const st = this.stages[0]!;
    st.divergence[0].runLinear(pass, this.n);
    this.poisson.encode(pass, Math.max(this.config.poisson.maxIter, 200));
    st.project[0].runLinear(pass, this.n);
    pass.end();
    this.device.queue.submit([enc.finish()]);
    this.cur = 1;
    this.device.queue.writeBuffer(this.q, 0, new Float32Array(4 * this.n));
    this.device.queue.writeBuffer(this.qs, 0, new Float32Array(4 * this.n));
    await this.device.queue.onSubmittedWorkDone();
  }

  private buildIons(c: ResolvedConfig): IonCorona {
    const e = c.ehd!;
    const g = this.geom;
    const lz = g.nz * g.hz;
    if (!c.grid.periodicZ) throw new Error("Solver3D: ehd needs a periodic z");
    const discs = c.geometry.discs;
    const sys = buildElectrostatics(g, [...discs.map((d) => discElectrode(d.z, d.radius, d.thickness, Math.sign(e.voltage), lz)), tubeElectrode(c.geometry.tube.radius, 0)]);
    const ions = new IonCorona(this.device, sys, {
      mobility: e.mobility, polarity: e.voltage < 0 ? -1 : 1, diffusivity: e.diffusivity ?? 0, gainMax: e.gainMax ?? 6,
      emitters: discs.map((d, i) => discEdgeEmitter(sys, { electrode: i, z0: d.z, rd: d.radius, onsetField: e.onsetField, laplaceEdgeField: e.laplaceEdgeField, segments: e.segments })),
    });
    // potentials are per volt (scaled by |V| with the sign in the electrode), as in the sub-grid edge gates
    ions.setPotentialScale(Math.abs(e.voltage));
    ions.bindFlow(this.vel, this.fsrc, c.fluid.rho, this.parcels === null);
    return ions;
  }

  /** Corona on geometry.bodies (bodies.ts) at ehd.voltage against the tube (and the rod, at the bodies'
   * potential, when there is one): each body's kind builds its sub-grid emitter on the solved system;
   * async for the emitters' nested solves. */
  private async buildBodyIons(c: ResolvedConfig): Promise<IonCorona> {
    const e = c.ehd!;
    const opts = e.bodyEmitters!;
    const g = this.geom;
    const lz = g.nz * g.hz;
    if (!c.grid.periodicZ) throw new Error("Solver3D: ehd needs a periodic z");
    const cfgs = c.geometry.bodies;
    if (!cfgs.length) throw new Error("Solver3D: ehd.bodyEmitters needs geometry.bodies");
    const sgn = Math.sign(e.voltage);
    const bodies = buildBodies(cfgs, lz);
    const sys = buildElectrostatics(g, [...bodies.map((b, m) => b.electrode(sgn, `body${m}`)), ...(c.geometry.rodRadius > 0 ? [rodElectrode(c.geometry.rodRadius, sgn)] : []), tubeElectrode(c.geometry.tube.radius, 0)]);
    const emitters = [];
    const defaults: { gainMax?: number; stepClip?: number; relax?: number } = {};
    for (let m = 0; m < cfgs.length; m++) {
      const kind = bodyKind(cfgs[m]!.kind);
      if (!kind.emitter) continue;
      Object.assign(defaults, kind.ionDefaults);
      emitters.push(await kind.emitter(cfgs[m]!, { device: this.device, sys, electrode: m, grid: g, ehd: e, options: opts }));
    }
    if (!emitters.length) throw new Error("Solver3D: ehd.bodyEmitters: no body kind in geometry.bodies provides an emitter");
    const ions = new IonCorona(this.device, sys, {
      mobility: e.mobility, polarity: e.voltage < 0 ? -1 : 1, diffusivity: e.diffusivity ?? 0,
      gainMax: e.gainMax ?? opts.gainMax ?? defaults.gainMax ?? 6, stepClip: opts.stepClip ?? defaults.stepClip, relax: opts.relax ?? defaults.relax, emitters,
    });
    ions.setPotentialScale(Math.abs(e.voltage));
    ions.bindFlow(this.vel, this.fsrc, c.fluid.rho, this.parcels === null);
    return ions;
  }

  private ionSweeps(): number {
    const e = this.config.ehd!;
    if (e.bodyEmitters) {
      const kind = this.config.geometry.bodies.map((b) => bodyKind(b.kind)).find((k) => k.emitter);
      return e.sweeps ?? kind?.defaultSweeps?.(this.geom) ?? Math.ceil(1.5 * (this.config.geometry.tube.radius / this.geom.h));
    }
    const rd = Math.max(...this.config.geometry.discs.map((d) => d.radius));
    return e.sweeps ?? Math.ceil(1.5 * ((this.config.geometry.tube.radius - rd) / this.geom.h));
  }

  /** The initial ion solve (zero gas velocity in the drift; cold), then the Coulomb force into fsrc. */
  async initIons(): Promise<IonSolveResult | null> {
    if (!this.ions && this.config.ehd?.bodyEmitters) this.ions = await this.buildBodyIons(this.config);
    if (!this.ions) return null;
    const e = this.config.ehd!;
    const res = await this.ions.solve({ sweeps: this.ionSweeps(), poissonIters: e.poissonIters ?? 40, tol: e.initTol ?? 2e-4, maxOuter: e.initMaxOuter ?? 6000 });
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    this.ions.encodeForce(pass);
    this.ions.encodeAddForce(pass);
    pass.end();
    this.device.queue.submit([enc.finish()]);
    return res;
  }

  /** The ion segments' state (current, Kaptsov ratio) now. */
  async ionState(): Promise<SegmentState[] | null> {
    return this.ions ? this.ions.readSegments() : null;
  }

  /** Encodes `steps` full RK3 steps (and a statistics sample after the steps listed in
   * `sampleAfter`, 0-based within this call) into `pass`. */
  encodeSteps(pass: GPUComputePassEncoder, steps: number, sampleAfter: ReadonlySet<number> = new Set()): void {
    const ns = this.config.scalars.length;
    const sgs = this.config.sgs.model !== "none";
    for (let s = 0; s < steps; s++) {
      for (const st of this.stages) {
        const a = this.cur;
        if (sgs) st.wale[a].runLinear(pass, this.n);
        st.momentum[a].runLinear(pass, this.n);
        if (ns > 0) st.scalar[a].runLinear(pass, this.n);
        st.divergence[a].runLinear(pass, this.n);
        this.poisson.encode(pass);
        st.project[a].runLinear(pass, this.n);
        this.cur = (1 - a) as 0 | 1;
      }
      if (this.parcels) this.parcels.encode(pass, this.cur, this.mist?.parity ?? 0);
      if (this.mist) this.mist.encode(pass, this.cur);
      if (this.fog) this.fog.encode(pass, this.cur);
      if (this.film) this.film.encode(pass);
      if (this.ions) {
        const e = this.config.ehd!;
        if (this.ionCounter++ % (e.solveEvery ?? 20) === 0) {
          this.ions.encodePullVelocity(pass, this.cur);
          this.ions.encode(pass, e.outerPerSolve ?? 2, this.ionSweeps(), e.poissonIters ?? 40);
          this.ions.encodeForce(pass);
        }
        this.ions.encodeAddForce(pass);
      }
      if (this.cfr) {
        this.cfr.reduce[this.cur].encode(pass);
        this.cfr.kernel[this.cur].runLinear(pass, this.n);
      }
      if (sampleAfter.has(s)) {
        this.statKernels[this.cur].runLinear(pass, this.geom.nx * this.geom.ny);
        this.zstatKernels[this.cur].run(pass, this.geom.nz);
        if (this.meanKernels) {
          this.meanKernels[this.cur].runLinear(pass, this.n);
          this.meanFluxKernels?.[this.cur].runLinear(pass, this.n);
          this.meanSamples++;
        }
        this.gpuSamples++;
        this.samples++;
      }
    }
  }

  /** GPU time (ms) of each part of a stage, averaged over `reps` (for cost models and tuning). */
  async profile(reps = 20): Promise<Record<string, number>> {
    const st = this.stages[0]!;
    const a = this.cur;
    const parts: [string, (p: GPUComputePassEncoder) => void][] = [
      ["wale", (p) => st.wale[a].runLinear(p, this.n)],
      ["momentum", (p) => st.momentum[a].runLinear(p, this.n)],
      ["scalar", (p) => st.scalar[a].runLinear(p, this.n)],
      ["divergence", (p) => st.divergence[a].runLinear(p, this.n)],
      ["poisson", (p) => this.poisson.encode(p)],
      ["project", (p) => st.project[a].runLinear(p, this.n)],
    ];
    const out: Record<string, number> = {};
    for (const [name, f] of parts) {
      await this.device.queue.onSubmittedWorkDone();
      const t0 = performance.now();
      for (let r = 0; r < reps; r++) {
        const e = this.device.createCommandEncoder();
        const p = e.beginComputePass();
        f(p);
        p.end();
        this.device.queue.submit([e.finish()]);
      }
      await this.device.queue.onSubmittedWorkDone();
      out[name] = (performance.now() - t0) / reps;
    }
    return out;
  }

  /** Advances `steps` steps in one submit (dt fixed). */
  advance(steps: number, sampleAfter?: ReadonlySet<number>): void {
    const enc = this.device.createCommandEncoder();
    this.encodeAdvance(enc, steps, sampleAfter);
    this.device.queue.submit([enc.finish()]);
  }

  /** Encodes `steps` steps as one compute pass into `encoder` and advances the clock. */
  encodeAdvance(encoder: GPUCommandEncoder, steps: number, sampleAfter?: ReadonlySet<number>): void {
    this.parcels?.inject(steps, this.dt);
    const pass = encoder.beginComputePass();
    this.encodeSteps(pass, steps, sampleAfter);
    pass.end();
    this.stepIndex += steps;
    this.t += steps * this.dt;
  }

  private cfrPrev: { t: number; acc: number } = { t: 0, acc: 0 };

  /** Reads the diagnostics of the current state. */
  async diagnostics(): Promise<Diagnostics> {
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    for (const r of this.diagReductions[this.cur]) r.encode(pass);
    this.divNow[this.cur].runLinear(pass, this.n);
    this.maxDiv.encode(pass);
    pass.end();
    this.device.queue.submit([enc.finish()]);
    const [d, p] = await readBuffers(this.device, [
      { buffer: this.diag, byteLength: 4 * DIAG.COUNT },
      { buffer: this.poisson.scalars, byteLength: 4 * SC.COUNT },
    ]);
    const c = this.config;
    const R = c.geometry.tube.radius;
    const area = Math.PI * R * R;
    const h2 = c.grid.h ** 2;
    const bulk = (d![DIAG.SUM_W]! * h2) / c.grid.nz / area;
    const fluidCentre = this.fluidCells;
    let cfrForce = NaN;
    if (this.cfr) {
      const acc = d![DIAG.CFR_ACC]!;
      cfrForce = this.t > this.cfrPrev.t ? (acc - this.cfrPrev.acc) / (this.t - this.cfrPrev.t) : NaN;
      this.cfrPrev = { t: this.t, acc };
    }
    return {
      step: this.stepIndex,
      t: this.t,
      dt: this.dt,
      bulk,
      cflRate: d![DIAG.CFL_RATE]!,
      kineticEnergy: d![DIAG.KE]! / Math.max(1, this.fluidW),
      bulkScalar: d![DIAG.SUM_WS]! / (d![DIAG.SUM_W_UNKNOWN]! || 1),
      meanScalar: d![DIAG.SUM_S]! / Math.max(1, fluidCentre),
      // |div u| h / U, with U the bulk speed or (no bulk flow) the fastest node's |u|+|v|+|w|.
      maxDivergence: (d![DIAG.MAX_DIV]! * c.grid.h) / Math.max(Math.abs(bulk), d![DIAG.CFL_RATE]! * Math.min(c.grid.h, c.grid.hz), 1e-30),
      poissonIterations: p![SC.ITER]!,
      poissonRelResidual: Math.sqrt(p![SC.RR]! / Math.max(p![SC.BB]!, 1e-300)),
      cfrForce,
    };
  }

  /** The mean wall force (kinematic: N / rho) per component since the last call, over `steps` steps,
   * and resets it. */
  async wallForce(steps: number): Promise<number[]> {
    const [f] = await readBuffers(this.device, [{ buffer: this.wallF, byteLength: 16 }]);
    this.device.queue.writeBuffer(this.wallF, 0, new Float32Array(4));
    return [0, 1, 2].map((a) => f![a]! / Math.max(1, steps));
  }

  /** Moves the GPU's statistics sums into the host's float64 accumulator and zeroes them. */
  async flushStats(): Promise<void> {
    if (this.gpuSamples === 0) return;
    const [s, z] = await readBuffers(this.device, [{ buffer: this.stats, byteLength: this.stats.size }, { buffer: this.zstats, byteLength: this.zstats.size }]);
    for (let i = 0; i < s!.length; i++) this.statsHost[i]! += s![i]!;
    for (let i = 0; i < z!.length; i++) this.zstatsHost[i]! += z![i]!;
    this.device.queue.writeBuffer(this.stats, 0, new Float32Array(s!.length));
    this.device.queue.writeBuffer(this.zstats, 0, new Float32Array(z!.length));
    this.gpuSamples = 0;
  }

  /** Column statistics (z- and time-averaged), per slot: Float64Array(nx*ny). */
  async columnStats(): Promise<Record<(typeof STAT_SLOTS)[number], Float64Array>> {
    await this.flushStats();
    const { nx, ny } = this.geom;
    const out = {} as Record<(typeof STAT_SLOTS)[number], Float64Array>;
    STAT_SLOTS.forEach((name, t) => {
      const a = new Float64Array(nx * ny);
      for (let c = 0; c < nx * ny; c++) a[c] = this.statsHost[16 * c + t]! / Math.max(1, this.samples);
      out[name] = a;
    });
    return out;
  }

  /** Per-layer cross-section statistics (time-averaged): for each slot of ZSTAT_SLOTS a Float64Array(nz)
   * of cross-section means (count: the fluid-centre cells per layer). */
  async layerStats(): Promise<Record<(typeof ZSTAT_SLOTS)[number], Float64Array>> {
    await this.flushStats();
    const nz = this.geom.nz;
    const out = {} as Record<(typeof ZSTAT_SLOTS)[number], Float64Array>;
    ZSTAT_SLOTS.forEach((name, t) => {
      const a = new Float64Array(nz);
      for (let k = 0; k < nz; k++) {
        const cnt = this.zstatsHost[16 * k]!;
        a[k] = t === 0 ? cnt / Math.max(1, this.samples) : cnt > 0 ? this.zstatsHost[16 * k + t]! / cnt : 0;
      }
      out[name] = a;
    });
    return out;
  }

  /** The static inflow profile and the inflow scalars (open z). */
  private writeStaticInflow(): void {
    const c = this.config;
    const { nx, ny, h, origin } = this.geom;
    const R = c.geometry.tube.radius;
    const inf = c.inflow!;
    const v = new Float32Array(4 * nx * ny);
    const sc = new Float32Array(4 * nx * ny);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const o = 4 * (i + nx * j);
      const r = Math.hypot(origin[0] + (i + 0.5) * h, origin[1] + (j + 0.5) * h);
      if (this.mask[i + nx * j]! & MASK.W) {
        v[o + 2] = inf.profile === "plug" ? inf.bulk : inf.profile === "poiseuille" ? 2 * inf.bulk * (1 - (r * r) / (R * R)) : (60 / 49) * inf.bulk * Math.pow(Math.max(0, 1 - r / R), 1 / 7);
      }
      c.scalars.forEach((s, a) => (sc[o + a] = inf.scalars[a] ?? s.initial));
    }
    this.device.queue.writeBuffer(this.inflow, 0, v);
    this.device.queue.writeBuffer(this.inflowS, 0, sc);
  }

  /** Copies a plane of another solver's velocity (vec4 per cell, same nx, ny) into the inflow. */
  encodeInflowFrom(encoder: GPUCommandEncoder, src: GPUBuffer, layer: number): void {
    const plane = 16 * this.geom.nx * this.geom.ny;
    encoder.copyBufferToBuffer(src, layer * plane, this.inflow, 0, plane);
  }

  /** The velocity buffer holding the current state (for couplings). */
  get currentVelocity(): GPUBuffer {
    return this.vel[this.cur];
  }

  /** The time-averaged 3D fields (vec4 per cell: u, v, w, |u|^2; and the scalars), or null. */
  async readMeans(): Promise<{ vel: Float32Array; scalars: Float32Array; samples: number } | null> {
    if (!this.meanV || !this.meanS || this.meanSamples === 0) return null;
    const [v, s] = await readBuffers(this.device, [{ buffer: this.meanV, byteLength: this.meanV.size }, { buffer: this.meanS, byteLength: this.meanS.size }]);
    const k = 1 / this.meanSamples;
    for (let i = 0; i < v!.length; i++) { v![i]! *= k; s![i]! *= k; }
    return { vel: v!, scalars: s!, samples: this.meanSamples };
  }

  /** output.meanFlux: the time-averaged second moments (meanFluxSpec), or null. */
  async readMeanFlux(): Promise<{ X: Float32Array; R: Float32Array; samples: number } | null> {
    if (!this.meanX || !this.meanR || this.meanSamples === 0) return null;
    const [x, r] = await readBuffers(this.device, [{ buffer: this.meanX, byteLength: this.meanX.size }, { buffer: this.meanR, byteLength: this.meanR.size }]);
    const k = 1 / this.meanSamples;
    for (let i = 0; i < x!.length; i++) { x![i]! *= k; r![i]! *= k; }
    return { X: x!, R: r!, samples: this.meanSamples };
  }

  /** The Coulomb force's power into the gas, rho sum f . u over the momentum faces (W), and its net
   * components (N), from the current velocity and the last encoded ion force; null without EHD. */
  async ehdPower(): Promise<{ P: number; F: [number, number, number] } | null> {
    if (!this.ions) return null;
    const [f, v] = await readBuffers(this.device, [{ buffer: this.ions.force, byteLength: 16 * this.n }, { buffer: this.vel[this.cur], byteLength: 16 * this.n }]);
    const vol = this.geom.h * this.geom.h * this.geom.hz * this.config.fluid.rho;
    let P = 0;
    const F: [number, number, number] = [0, 0, 0];
    for (let c = 0; c < this.n; c++) for (let a = 0; a < 3; a++) {
      const fa = f![4 * c + a]!;
      if (fa === 0) continue;
      P += fa * v![4 * c + a]!;
      F[a]! += fa;
    }
    return { P: P * vol, F: [F[0] * vol, F[1] * vol, F[2] * vol] };
  }

  /** Reads the current state: MAC velocity (vec4 per cell), scalars (vec4), nu_t, phi. */
  async readState(): Promise<{ vel: Float32Array; scalars: Float32Array; nut: Float32Array; phi: Float32Array }> {
    const [vel, scalars, nut, phi] = await readBuffers(this.device, [
      { buffer: this.vel[this.cur], byteLength: 16 * this.n },
      { buffer: this.scl[this.cur], byteLength: 16 * this.n },
      { buffer: this.nut, byteLength: 4 * this.n },
      { buffer: this.phi, byteLength: 4 * this.n },
    ]);
    return { vel: vel!, scalars: scalars!, nut: nut!, phi: phi! };
  }

  destroy(): void {
    for (const b of this.owned.splice(0)) b.destroy();
    this.parcels?.destroy();
    this.mist?.destroy();
    this.fog?.destroy();
    this.film?.destroy();
    this.ions?.destroy();
    for (const rs of this.diagReductions) for (const r of rs) r.destroy();
    this.maxDiv.destroy();
    this.poisson.destroy();
  }
}

export { MAX_SCALARS };
