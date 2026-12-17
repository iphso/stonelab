import { createStorageBuffer, GridPoissonSolver, POISSON_SCALAR, type BoundKernel, type PipelineCache } from "webgpu-compute-kit";
import {
  advectAirSource,
  advectParticlesSource,
  cellClosureSource,
  clearSource,
  dispersedSource,
  extrapolateSource,
  faceSolveSource,
  faceVelocitySource,
  fractionClosedSource,
  fractionSource,
  g2pSource,
  openMask,
  PARAMS_BYTES,
  projectSource,
  rhsSource,
  splatSource,
  statsSource,
  submergedVelocitySource,
  WG,
} from "./shaders.js";

/** The method's parameters (Params / Params3D in src/stonelab/twofluid*.py). */
export interface TwoFluidParams {
  rhoS: number;
  rhoA: number;
  mu: number;
  gravity: number;
  phiR: number;
  phiUR: number;
  gammaDt: number;
  psiR: number;
  psiNL: number;
  psiVM: number;
  flip: number;
  cfl: number;
  dtMax: number;
  drag: "paper" | "schiller_naumann";
  /** Open sides, e.g. "y+" or "x+y-y+z-z+" (the rest are walls). */
  openSides: string;
  /** Pressure solve: CG iterations encoded per step, and the r.z drop that ends it. */
  pressureIterations: number;
  pressureRz: number;
}

export const DEFAULT_PARAMS: TwoFluidParams = {
  rhoS: 1000,
  rhoA: 1.2,
  mu: 1.81e-5,
  gravity: 9.81,
  phiR: 0.5,
  phiUR: 0.3,
  gammaDt: 1e-4,
  psiR: 1,
  psiNL: 1,
  psiVM: 0.5,
  flip: 0.95,
  cfl: 1,
  dtMax: 5e-3,
  drag: "paper",
  openSides: "y+",
  pressureIterations: 30,
  pressureRz: 1e-10,
};

export interface TwoFluidStats {
  maxSpeed: number;
  live: number;
  dispersed: number;
  pressureIterations: number;
}

/**
 * The two-fluid air/water solver on the GPU: submerged water as massful FLIP particles,
 * ambient air as an Eulerian MAC velocity, coupled per face by drag and virtual mass, one
 * variable-coefficient pressure solve (webgpu-compute-kit's MGPCG). The WebGPU port of
 * src/stonelab/twofluid3d.py; kernels in ./shaders.ts.
 *
 * Particles live in a ring of `capacity` slots: spawn() writes at the head and wraps,
 * overwriting the oldest (by then usually long gone through an open side, whose slot is
 * already free).
 */
export class TwoFluidSolver {
  readonly dims: [number, number, number];
  readonly h: number;
  readonly numCells: number;
  readonly numFaces: number;
  readonly capacity: number;
  params: TwoFluidParams;
  time = 0;
  steps = 0;
  /** Slots written so far (wraps at capacity). */
  private head = 0;
  private written = 0;
  /** (y, z, radius, speed): an inflow disc through the x- wall; speed 0 = off. */
  nozzle: [number, number, number, number] = [0, 0, 0, 0];
  stats: TwoFluidStats = { maxSpeed: 0, live: 0, dispersed: 0, pressureIterations: 0 };

  readonly positions: GPUBuffer;
  readonly velocities: GPUBuffer;
  readonly radii: GPUBuffer;
  readonly ua: GPUBuffer;
  readonly usNew: GPUBuffer;
  readonly phi: GPUBuffer;
  readonly pressureField: GPUBuffer;
  private readonly uniform: GPUBuffer;
  private readonly uaTmp: GPUBuffer;
  private readonly statsBuf: GPUBuffer;
  private readonly statsRead: GPUBuffer[];
  private statsBusy: boolean[];
  private statsNext = 0;
  private readonly poisson: GridPoissonSolver;
  private readonly k: Record<string, BoundKernel>;
  private readonly paramScratch = new ArrayBuffer(PARAMS_BYTES);
  private readonly owned: GPUBuffer[] = [];

  constructor(
    readonly device: GPUDevice,
    readonly pc: PipelineCache,
    dims: [number, number, number],
    h: number,
    params: Partial<TwoFluidParams> = {},
    capacity = 1 << 20,
  ) {
    this.dims = dims;
    this.h = h;
    this.params = { ...DEFAULT_PARAMS, ...params };
    this.capacity = capacity;
    const [nx, ny, nz] = dims;
    this.numCells = nx * ny * nz;
    const nu = (nx + 1) * ny * nz;
    const nv = nx * (ny + 1) * nz;
    const nw = nx * ny * (nz + 1);
    this.numFaces = nu + nv + nw;
    const buf = (bytes: number, label: string, usage = 0) => {
      const b = createStorageBuffer(device, bytes, usage, `twofluid/${label}`);
      this.owned.push(b);
      return b;
    };
    const C = this.numCells;
    const F = this.numFaces;
    this.uniform = device.createBuffer({ label: "twofluid/params", size: PARAMS_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.owned.push(this.uniform);
    this.positions = buf(capacity * 16, "positions", GPUBufferUsage.VERTEX);
    this.velocities = buf(capacity * 16, "velocities", GPUBufferUsage.VERTEX);
    this.radii = buf(capacity * 4, "radii");
    const cellAcc = buf(3 * C * 4, "cellAcc");
    const faceAcc = buf(2 * F * 4, "faceAcc");
    const extA = buf(F * 8, "extA");
    const extB = buf(F * 8, "extB");
    this.ua = buf(F * 4, "ua");
    this.uaTmp = buf(F * 4, "uaTmp");
    this.usNew = buf(F * 4, "usNew");
    const usOld = buf(F * 4, "usOld");
    const closed = buf(C * 4, "closed");
    this.phi = buf(C * 4, "phi");
    const closure = buf(C * 16, "closure");
    const slipC = buf(C * 16, "slipC");
    const coef = buf(F * 16, "coef");
    const flux = buf(F * 4, "flux");
    const beta = buf(F * 4, "beta");
    const rhs = buf(C * 4, "rhs");
    this.pressureField = buf(C * 4, "pressure");
    const flags = buf(C * 4, "flags");
    device.queue.writeBuffer(flags, 0, new Uint32Array(C).fill(1));
    this.statsBuf = buf(16, "stats");
    this.statsRead = [0, 1, 2].map((i) =>
      device.createBuffer({ label: `twofluid/statsRead${i}`, size: 16 + 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
    );
    this.statsBusy = this.statsRead.map(() => false);

    const P = this.uniform;
    const k = (key: string, src: string, bufs: GPUBuffer[]) => pc.bind(pc.getPipeline(`twofluid/${key}`, src), [P, ...bufs], key);
    this.k = {
      advectAir: k("advectAir", advectAirSource(), [this.ua, this.uaTmp]),
      advect: k("advect", advectParticlesSource(), [this.usNew, this.positions, this.velocities]),
      clear: k("clear", clearSource(), [cellAcc, faceAcc]),
      splat: k("splat", splatSource(), [this.positions, this.velocities, cellAcc, faceAcc]),
      faceVel: k("faceVel", faceVelocitySource(), [faceAcc, extA]),
      extAB: k("extAB", extrapolateSource(), [extA, extB]),
      extBA: k("extBA", extrapolateSource(), [extB, extA]),
      submerged: k("submerged", submergedVelocitySource(), [extB, this.ua, usOld]),
      closed: k("closed", fractionClosedSource(), [cellAcc, closed]),
      fraction: k("fraction", fractionSource(), [cellAcc, closed, this.phi]),
      dispersed: k("dispersed", dispersedSource(), [this.positions, this.velocities, this.phi, cellAcc, this.radii]),
      cellClosure: k("cellClosure", cellClosureSource(), [this.phi, cellAcc, this.ua, usOld, closure, slipC]),
      faceSolve: k("faceSolve", faceSolveSource(), [closure, slipC, this.ua, usOld, coef, flux, beta]),
      rhs: k("rhs", rhsSource(), [flux, beta, rhs]),
      project: k("project", projectSource(), [this.pressureField, coef, closure, this.usNew, this.ua]),
      g2p: k("g2p", g2pSource(), [this.positions, this.velocities, usOld, this.usNew]),
      stats: k("stats", statsSource(), [this.positions, this.velocities, this.ua, this.statsBuf]),
    };
    this.poisson = new GridPoissonSolver(
      device,
      pc,
      dims,
      { beta, flags, rhs, x: this.pressureField },
      {
        preconditioner: "multigrid",
        maxIterations: this.params.pressureIterations,
        relativeRz: this.params.pressureRz,
        singular: openMask(this.params.openSides) === 0,
        label: "twofluid/pressure",
      },
    );
  }

  get numParticles(): number {
    return Math.min(this.written, this.capacity);
  }

  /** Appends particles: positions (x, y, z, V) and velocities (vx, vy, vz, tag; tag -1 = moves
   * with its own velocity on its first step), four floats each, and optionally each one's
   * drag radius (default: the sphere of volume V). Every V must be <= h^3. */
  spawn(positions: Float32Array, velocities: Float32Array, radii?: Float32Array): void {
    let n = positions.length / 4;
    if (!radii) {
      radii = new Float32Array(n);
      for (let i = 0; i < n; i++) radii[i] = Math.cbrt((3 * positions[i * 4 + 3]!) / (4 * Math.PI));
    }
    for (let i = 0; i < n; i++) {
      if (positions[i * 4 + 3]! > this.h ** 3 * (1 + 1e-6)) throw new Error(`TwoFluidSolver.spawn: particle volume ${positions[i * 4 + 3]} exceeds h^3`);
    }
    let src = 0;
    while (n > 0) {
      const room = Math.min(n, this.capacity - this.head);
      this.device.queue.writeBuffer(this.positions, this.head * 16, positions as Float32Array<ArrayBuffer>, src * 4, room * 4);
      this.device.queue.writeBuffer(this.velocities, this.head * 16, velocities as Float32Array<ArrayBuffer>, src * 4, room * 4);
      this.device.queue.writeBuffer(this.radii, this.head * 4, radii as Float32Array<ArrayBuffer>, src, room);
      this.head = (this.head + room) % this.capacity;
      this.written += room;
      src += room;
      n -= room;
    }
  }

  /** The next step's length from the last measured max speed (CFL), capped at dtMax. */
  chooseDt(): number {
    const v = Math.max(this.stats.maxSpeed, Math.abs(this.nozzle[3]) * 1.4, 1e-6);
    return Math.min(this.params.dtMax, (this.params.cfl * this.h) / v);
  }

  private packParams(dt: number): ArrayBuffer {
    const u = new Uint32Array(this.paramScratch);
    const f = new Float32Array(this.paramScratch);
    const p = this.params;
    const [nx, ny, nz] = this.dims;
    u[0] = nx;
    u[1] = ny;
    u[2] = nz;
    u[3] = this.numParticles;
    f.set([this.h, dt, p.rhoS, p.rhoA, p.mu, p.gravity, p.phiR, p.phiUR, p.gammaDt, p.psiR, p.psiNL, p.psiVM, p.flip, ny * this.h], 4);
    u[18] = openMask(p.openSides);
    u[19] = p.drag === "paper" ? 0 : 1;
    f.set(this.nozzle, 20);
    u[24] = (nx + 1) * ny * nz;
    u[25] = u[24] + nx * (ny + 1) * nz;
    u[26] = this.numFaces;
    u[27] = this.numCells;
    return this.paramScratch;
  }

  /** One step of length dt (its own command buffer, so the uniforms are this step's). With
   * `withStats`, also measures max speed / particle counts (read back without blocking). */
  step(dt: number, withStats = false): void {
    const { device, pc, k } = this;
    device.queue.writeBuffer(this.uniform, 0, this.packParams(dt));
    const enc = device.createCommandEncoder({ label: "twofluid/step" });
    let pass = enc.beginComputePass({ label: "twofluid/advect air" });
    const F = this.numFaces;
    const C = this.numCells;
    const N = Math.max(1, this.numParticles);
    pc.runLinear(pass, k.advectAir!, F, WG);
    pass.end();
    enc.copyBufferToBuffer(this.uaTmp, 0, this.ua, 0, F * 4);
    pass = enc.beginComputePass({ label: "twofluid/step" });
    pc.runLinear(pass, k.advect!, N, WG);
    pc.runLinear(pass, k.clear!, Math.max(3 * C, 2 * F), WG);
    pc.runLinear(pass, k.splat!, N, WG);
    pc.runLinear(pass, k.faceVel!, F, WG);
    pc.runLinear(pass, k.extAB!, F, WG);
    pc.runLinear(pass, k.extBA!, F, WG);
    pc.runLinear(pass, k.extAB!, F, WG);
    pc.runLinear(pass, k.submerged!, F, WG);
    pc.runLinear(pass, k.closed!, C, WG);
    pc.runLinear(pass, k.fraction!, C, WG);
    pc.runLinear(pass, k.dispersed!, N, WG);
    pc.runLinear(pass, k.cellClosure!, C, WG);
    pc.runLinear(pass, k.faceSolve!, F, WG);
    pc.runLinear(pass, k.rhs!, C, WG);
    this.poisson.encode(pass);
    pc.runLinear(pass, k.project!, F, WG);
    pc.runLinear(pass, k.g2p!, N, WG);
    pass.end();
    if (withStats) this.encodeStats(enc);
    device.queue.submit([enc.finish()]);
    this.time += dt;
    this.steps++;
  }

  private encodeStats(enc: GPUCommandEncoder): void {
    const slot = this.statsBusy.findIndex((b) => !b);
    if (slot < 0) return;
    enc.clearBuffer(this.statsBuf);
    const pass = enc.beginComputePass({ label: "twofluid/stats" });
    this.pc.runLinear(pass, this.k.stats!, Math.max(this.numParticles, this.numFaces), WG);
    pass.end();
    const read = this.statsRead[slot]!;
    enc.copyBufferToBuffer(this.statsBuf, 0, read, 0, 16);
    enc.copyBufferToBuffer(this.poisson.scalars, POISSON_SCALAR.ITERATIONS * 4, read, 16, 4);
    this.statsBusy[slot] = true;
    const order = this.statsNext++;
    queueMicrotask(() => {
      read.mapAsync(GPUMapMode.READ).then(
        () => {
          const u = new Uint32Array(read.getMappedRange().slice(0));
          read.unmap();
          this.statsBusy[slot] = false;
          if (order < this.latestStats) return;
          this.latestStats = order;
          const f = new Float32Array(u.buffer);
          this.stats = { maxSpeed: f[0]!, live: u[1]!, dispersed: u[2]!, pressureIterations: f[4]! };
        },
        () => {
          this.statsBusy[slot] = false;
        },
      );
    });
  }
  private latestStats = -1;

  /** Waits for the GPU and the latest stats (scripts; the live loop never blocks). */
  async settle(): Promise<TwoFluidStats> {
    const enc = this.device.createCommandEncoder();
    this.encodeStats(enc);
    this.device.queue.submit([enc.finish()]);
    await this.device.queue.onSubmittedWorkDone();
    for (let i = 0; i < 100 && this.statsBusy.some((b) => b); i++) await new Promise((r) => setTimeout(r, 1));
    return this.stats;
  }

  /** Copies a buffer's first `bytes` back (scripts and tests). */
  async read(buffer: GPUBuffer, bytes: number): Promise<ArrayBuffer> {
    const tmp = this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(buffer, 0, tmp, 0, bytes);
    this.device.queue.submit([enc.finish()]);
    await tmp.mapAsync(GPUMapMode.READ);
    const out = tmp.getMappedRange().slice(0);
    tmp.unmap();
    tmp.destroy();
    return out;
  }

  destroy(): void {
    this.poisson.destroy?.();
    for (const b of this.owned) b.destroy();
    for (const b of this.statsRead) b.destroy();
  }
}

/** Particle volume and drag radius for spacing d (per_cell = h / d). */
export function particleVolume(d: number): number {
  return d * d * d;
}

/** Fills the box [lo, hi) with particles at spacing d (jittered by +-jitter d), at rest. */
export function boxParticles(lo: number[], hi: number[], d: number, jitter = 0, seed = 1): { positions: Float32Array; velocities: Float32Array } {
  const n = [0, 1, 2].map((a) => Math.max(0, Math.floor((hi[a]! - lo[a]!) / d + 1e-9)));
  const count = n[0]! * n[1]! * n[2]!;
  const positions = new Float32Array(count * 4);
  const velocities = new Float32Array(count * 4);
  let s = seed >>> 0 || 1;
  const rand = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1;
  let q = 0;
  for (let i = 0; i < n[0]!; i++)
    for (let j = 0; j < n[1]!; j++)
      for (let kk = 0; kk < n[2]!; kk++) {
        positions[q * 4] = lo[0]! + (i + 0.5) * d + rand() * jitter * d;
        positions[q * 4 + 1] = lo[1]! + (j + 0.5) * d + rand() * jitter * d;
        positions[q * 4 + 2] = lo[2]! + (kk + 0.5) * d + rand() * jitter * d;
        positions[q * 4 + 3] = d * d * d;
        q++;
      }
  return { positions, velocities };
}

/**
 * A round inflow through the x- wall centred at (y, z) (nozzle() in twofluid3d.py): sets the
 * solver's nozzle (the wall faces inside the disc move at speed(t), both phases) and spawns
 * the water that came in, at spacing h / perCell, tagged to move with its own velocity on
 * its first step.
 */
export class Nozzle {
  private carry = 0;
  private seed = 7;
  constructor(
    readonly y: number,
    readonly z: number,
    readonly radius: number,
    readonly speed: (t: number) => number,
    readonly perCell = 2,
  ) {}

  emit(sim: TwoFluidSolver, dt: number): void {
    const U = this.speed(sim.time);
    sim.nozzle = [this.y, this.z, this.radius, U];
    if (U <= 0) return;
    const h = sim.h;
    const d = h / this.perCell;
    this.carry += U * dt;
    const cols = Math.floor(this.carry / d);
    if (cols === 0) return;
    this.carry -= cols * d;
    const [, ny, nz] = sim.dims;
    const pts: number[] = [];
    const rand = () => ((this.seed = (this.seed * 1664525 + 1013904223) >>> 0) / 4294967296) - 0.5;
    for (let j = 0; j < ny; j++)
      for (let kk = 0; kk < nz; kk++) {
        const yc = (j + 0.5) * h;
        const zc = (kk + 0.5) * h;
        if ((yc - this.y) ** 2 + (zc - this.z) ** 2 >= this.radius ** 2) continue;
        for (let c = 0; c < cols; c++)
          for (let sy = 0; sy < this.perCell; sy++)
            for (let sz = 0; sz < this.perCell; sz++) {
              const x = (cols - 1 - c + 0.5) * d + this.carry;
              pts.push(
                x + rand() * 0.1 * d,
                yc + (sy + 0.5) * d - 0.5 * h + rand() * 0.1 * d,
                zc + (sz + 0.5) * d - 0.5 * h + rand() * 0.1 * d,
                d * d * d,
              );
            }
      }
    const n = pts.length / 4;
    const vel = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) vel.set([U, 0, 0, -1], i * 4);
    sim.spawn(new Float32Array(pts), vel);
  }
}
