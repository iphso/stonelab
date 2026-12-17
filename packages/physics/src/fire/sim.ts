// A fire simulation as one Sim (stack/sim.ts): the gas solver, the sparks and water spray it
// carries, and the surface map its ground writes into. What a host world schedules and places,
// and what @stonelab/render's FireRenderer draws.
//
// Sparks, spray and the surface map step at the end of each solver step, in the last slice: a
// step spread over frames moves them once, by the solver's dt, after the gas they ride.
//
// A FireSim may carry a nested child (nest.ts): a finer window inside it, stepped after it in the
// same scheduled step (its slices follow the parent's), then coupled -- the child's rim relaxed to
// the parent, the parent's covered cells restricted from the child.
import { StagedWrites } from "webgpu-compute-kit";
import { computePipeline } from "../stack/pipelines.js";
import type { Domain, Field, Sim } from "../stack/sim.js";
import { SURFACE_CELL, SURFACE_TEXELS, type SurfaceMap } from "../stack/surface.js";
import { FireSolver, STEP_SLICES, type FireSolverOptions } from "./solver.js";
import { Nest } from "./nest.js";
import { Sparks } from "./sparks.js";
import { WaterSpray } from "./water.js";
import { frontUpdateSource, worldUpdateSource } from "./world-ground.js";

export interface FireSimOptions extends Omit<FireSolverOptions, "surface"> {
  /** The world's surface map this fire writes its ground into (shared across window moves). */
  surface: SurfaceMap;
}

export class FireSim implements Sim {
  readonly label = "fire";
  /** The parent's slices, then the child's (change it only at a step boundary: Scheduled.replace). */
  get slices(): number { return STEP_SLICES * (this.nested ? 2 : 1); }
  /** A finer window nested inside this one, and its coupling (setChild). */
  private nested: { sim: FireSim; nest: Nest } | null = null;
  get child(): FireSim | null { return this.nested?.sim ?? null; }
  get nest(): Nest | null { return this.nested?.nest ?? null; }
  readonly sparks: Sparks;
  readonly spray: WaterSpray;
  readonly fields: Record<string, Field>;
  private readonly surfacePipeline: GPUComputePipeline;
  private readonly surfaceGroup: GPUBindGroup;
  private readonly windowUniform: GPUBuffer;
  /** The window's columns into the surface front (world-ground.ts frontUpdateSource): texels covered. */
  private readonly frontPipeline: GPUComputePipeline;
  private readonly frontGroup: GPUBindGroup;
  private readonly frontUniform: GPUBuffer;
  private readonly frontTexels: [number, number];
  private stepDt = 1 / 60;
  /** Per-step uniform uploads as copies in the encoder (two steps may share one). */
  private readonly staged: StagedWrites;

  private constructor(
    readonly device: GPUDevice,
    readonly solver: FireSolver,
    readonly surface: SurfaceMap,
  ) {
    this.staged = new StagedWrites(device, 16384, "fire step uploads");
    solver.staged = this.staged;
    this.sparks = new Sparks(device, solver);
    this.spray = new WaterSpray(device, solver);
    const [nx, , nz] = solver.grid.dims;
    this.windowUniform = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "fire window" });
    device.queue.writeBuffer(this.windowUniform, 0, new Float32Array([...solver.origin, 0, nx, nz, solver.grid.dx, 0]));
    this.surfacePipeline = computePipeline(device, worldUpdateSource(), "fire surface");
    this.surfaceGroup = device.createBindGroup({
      layout: this.surfacePipeline.getBindGroupLayout(0),
      entries: [this.windowUniform, solver.buffers.ground, surface.buffer].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    // the window's corner texel and its offset into it, in doubles (world coordinates run far past f32)
    const o = solver.origin, dx = solver.grid.dx, t0 = [Math.floor(o[0] / SURFACE_CELL), Math.floor(o[2] / SURFACE_CELL)];
    this.frontUniform = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "fire front texels" });
    const tu = new ArrayBuffer(48);
    new Int32Array(tu, 0, 2).set(t0.map((t) => ((t % SURFACE_TEXELS) + SURFACE_TEXELS) % SURFACE_TEXELS));
    new Float32Array(tu, 16, 2).set([o[0] - t0[0]! * SURFACE_CELL, o[2] - t0[1]! * SURFACE_CELL]);
    new Float32Array(tu, 32, 3).set([nx, nz, dx]);
    device.queue.writeBuffer(this.frontUniform, 0, tu);
    this.frontTexels = [Math.ceil((nx * dx) / SURFACE_CELL) + 1, Math.ceil((nz * dx) / SURFACE_CELL) + 1];
    this.frontPipeline = computePipeline(device, frontUpdateSource(), "fire front");
    this.frontGroup = device.createBindGroup({
      layout: this.frontPipeline.getBindGroupLayout(0),
      entries: [this.frontUniform, solver.buffers.ground, surface.front].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    const b = solver.buffers, cells = solver.grid.cells;
    this.fields = {
      gas: { buffer: b.q, layout: "cell", stride: 4, channels: ["temperature K", "fuel gas", "smoke", "steam kg/m^3"], count: cells },
      oxygen: { buffer: b.q2, layout: "cell", stride: 4, channels: ["oxygen (1 = air)", "", "", ""], count: cells },
      velocity: { buffer: b.velocity, layout: "faces", stride: 1, channels: ["m/s"] },
      reaction: { buffer: b.reaction, layout: "cell", stride: 2, channels: ["burn rate fuel/s", "radiated W/m^3"], count: cells },
      ground: { buffer: b.ground, layout: "column", stride: 4, channels: ["standing water kg/m^2", "bed temperature K", "fuel load kg/m^2", "bed heat capacity J/m^2K"] },
      sparks: { buffer: this.sparks.particles, layout: "particles", stride: 8, channels: ["position cells", "age s", "velocity m/s", "temperature K"], count: this.sparks.count },
      spray: { buffer: this.spray.parcels, layout: "particles", stride: 12, channels: ["position m", "age s", "velocity m/s", "", "mass", "", "radius m", ""], count: this.spray.count },
    };
  }

  static async create(device: GPUDevice, options: FireSimOptions): Promise<FireSim> {
    return new FireSim(device, await FireSolver.create(device, options), options.surface);
  }

  get time(): number { return this.solver.time; }
  get activeFraction(): number { return this.solver.activeFraction; }
  get domain(): Domain {
    const g = this.solver.grid;
    return { origin: this.solver.origin, dx: g.dx, dims: g.dims };
  }

  beginStep(encoder: GPUCommandEncoder, dt: number): void {
    this.stepDt = dt;
    this.solver.beginStep(encoder, dt);
  }

  /** Nests `child` (built at the same dt, its scene laid) inside this window: it starts from this
   * one's state when `prolong` (a new child), or keeps its own (one carried over from the window this
   * one replaced). null removes it (the caller destroys it). Call between steps, then Scheduled.replace. */
  setChild(child: FireSim | null, encoder?: GPUCommandEncoder, prolong = false): void {
    this.nested?.nest.destroy();
    this.nested = null;
    this.sparks.except = null;
    if (!child) return;
    // the child throws the sparks over its ground
    const c = child.solver;
    this.sparks.except = { lo: [c.origin[0], c.origin[2]], hi: [c.origin[0] + c.grid.size[0], c.origin[2] + c.grid.size[2]] };
    const nest = new Nest(this.device, this.solver, child.solver);
    // the child shares the parent's scripted sources and parameters (a host sets them on the parent)
    (child.solver as { emitters: unknown }).emitters = this.solver.emitters;
    (child.solver as { params: unknown }).params = this.solver.params;
    child.solver.time = this.solver.time;
    if (prolong && encoder) nest.prolong(encoder);
    this.nested = { sim: child, nest };
  }

  encodeSlice(encoder: GPUCommandEncoder, slice: number, timestampWrites?: GPUComputePassTimestampWrites): void {
    if (slice >= STEP_SLICES) {
      // the child's step, after the parent's; then the coupling
      const n = this.nested!, s = slice - STEP_SLICES;
      if (s === 0) n.sim.beginStep(encoder, this.stepDt);
      n.sim.encodeSlice(encoder, s, timestampWrites);
      if (s === STEP_SLICES - 1) {
        const pass = encoder.beginComputePass({ label: "fire nest couple" });
        n.nest.couple(pass);
        pass.end();
      }
      return;
    }
    if (slice < STEP_SLICES - 1) return this.solver.encodeSlice(encoder, slice, timestampWrites);
    // the last slice: the fire, then what rides on the gas (one timer across both passes)
    const tw = timestampWrites;
    this.solver.encodeSlice(encoder, slice, tw?.beginningOfPassWriteIndex !== undefined ? { querySet: tw.querySet, beginningOfPassWriteIndex: tw.beginningOfPassWriteIndex } : undefined);
    this.sparks.stage(encoder, this.stepDt, this.staged);
    this.spray.stage(encoder, this.stepDt, this.staged);
    const pass = encoder.beginComputePass({ label: "fire carried", ...(tw?.endOfPassWriteIndex !== undefined ? { timestampWrites: { querySet: tw.querySet, endOfPassWriteIndex: tw.endOfPassWriteIndex } } : {}) });
    this.sparks.dispatch(pass);
    this.spray.dispatch(pass);
    const [nx, , nz] = this.solver.grid.dims;
    pass.setPipeline(this.surfacePipeline);
    pass.setBindGroup(0, this.surfaceGroup);
    pass.dispatchWorkgroups(Math.ceil(nx / 8), Math.ceil(nz / 8));
    // (a window gated by the front follows it: it doesn't mark it -- its columns cool as the coarse fuel burns
    // down, and marked the front's newly lit texels out)
    if (!this.solver.gated) {
      pass.setPipeline(this.frontPipeline);
      pass.setBindGroup(0, this.frontGroup);
      pass.dispatchWorkgroups(Math.ceil(this.frontTexels[0] / 8), Math.ceil(this.frontTexels[1] / 8));
    }
    pass.end();
  }

  /** A whole step in one go (offline scripts). */
  step(encoder: GPUCommandEncoder, dt: number): void {
    this.beginStep(encoder, dt);
    for (let i = 0; i < this.slices; i++) this.encodeSlice(encoder, i);
    this.beforeSubmit();
  }

  /** The step's uploads, staged on the frame's encoder (see FireSolver.put): upload them. */
  beforeSubmit(): void {
    this.staged.flush();
    this.nested?.sim.beforeSubmit();
  }

  /** Resets the solver and empties the sparks and spray (a scene reload). */
  reset(): void {
    this.solver.reset();
    this.sparks.reset();
    this.spray.reset();
  }

  destroy(): void {
    this.nested?.nest.destroy();
    this.staged.destroy();
    this.sparks.destroy();
    this.spray.destroy();
    this.windowUniform.destroy();
    this.frontUniform.destroy();
    this.solver.destroy();
  }
}
