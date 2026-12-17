// FdtdSolver: Maxwell's equations on a Yee grid in a PEC box, live on the GPU, as a Sim.
//
// What it is for: seeing and steering fields interactively (a source you move, a frequency you
// sweep, a resonance ringing up) and coupling the field's loss into HeatSolver live. StoneLab's
// validated EM (Meep, openEMS, Palace in src/stonelab/em) stays the reference; this solver is
// checked against the same closed forms (test/em) and against its own CPU twin.
//
// Time. A Yee step at millimetre cells is ~10 ps, so EM time cannot run at the scheduler's
// wall-clock rate: `stepsPerSecond` EM steps run per second of scheduler time (`time` is EM
// seconds). Many steps go into one compute pass; the source's phase lives in a GPU-side clock,
// so no uniform changes between them.
import { computePipeline } from "../stack/pipelines.js";
import type { Domain, Field, Sim, Vec3 } from "../stack/sim.js";
import type { Dims } from "../grid/grid.js";
import { cellThreads, dispatchGrid, murSource, nodeThreads, updateESource, updateHSource, volumeSource, WORKGROUP, type Workgroup } from "./fdtd-wgsl.js";
import { cellCount, liveEdge, MU0, murFactor, nodeCount, stableDt, yeeCoefficients, type YeeBoundary, type YeeMaterials } from "./yee.js";

export interface FdtdSource {
  /** the driven E edge: its node (yee.ts layout) and component (0 x, 1 y, 2 z); with `plane`,
   * every live edge of that component in the plane z = plane (a current sheet: with periodic x
   * and y, a plane wave each way along z), and `node` is ignored */
  node: number;
  plane?: number;
  component: 0 | 1 | 2;
  /** Hz */
  frequency: number;
  waveform: "continuous" | "pulse" | "off";
  /** V/m added to the edge per step at full drive (fields scale linearly with it) */
  amplitude?: number;
  /** continuous: periods to ramp in over (smoothstep), default 20 */
  rampPeriods?: number;
  /** pulse: 1/e half-width in periods, default 4 */
  pulseWidthPeriods?: number;
}

export interface FdtdOptions {
  dims: Dims;
  /** cell side, m */
  dx: number;
  /** where the box sits in the host's world, m */
  origin?: Vec3;
  materials: YeeMaterials;
  /** what each pair of faces is (yee.ts YeeBoundary), default all PEC. An absorbing z face's
   * Mur factor is set from the permittivity of its cell layer when the solver is made. */
  boundary?: YeeBoundary;
  /** fraction of the Courant limit, default 0.99 */
  courant?: number;
  /** EM steps per second of scheduler time (Sim.beginStep's dt), default 6000 */
  stepsPerSecond?: number;
  /** the running mean of E^2 spans about this many source periods, default 8 */
  averagePeriods?: number;
  source?: FdtdSource;
  /** samples the spectrum probe keeps (a ring, newest last), default 65536 */
  probeLength?: number;
  /** the kernels' workgroup shape, for tuning on a new GPU (default fdtd-wgsl.ts WORKGROUP) */
  workgroup?: Workgroup;
}

/** The spectrum probe's record: E.(component) at `node`, one sample per step, oldest first. */
export interface ProbeRecord {
  samples: Float32Array;
  /** EM time step, s */
  dt: number;
  /** the step the last sample was taken at */
  lastStep: number;
}

/** Which cell-centred volume `currentBuffer` (what VolumeRenderer draws) is: rms |E|, or one
 * instantaneous E component. Both are computed every step batch. */
export type FieldVolume = { mode: "rms" } | { mode: "component"; component: 0 | 1 | 2 };

const PARAMS_BYTES = 64;

export class FdtdSolver implements Sim {
  readonly label = "em";
  readonly slices = 1;
  readonly activeFraction = 1;
  /** EM time step, s */
  readonly dt: number;
  readonly dims: Dims;
  readonly dx: number;
  readonly origin: Vec3;
  /** E's update coefficients (yee.ts): which edges are live, what each material does */
  coefficients: Float32Array;
  readonly fields: Readonly<Record<string, Field>>;
  readonly boundary: YeeBoundary;
  /** EM steps per second of scheduler time */
  stepsPerSecond: number;
  /** steps taken since the last reset */
  steps = 0;

  private source: FdtdSource | null = null;
  private averagePeriods: number;
  private volumeMode: FieldVolume = { mode: "rms" };
  private pending = 0;
  private carry = 0;
  private reading = false;
  private readingProbe = false;
  private readingNodes = false;
  private nodeStaging: GPUBuffer | null = null;
  private probe: { node: number; component: 0 | 1 | 2 } = { node: 0, component: 0 };
  readonly probeLength: number;
  private readonly buffers: {
    e: GPUBuffer; h: GPUBuffer; coefficients: GPUBuffer; meanSquare: GPUBuffer; clock: GPUBuffer; rms: GPUBuffer; component: GPUBuffer;
    probe: GPUBuffer; params: GPUBuffer; staging: GPUBuffer; probeStaging: GPUBuffer; clockStaging: GPUBuffer;
    murBefore: GPUBuffer | null;
  };
  private readonly kernels: { h: [GPUComputePipeline, GPUBindGroup]; e: [GPUComputePipeline, GPUBindGroup]; volume: [GPUComputePipeline, GPUBindGroup]; mur: [GPUComputePipeline, GPUBindGroup] | null };
  private readonly faceGroups: [number, number, number];
  private readonly nodeGroups: [number, number, number];
  private readonly cellGroups: [number, number, number];

  constructor(
    readonly device: GPUDevice,
    options: FdtdOptions,
  ) {
    const { dims, dx } = options;
    if (dims.some((n) => !Number.isInteger(n) || n < 2)) throw new Error(`FdtdSolver needs at least 2 cells per axis, got ${dims.join(" x ")}`);
    if (!(dx > 0)) throw new Error(`dx must be positive, got ${dx}`);
    this.dims = dims;
    this.dx = dx;
    this.origin = options.origin ?? [0, 0, 0];
    this.dt = stableDt(dx, options.courant ?? 0.99);
    this.stepsPerSecond = options.stepsPerSecond ?? 6000;
    this.averagePeriods = options.averagePeriods ?? 8;
    this.boundary = options.boundary ?? {};
    this.coefficients = yeeCoefficients(dims, dx, this.dt, options.materials, this.boundary);
    this.probeLength = Math.max(64, Math.floor(options.probeLength ?? 65536));
    // a probe away from the box's symmetry planes, so it hears most modes
    this.probe = { node: Math.floor((dims[0] + 1) / 3) + (dims[0] + 1) * (Math.floor((dims[1] + 1) / 3) + (dims[1] + 1) * Math.floor((dims[2] + 1) / 3)), component: 1 };

    const nodes = nodeCount(dims);
    const cells = cellCount(dims);
    const storage = (bytes: number, label: string) =>
      device.createBuffer({ label, size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.buffers = {
      e: storage(nodes * 16, "em E"),
      h: storage(nodes * 16, "em H"),
      coefficients: storage(nodes * 32, "em coefficients"),
      meanSquare: storage(nodes * 16, "em mean E^2"),
      clock: storage(16, "em clock"),
      rms: storage(cells * 4, "em rms |E|"),
      component: storage(cells * 4, "em E component"),
      probe: storage(this.probeLength * 4, "em probe"),
      params: device.createBuffer({ label: "em params", size: PARAMS_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
      staging: device.createBuffer({ label: "em readback", size: cells * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
      probeStaging: device.createBuffer({ label: "em probe readback", size: this.probeLength * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
      clockStaging: device.createBuffer({ label: "em clock readback", size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
      murBefore: this.boundary.z === "absorbing" ? storage(4 * (dims[0] + 1) * (dims[1] + 1) * 8, "em Mur faces") : null,
    };
    device.queue.writeBuffer(this.buffers.coefficients, 0, this.coefficients as Float32Array<ArrayBuffer>);

    const b = this.buffers;
    const workgroup = options.workgroup ?? WORKGROUP;
    const kernel = (code: string, label: string, buffers: GPUBuffer[]): [GPUComputePipeline, GPUBindGroup] => {
      const pipeline = computePipeline(device, code, label);
      const group = device.createBindGroup({
        label,
        layout: pipeline.getBindGroupLayout(0),
        entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
      return [pipeline, group];
    };
    this.kernels = {
      h: kernel(updateHSource(dims, workgroup, this.boundary), "em update H + clock + probe", [b.params, b.e, b.h, b.clock, b.probe, ...(b.murBefore ? [b.murBefore] : [])]),
      e: kernel(updateESource(dims, workgroup, this.boundary), "em update E", [b.params, b.e, b.h, b.coefficients, b.meanSquare, b.clock]),
      mur: b.murBefore ? kernel(murSource(dims, this.murFactors(options.materials), workgroup, this.boundary), "em Mur faces", [b.e, b.coefficients, b.murBefore]) : null,
      volume: kernel(volumeSource(dims, workgroup), "em field volumes", [b.params, b.e, b.meanSquare, b.rms, b.component]),
    };
    this.nodeGroups = dispatchGrid(nodeThreads(dims), workgroup);
    this.cellGroups = dispatchGrid(cellThreads(dims), workgroup);
    this.faceGroups = dispatchGrid([dims[0] + 1, dims[1] + 1, 1], workgroup);

    this.fields = {
      E: { buffer: b.e, layout: "nodes", stride: 4, channels: ["E.x V/m", "E.y V/m", "E.z V/m", ""], count: nodes },
      H: { buffer: b.h, layout: "nodes", stride: 4, channels: ["H.x A/m", "H.y A/m", "H.z A/m", ""], count: nodes },
      meanSquare: { buffer: b.meanSquare, layout: "nodes", stride: 4, channels: ["mean E.x^2 V^2/m^2", "mean E.y^2", "mean E.z^2", ""], count: nodes },
      rms: { buffer: b.rms, layout: "cell", stride: 1, channels: ["rms |E| V/m"], count: cells },
      component: { buffer: b.component, layout: "cell", stride: 1, channels: ["one E component, V/m (setVolume)"], count: cells },
      probe: { buffer: b.probe, layout: "particles", stride: 1, channels: ["E at the probe edge, V/m, a ring indexed by step"], count: this.probeLength },
    };
    this.reset();
    if (options.source) this.setSource(options.source);
    else this.writeParams();
  }

  // ---- what a renderer or coupling reads ----------------------------------------------------

  get nx(): number { return this.dims[0]; }
  get ny(): number { return this.dims[1]; }
  get nz(): number { return this.dims[2]; }
  /** The cell-centred field volume setVolume picked, in the shape VolumeRenderer draws. */
  get currentBuffer(): GPUBuffer { return this.volumeMode.mode === "rms" ? this.buffers.rms : this.buffers.component; }
  /** EM seconds since the last reset */
  get time(): number { return this.steps * this.dt; }
  get domain(): Domain { return { origin: this.origin, dx: this.dx, dims: this.dims }; }
  get currentSource(): FdtdSource | null { return this.source; }

  // ---- steering ---------------------------------------------------------------------------

  /** Drives one E edge; `null` turns the source off. A new source starts its ramp or pulse
   * from now; changing only the frequency or amplitude of a running continuous source does not. */
  setSource(source: FdtdSource | null): void {
    if (source) {
      if (!(source.frequency > 0)) throw new Error(`source frequency must be positive, got ${source.frequency}`);
      if (source.plane !== undefined) {
        if (!Number.isInteger(source.plane) || source.plane <= 0 || source.plane >= this.dims[2]) {
          throw new Error(`a source plane must be inside the box, 0 < plane < ${this.dims[2]}, got ${source.plane}`);
        }
      } else if (source.node < 0 || source.node >= nodeCount(this.dims) || !liveEdge(this.coefficients, source.node, source.component)) {
        throw new Error("the source edge is on a wall or in metal; pick an edge inside the dielectric");
      }
    }
    const previous = this.source;
    this.source = source;
    const restart = !source || !previous || previous.node !== source.node || previous.plane !== source.plane || previous.component !== source.component || previous.waveform !== source.waveform;
    if (restart) this.restartSource();
    this.writeParams();
  }

  /** New materials for the same grid (e.g. a conductivity that follows the drive frequency):
   * the fields keep running. A source left on a wall or in metal is turned off. */
  setMaterials(materials: YeeMaterials): void {
    this.coefficients = yeeCoefficients(this.dims, this.dx, this.dt, materials, this.boundary);
    this.device.queue.writeBuffer(this.buffers.coefficients, 0, this.coefficients as Float32Array<ArrayBuffer>);
    const s = this.source;
    if (s && s.plane === undefined && !liveEdge(this.coefficients, s.node, s.component)) this.setSource(null);
  }

  /** Starts the ramp (continuous) or fires the pulse again. */
  restartSource(): void {
    this.device.queue.writeBuffer(this.buffers.clock, 4, new Uint32Array([0]));
  }

  /** Where the spectrum probe listens: one E edge (node, component). Its ring keeps filling. */
  setProbe(node: number, component: 0 | 1 | 2): void {
    if (node < 0 || node >= nodeCount(this.dims)) throw new Error(`probe node ${node} is outside the grid`);
    this.probe = { node, component };
    this.writeParams();
  }

  get probeEdge(): { node: number; component: 0 | 1 | 2 } {
    return this.probe;
  }

  setVolume(volume: FieldVolume): void {
    this.volumeMode = volume;
    this.writeParams();
  }

  setAveragePeriods(periods: number): void {
    this.averagePeriods = Math.max(0.5, periods);
    this.writeParams();
  }

  /** Back to empty fields and step 0; the source starts again. */
  reset(): void {
    const zero = (buffer: GPUBuffer) => this.device.queue.writeBuffer(buffer, 0, new Float32Array(buffer.size / 4));
    zero(this.buffers.e);
    zero(this.buffers.h);
    zero(this.buffers.meanSquare);
    zero(this.buffers.clock);
    zero(this.buffers.rms);
    zero(this.buffers.component);
    zero(this.buffers.probe);
    if (this.buffers.murBefore) zero(this.buffers.murBefore);
    this.steps = 0;
    this.pending = 0;
    this.carry = 0;
  }

  /** The edge of component `component` nearest `position` (m, relative to the box's corner) that
   * can carry a source, or null if none is live. */
  nearestEdge(position: Vec3, component: 0 | 1 | 2): number | null {
    const [nx, ny, nz] = this.dims;
    // an edge's position: half a cell along its own axis
    const g = position.map((p, a) => p / this.dx - (a === component ? 0.5 : 0));
    const i = Math.round(g[0]!);
    const j = Math.round(g[1]!);
    const k = Math.round(g[2]!);
    let best: number | null = null;
    let bestD = Infinity;
    for (let dk = -1; dk <= 1; dk++) for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) {
      const ii = i + di, jj = j + dj, kk = k + dk;
      if (ii < 0 || jj < 0 || kk < 0 || ii > nx || jj > ny || kk > nz) continue;
      const n = ii + (nx + 1) * (jj + (ny + 1) * kk);
      if (!liveEdge(this.coefficients, n, component)) continue;
      const d = (ii - g[0]!) ** 2 + (jj - g[1]!) ** 2 + (kk - g[2]!) ** 2;
      if (d < bestD) {
        bestD = d;
        best = n;
      }
    }
    return best;
  }

  // ---- stepping ---------------------------------------------------------------------------

  beginStep(_encoder: GPUCommandEncoder, dt: number): void {
    const exact = dt * this.stepsPerSecond + this.carry;
    this.pending = Math.floor(exact);
    this.carry = exact - this.pending;
  }

  encodeSlice(encoder: GPUCommandEncoder, _slice: number, timestampWrites?: GPUComputePassTimestampWrites): void {
    const pass = encoder.beginComputePass({ label: "em steps", ...(timestampWrites ? { timestampWrites } : {}) });
    this.encodeSteps(pass, this.pending);
    pass.end();
    this.pending = 0;
  }

  /** Runs `steps` steps now, in its own submission (for pages without a Scheduler). */
  step(steps: number): void {
    const encoder = this.device.createCommandEncoder({ label: "em steps" });
    const pass = encoder.beginComputePass({ label: "em steps" });
    this.encodeSteps(pass, Math.max(0, Math.floor(steps)));
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  private encodeSteps(pass: GPUComputePassEncoder, steps: number): void {
    const { h, e, volume, mur } = this.kernels;
    const [gx, gy, gz] = this.nodeGroups;
    for (let s = 0; s < steps; s++) {
      pass.setPipeline(h[0]);
      pass.setBindGroup(0, h[1]);
      pass.dispatchWorkgroups(gx, gy, gz);
      pass.setPipeline(e[0]);
      pass.setBindGroup(0, e[1]);
      pass.dispatchWorkgroups(gx, gy, gz);
      if (mur) {
        pass.setPipeline(mur[0]);
        pass.setBindGroup(0, mur[1]);
        pass.dispatchWorkgroups(...this.faceGroups);
      }
    }
    this.steps += steps;
    pass.setPipeline(volume[0]);
    pass.setBindGroup(0, volume[1]);
    pass.dispatchWorkgroups(...this.cellGroups);
  }

  /** rms |E| per cell (V/m, the running mean), read back; null while a read is in flight. */
  readRms(): Promise<Float32Array | null> {
    return this.readCells(this.buffers.rms);
  }

  /** The instantaneous E component setVolume picked, per cell (V/m), read back; null while a
   * read is in flight. */
  readComponent(): Promise<Float32Array | null> {
    return this.readCells(this.buffers.component);
  }

  /** E and H at every node (yee.ts layout, a vec4 each), read back together; null while a read
   * is in flight. A megabyte or two for a 50 x 30 x 40 grid: for a few reads a second, not every
   * frame. em/fields.ts puts them at cell centres. */
  async readNodes(): Promise<{ e: Float32Array; h: Float32Array } | null> {
    if (this.readingNodes) return null;
    this.readingNodes = true;
    try {
      const bytes = nodeCount(this.dims) * 16;
      this.nodeStaging ??= this.device.createBuffer({ label: "em node readback", size: 2 * bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const encoder = this.device.createCommandEncoder({ label: "em node readback" });
      encoder.copyBufferToBuffer(this.buffers.e, 0, this.nodeStaging, 0, bytes);
      encoder.copyBufferToBuffer(this.buffers.h, 0, this.nodeStaging, bytes, bytes);
      this.device.queue.submit([encoder.finish()]);
      await this.nodeStaging.mapAsync(GPUMapMode.READ);
      const all = new Float32Array(this.nodeStaging.getMappedRange().slice(0));
      this.nodeStaging.unmap();
      return { e: all.subarray(0, all.length / 2), h: all.subarray(all.length / 2) };
    } finally {
      this.readingNodes = false;
    }
  }

  private async readCells(buffer: GPUBuffer): Promise<Float32Array | null> {
    if (this.reading) return null;
    this.reading = true;
    try {
      const encoder = this.device.createCommandEncoder({ label: "em readback" });
      encoder.copyBufferToBuffer(buffer, 0, this.buffers.staging, 0, this.buffers.staging.size);
      this.device.queue.submit([encoder.finish()]);
      await this.buffers.staging.mapAsync(GPUMapMode.READ);
      const values = new Float32Array(this.buffers.staging.getMappedRange().slice(0));
      this.buffers.staging.unmap();
      return values;
    } finally {
      this.reading = false;
    }
  }

  /** The probe's ring, oldest sample first (fewer than probeLength until it has filled); null
   * while a read is in flight. Independent of readRms, so the two can run at their own rates. */
  async readProbe(): Promise<ProbeRecord | null> {
    if (this.readingProbe) return null;
    this.readingProbe = true;
    try {
      const b = this.buffers;
      const encoder = this.device.createCommandEncoder({ label: "em probe readback" });
      encoder.copyBufferToBuffer(b.probe, 0, b.probeStaging, 0, b.probeStaging.size);
      encoder.copyBufferToBuffer(b.clock, 0, b.clockStaging, 0, 16);
      this.device.queue.submit([encoder.finish()]);
      await Promise.all([b.probeStaging.mapAsync(GPUMapMode.READ), b.clockStaging.mapAsync(GPUMapMode.READ)]);
      const ring = new Float32Array(b.probeStaging.getMappedRange().slice(0));
      const steps = new Uint32Array(b.clockStaging.getMappedRange().slice(0))[0]!;
      b.probeStaging.unmap();
      b.clockStaging.unmap();
      // the H update records the step before it, so the newest step's sample comes with the next
      const recorded = Math.max(0, steps - 1);
      const n = Math.min(recorded, this.probeLength);
      const samples = new Float32Array(n);
      for (let s = 0; s < n; s++) samples[s] = ring[(recorded - n + s) % this.probeLength]!;
      return { samples, dt: this.dt, lastStep: recorded - 1 };
    } finally {
      this.readingProbe = false;
    }
  }

  destroy(): void {
    for (const buffer of Object.values(this.buffers)) buffer?.destroy();
    this.nodeStaging?.destroy();
  }

  /** Mur's factor at each z face, from the mean permittivity of the cell layer there. */
  private murFactors(materials: YeeMaterials): [number, number] {
    const [nx, ny, nz] = this.dims;
    const eps = (k: number) => {
      if (typeof materials.permittivity === "number") return materials.permittivity;
      let s = 0;
      for (let c = 0; c < nx * ny; c++) s += materials.permittivity[c + nx * ny * k]!;
      return s / (nx * ny);
    };
    return [murFactor(this.dx, this.dt, eps(0)), murFactor(this.dx, this.dt, eps(nz - 1))];
  }

  private writeParams(): void {
    const s = this.source;
    const f = s?.frequency ?? 1;
    const stepsPerPeriod = 1 / (f * this.dt);
    const data = new ArrayBuffer(PARAMS_BYTES);
    const u = new Uint32Array(data);
    const v = new Float32Array(data);
    u[0] = s?.node ?? 0;
    u[1] = s?.component ?? 0;
    u[2] = !s || s.waveform === "off" ? 2 : s.waveform === "continuous" ? 0 : 1;
    u[3] = Math.round((s?.rampPeriods ?? 20) * stepsPerPeriod);
    v[4] = s?.amplitude ?? 1;
    v[5] = f * this.dt;
    const width = (s?.pulseWidthPeriods ?? 4) * stepsPerPeriod;
    v[6] = 3 * width;
    v[7] = width;
    v[8] = Math.min(1, 1 / (this.averagePeriods * stepsPerPeriod));
    v[9] = this.dt / (MU0 * this.dx);
    u[11] = this.volumeMode.mode === "component" ? this.volumeMode.component : 1;
    u[12] = this.probe.node;
    u[13] = this.probe.component;
    u[14] = this.probeLength;
    u[10] = s?.plane !== undefined ? 1 : 0;
    u[15] = s?.plane ?? 0;
    this.device.queue.writeBuffer(this.buffers.params, 0, data);
  }
}
