import { measureGpuSamples } from "./bench.js";
import { summarize, type SampleStats } from "./bench-stats.js";
import { createStorageBuffer, readBuffers } from "./buffers.js";
import { PipelineCache } from "./pipeline.js";
import { GridPoissonSolver, type GridPoissonOptions, type Preconditioner } from "./poisson.js";
import { relativeResidual, type Dims, type Level } from "./poisson-reference.js";

/** One pressure-style Poisson problem, as plain arrays (see GridPoissonSolver for the layout).
 * Synthetic (poisson-reference.ts's syntheticProblem) or captured from a real solver. */
export interface PoissonProblem {
  name: string;
  dims: Dims;
  beta: Float32Array;
  /** Bit 0 = unknown; other bits ignored (a solver's own cell-type field works as is). */
  flags: ArrayLike<number>;
  rhs: Float32Array;
  /** Initial guess (a solver's warm start); zero if omitted. */
  x0?: Float32Array;
  singular: boolean;
}

export interface PoissonBenchOptions {
  preconditioner?: Preconditioner;
  /** The iteration count to time (what the application runs per solve). */
  maxIterations: number;
  samples?: number;
  /** Iteration counts at which to measure the true residual (default: a spread up to 2x maxIterations). */
  sweep?: number[];
  /** Other solver options (e.g. tailCells), to compare settings. */
  solver?: Partial<GridPoissonOptions>;
}

export interface PoissonBenchResult {
  name: string;
  dims: Dims;
  unknowns: number;
  levels: number;
  maxIterations: number;
  /** GPU dispatches encoded per solve -- exact, noise-free, and what a launch-bound solve's
   * time mostly tracks. */
  dispatches: number;
  /** GPU time per solve, ms. */
  timing: SampleStats;
  /** True relative residual ||b - Ax|| / ||b|| (float64, on the CPU) after maxIterations. */
  residual: number;
  /** The same at other iteration counts: how fast it converges, and where it stops helping. */
  sweep: { iterations: number; residual: number }[];
}

/** Counts what `encode` would record, without a GPU. */
function countDispatches(encode: (pass: GPUComputePassEncoder) => void): number {
  let count = 0;
  const pass = {
    setPipeline() {},
    setBindGroup() {},
    dispatchWorkgroups() {
      count++;
    },
    dispatchWorkgroupsIndirect() {
      count++;
    },
  } as unknown as GPUComputePassEncoder;
  encode(pass);
  return count;
}

/**
 * GridPoissonSolver set up on one problem, ready to be timed and checked repeatedly -- the
 * building block for interleaved comparisons (several problems x solver settings measured in
 * alternating rounds within one process, so GPU clock and load drift hit them all alike).
 * Works in a browser and in Node (see the kit's bench/node-gpu.mjs). Needs "timestamp-query".
 */
export class PoissonBenchCase {
  readonly unknowns: number;
  readonly levels: number;
  /** GPU dispatches per solve at the configured iteration count. */
  readonly dispatches: number;
  private readonly samples: number[] = [];

  private constructor(
    private readonly device: GPUDevice,
    readonly problem: PoissonProblem,
    readonly options: PoissonBenchOptions,
    private readonly solver: GridPoissonSolver,
    private readonly buffers: { beta: GPUBuffer; flags: GPUBuffer; rhs: GPUBuffer; x: GPUBuffer },
    private readonly level: Level,
  ) {
    this.unknowns = level.flags.reduce((sum, f) => sum + f, 0);
    this.levels = solver.levelCount;
    this.dispatches = countDispatches((pass) => solver.encode(pass));
  }

  static create(device: GPUDevice, problem: PoissonProblem, options: PoissonBenchOptions): PoissonBenchCase {
    const { dims } = problem;
    const numCells = dims[0] * dims[1] * dims[2];
    const flags = Uint32Array.from({ length: numCells }, (_, i) => problem.flags[i]! >>> 0);
    const buffers = {
      beta: createStorageBuffer(device, problem.beta.byteLength, 0, `${problem.name}/beta`),
      flags: createStorageBuffer(device, flags.byteLength, 0, `${problem.name}/flags`),
      rhs: createStorageBuffer(device, numCells * 4, 0, `${problem.name}/rhs`),
      x: createStorageBuffer(device, numCells * 4, 0, `${problem.name}/x`),
    };
    device.queue.writeBuffer(buffers.beta, 0, problem.beta as Float32Array<ArrayBuffer>);
    device.queue.writeBuffer(buffers.flags, 0, flags);
    const solver = new GridPoissonSolver(device, new PipelineCache(device), dims, buffers, {
      ...options.solver,
      preconditioner: options.preconditioner ?? "multigrid",
      maxIterations: options.maxIterations,
      singular: problem.singular,
      label: problem.name,
    });
    const level: Level = { dims, beta: problem.beta, flags: Uint8Array.from(flags, (f) => f & 1) };
    return new PoissonBenchCase(device, problem, options, solver, buffers, level);
  }

  /** Encodes and submits one solve from the problem's initial state (the solve modifies rhs
   * and x in place, so both are re-uploaded first). */
  private solveOnce(iterations: number, timestampWrites?: GPUComputePassTimestampWrites): void {
    const { device, problem, buffers } = this;
    device.queue.writeBuffer(buffers.rhs, 0, problem.rhs as Float32Array<ArrayBuffer>);
    device.queue.writeBuffer(buffers.x, 0, (problem.x0 ?? new Float32Array(problem.rhs.length)) as Float32Array<ArrayBuffer>);
    this.solver.maxIterations = iterations;
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass({ timestampWrites });
    this.solver.encode(pass);
    pass.end();
    device.queue.submit([encoder.finish()]);
  }

  /** True relative residual (float64, CPU) after `iterations` (default: the configured count). */
  async residualAt(iterations = this.options.maxIterations): Promise<number> {
    this.solveOnce(iterations);
    const [solution] = await readBuffers(this.device, [{ buffer: this.buffers.x, byteLength: this.problem.rhs.length * 4 }]);
    return relativeResidual(this.level, this.problem.rhs, solution!, this.problem.singular);
  }

  /** Residual across iteration counts: how fast it converges, and where it stops helping. */
  async sweep(counts?: number[]): Promise<{ iterations: number; residual: number }[]> {
    const m = this.options.maxIterations;
    const list = counts ?? [...new Set([0, 2, 4, 6, 8, 10, 12, 16, 20, 24, 30, 40, m, 2 * m])].sort((a, b) => a - b);
    const out = [];
    for (const iterations of list) out.push({ iterations, residual: await this.residualAt(iterations) });
    return out;
  }

  /** Times `count` more solves at the configured iteration count; returns all samples so far (ms). */
  async measure(count: number, warmupMs = 300): Promise<number[]> {
    const raw = await measureGpuSamples(this.device, {
      samples: count,
      warmupMs,
      warmup: 2,
      sample: (profiler) => this.solveOnce(this.options.maxIterations, profiler.timestampWrites("solve")),
    });
    this.samples.push(...raw.solve!);
    return this.samples;
  }

  get timing(): SampleStats {
    return summarize(this.samples);
  }

  destroy(): void {
    this.solver.destroy();
    for (const b of Object.values(this.buffers)) b.destroy();
  }
}

/** Times GridPoissonSolver on `problem` in isolation and measures what the time buys (a
 * one-case convenience over PoissonBenchCase). */
export async function benchmarkPoisson(device: GPUDevice, problem: PoissonProblem, options: PoissonBenchOptions): Promise<PoissonBenchResult> {
  const c = PoissonBenchCase.create(device, problem, options);
  try {
    const sweep = await c.sweep(options.sweep);
    const residual = await c.residualAt();
    // A fresh process on an idle GPU starts at standby clocks and ramps over ~a second.
    await c.measure(options.samples ?? 30, 1500);
    return { name: problem.name, dims: problem.dims, unknowns: c.unknowns, levels: c.levels, maxIterations: options.maxIterations, dispatches: c.dispatches, timing: c.timing, residual, sweep };
  } finally {
    c.destroy();
  }
}
