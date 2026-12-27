import { beforeAll, describe, expect, it } from "vitest";
import { createStorageBuffer, readBuffers } from "../../src/buffers.js";
import { requestComputeDevice } from "../../src/device.js";
import { PipelineCache } from "../../src/pipeline.js";
import { GridPoissonSolver, POISSON_SCALAR, type GridPoissonOptions } from "../../src/poisson.js";
import {
  coarsenLevel,
  inverseDiagonal,
  levelDims,
  randomRhs,
  relativeResidual,
  solveReference,
  syntheticProblem,
  periodicProblem,
  vCycle,
  vCycleRbgs,
  type Dims,
  type Level,
} from "../../src/poisson-reference.js";

let device: GPUDevice;
beforeAll(async () => {
  ({ device } = await requestComputeDevice({ onUncapturedError: (e) => { throw new Error(e.message); } }));
});

/** Runs one GPU solve of `level` with right-hand side b from x = 0; returns x and z. */
async function gpuSolve(level: Level, b: Float32Array, options: Partial<GridPoissonOptions> & { maxIterations: number }) {
  const n = b.length;
  const beta = createStorageBuffer(device, level.beta.byteLength);
  const flags = createStorageBuffer(device, n * 4);
  const rhs = createStorageBuffer(device, n * 4);
  const x = createStorageBuffer(device, n * 4);
  device.queue.writeBuffer(beta, 0, level.beta as Float32Array<ArrayBuffer>);
  device.queue.writeBuffer(flags, 0, Uint32Array.from(level.flags));
  device.queue.writeBuffer(rhs, 0, b as Float32Array<ArrayBuffer>);
  const solver = new GridPoissonSolver(device, new PipelineCache(device), level.dims, { beta, flags, rhs, x }, options);
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  solver.encode(pass);
  pass.end();
  device.queue.submit([encoder.finish()]);
  const [xOut, zOut, scalars] = await readBuffers(device, [
    { buffer: x, byteLength: n * 4 },
    { buffer: solver.vectors.z, byteLength: n * 4 },
    { buffer: solver.scalars, byteLength: POISSON_SCALAR.COUNT * 4 },
  ]);
  solver.destroy();
  for (const buf of [beta, flags, rhs, x]) buf.destroy();
  return { x: xOut!, z: zOut!, iterations: scalars![POISSON_SCALAR.ITERATIONS]! };
}

function relativeDifference(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let diff = 0;
  let norm = 0;
  for (let i = 0; i < a.length; i++) {
    diff += (a[i]! - b[i]!) ** 2;
    norm += b[i]! ** 2;
  }
  return Math.sqrt(diff / (norm || 1));
}

/** Keeps only the unknowns where `liquid(i, j, k)` holds (a free-surface liquid in part of
 * the box -- what "sparse" is for). */
function onlyWhere(level: Level, liquid: (i: number, j: number, k: number) => boolean): Level {
  const [nx, ny] = level.dims;
  const flags = level.flags.map((f, c) => (f && liquid(c % nx, Math.floor(c / nx) % ny, Math.floor(c / (nx * ny))) ? 1 : 0));
  return { ...level, flags };
}

/** A pool in the bottom quarter plus a falling ball: ~30% of the cells. */
function poolAndBall(d: Dims) {
  return (i: number, j: number, k: number) =>
    j < d[1] / 4 || (i - d[0] * 0.3) ** 2 + (j - d[1] * 0.6) ** 2 + (k - d[2] * 0.5) ** 2 < (d[1] * 0.2) ** 2;
}

const PROBLEMS: { name: string; dims: Dims; options: Parameters<typeof syntheticProblem>[1]; singular: boolean; liquid?: (d: Dims) => (i: number, j: number, k: number) => boolean }[] = [
  { name: "open top, odd sizes", dims: [37, 21, 18], options: { open: true }, singular: false },
  { name: "sealed, slab, 1:800 bubble", dims: [24, 40, 24], options: { slab: true, airDensity: 0.0012 }, singular: true },
  { name: "Tide dam-break grid", dims: [103, 32, 32], options: { open: true }, singular: false },
  { name: "pool and ball, odd sizes", dims: [53, 34, 27], options: { open: true }, singular: false, liquid: poolAndBall },
];
const CASES = PROBLEMS.flatMap((p) => [false, true].map((sparse) => ({ ...p, sparse })));
const SMOOTHERS = ["jacobi", "rbgs"] as const;

describe.each(CASES.flatMap((c) => SMOOTHERS.map((smoother) => ({ ...c, smoother }))))("GridPoissonSolver on the GPU: $name, sparse $sparse, $smoother", ({ dims, options, singular, liquid, sparse, smoother }) => {
  const base = syntheticProblem(dims, options);
  const level = liquid ? onlyWhere(base, liquid(dims)) : base;
  const b = randomRhs(level, 3);

  it("applies the same V-cycle as the CPU reference", async () => {
    const levels = [level];
    for (const _ of levelDims(dims).slice(1)) levels.push(coarsenLevel(levels[levels.length - 1]!));
    // A mean-free b, so a sealed solve's own mean removal leaves it unchanged.
    const input = Float32Array.from(b, (v, c) => (level.flags[c] ? v : 0));
    const unknowns = level.flags.reduce((s, f) => s + f, 0);
    const mean = input.reduce((s, v) => s + v, 0) / unknowns;
    for (let c = 0; c < input.length; c++) if (level.flags[c]) input[c]! -= mean;
    const expected = (smoother === "rbgs" ? vCycleRbgs : vCycle)(levels, levels.map(inverseDiagonal), input);
    const { z } = await gpuSolve(level, input, { maxIterations: 0, singular, sparse, smoother });
    expect(relativeDifference(z, expected)).toBeLessThan(1e-5);
  });

  it("converges as far as the CPU reference", async () => {
    const reference = solveReference(level, b, { preconditioner: "multigrid", maxIterations: 40, singular, smoother });
    const { x, iterations } = await gpuSolve(level, b, { maxIterations: 40, singular, sparse, smoother });
    const residual = relativeResidual(level, b, x, singular);
    expect(residual).toBeLessThan(Math.max(10 * reference.relativeResidual, 1e-4));
    // The ITERATIONS scalar counts the iterations that did work: the reference's count,
    // give or take float32 rounding at the convergence threshold.
    expect(Math.abs(iterations - reference.iterations)).toBeLessThanOrEqual(2);
    expect(iterations).toBeLessThan(40);
  });

  it("leaves a converged solve untouched by spare iterations", async () => {
    // relativeRz 1e-6 (Tide's) converges in a handful of iterations; the spare ones of a
    // 30-iteration budget must skip (CONTROL_WGSL) without changing x.
    const tight = await gpuSolve(level, b, { maxIterations: 30, singular, sparse, smoother, relativeRz: 1e-6 });
    const exact = await gpuSolve(level, b, { maxIterations: tight.iterations, singular, sparse, smoother, relativeRz: 1e-6 });
    expect(tight.iterations).toBeLessThan(30);
    expect(Array.from(tight.x)).toEqual(Array.from(exact.x));
  });
});

// The non-default configurations, on one free-surface and one sealed problem: the unfused CG
// loop is the default above CG_FUSION_MAX_CELLS.
const VARIANTS: { name: string; options: Partial<GridPoissonOptions>; maxIterations: number }[] = [
  { name: "no fusion", options: { fusion: "none" }, maxIterations: 40 },
  { name: "V-cycle fusion only", options: { fusion: "smooth,prolong" }, maxIterations: 40 },
  { name: "no tail", options: { smoother: "jacobi", tailCells: 0 }, maxIterations: 40 },
  { name: "Jacobi", options: { preconditioner: "jacobi" }, maxIterations: 300 },
  { name: "red-black, no tail", options: { smoother: "rbgs", tailCells: 0 }, maxIterations: 40 },
  { name: "red-black, one sweep", options: { smoother: "rbgs", sweeps: 1 }, maxIterations: 40 },
];
describe.each(VARIANTS.flatMap((v) => PROBLEMS.slice(0, 2).map((p) => ({ ...v, problem: p }))))(
  "GridPoissonSolver on the GPU: $name, $problem.name",
  ({ options, maxIterations, problem }) => {
    it("converges as far as the CPU reference", async () => {
      const level = syntheticProblem(problem.dims, problem.options);
      const b = randomRhs(level, 3);
      const singular = problem.singular;
      const reference = solveReference(level, b, { preconditioner: options.preconditioner ?? "multigrid", maxIterations, singular });
      const { x } = await gpuSolve(level, b, { ...options, maxIterations, singular });
      expect(relativeResidual(level, b, x, singular)).toBeLessThan(Math.max(10 * reference.relativeResidual, 1e-4));
    });
  },
);

describe.each(SMOOTHERS)("GridPoissonSolver on the GPU: sparse, liquid moving between solves, %s", (smoother) => {
  it("solves each layout and leaves x = 0 off the unknowns", async () => {
    const dims: Dims = [45, 30, 26];
    const base = syntheticProblem(dims, { open: true });
    // The ball moves across the box between the two solves: tiles drop out of the list.
    const layouts = [0.25, 0.7].map((cx) =>
      onlyWhere(base, (i, j, k) => j < 4 || (i - dims[0] * cx) ** 2 + (j - dims[1] * 0.6) ** 2 + (k - dims[2] * 0.5) ** 2 < 49),
    );
    const n = dims[0] * dims[1] * dims[2];
    const beta = createStorageBuffer(device, base.beta.byteLength);
    const flags = createStorageBuffer(device, n * 4);
    const rhs = createStorageBuffer(device, n * 4);
    const x = createStorageBuffer(device, n * 4);
    device.queue.writeBuffer(beta, 0, base.beta as Float32Array<ArrayBuffer>);
    // A stale x everywhere: the first solve must clear it off the unknowns too.
    device.queue.writeBuffer(x, 0, Float32Array.from({ length: n }, (_, c) => Math.sin(c)));
    const solver = new GridPoissonSolver(device, new PipelineCache(device), dims, { beta, flags, rhs, x }, { maxIterations: 40, sparse: true, smoother });
    for (const level of layouts) {
      const b = randomRhs(level, 5);
      device.queue.writeBuffer(flags, 0, Uint32Array.from(level.flags));
      device.queue.writeBuffer(rhs, 0, b as Float32Array<ArrayBuffer>);
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      solver.encode(pass);
      pass.end();
      device.queue.submit([encoder.finish()]);
      const [xOut] = await readBuffers(device, [{ buffer: x, byteLength: n * 4 }]);
      expect(relativeResidual(level, b, xOut!)).toBeLessThan(1e-4);
      let stray = 0;
      for (let c = 0; c < n; c++) if (!level.flags[c] && xOut![c] !== 0) stray++;
      expect(stray).toBe(0);
    }
    solver.destroy();
    for (const buf of [beta, flags, rhs, x]) buf.destroy();
  });
});

// Block fusion (BLOCK in poisson.ts) does the unfused levels' arithmetic in the same order:
// its preconditioner and its solves must match bit for bit -- with the tail, without it (the
// coarsest level then runs its own sweeps), dense and sparse.
describe.each(CASES.flatMap((c) => [1024, 0].map((tailCells) => ({ ...c, tailCells }))))(
  "GridPoissonSolver on the GPU: block fusion, $name, sparse $sparse, tail $tailCells",
  ({ dims, options, singular, liquid, sparse, tailCells }) => {
    it("matches the unfused levels bit for bit", async () => {
      const base = syntheticProblem(dims, options);
      const level = liquid ? onlyWhere(base, liquid(dims)) : base;
      const b = randomRhs(level, 3);
      const common = { singular, sparse, tailCells };
      for (const maxIterations of [0, 12]) {
        const plain = await gpuSolve(level, b, { ...common, maxIterations, fusion: "smooth,prolong,cg" });
        const block = await gpuSolve(level, b, { ...common, maxIterations, fusion: "smooth,prolong,cg,block" });
        expect(Array.from(block.z)).toEqual(Array.from(plain.z));
        expect(Array.from(block.x)).toEqual(Array.from(plain.x));
      }
    });
  },
);

// Periodic axes (GridPoissonOptions.periodic): a periodic pipe (z periodic, an immersed circle,
// anisotropic z coefficients -- the 3-D tube solver's pressure solve) and an all-periodic box.
// Both are singular. Every V-cycle path: the default (per-level + block + tail + fused CG), and
// the non-default configurations.
const PERIODIC: { name: string; level: () => Level }[] = [
  { name: "periodic pipe 24x24x32", level: () => periodicProblem([24, 24, 32], { radius: 10.5, beta: [1, 1, 0.25] }) },
  { name: "periodic pipe 48x48x64", level: () => periodicProblem([48, 48, 64], { radius: 22.5 }) },
  { name: "periodic box 20x16x12", level: () => periodicProblem([20, 16, 12]) },
];
const PERIODIC_VARIANTS: { name: string; options: Partial<GridPoissonOptions>; maxIterations: number }[] = [
  { name: "damped Jacobi", options: { smoother: "jacobi" }, maxIterations: 60 },
  { name: "no fusion", options: { fusion: "none" }, maxIterations: 60 },
  { name: "fused CG", options: { fusion: "smooth,prolong,block,cg" }, maxIterations: 60 },
  { name: "no tail", options: { smoother: "jacobi", tailCells: 0 }, maxIterations: 60 },
  { name: "Jacobi", options: { preconditioner: "jacobi" }, maxIterations: 600 },
  { name: "red-black", options: { smoother: "rbgs" }, maxIterations: 60 },
];
describe.each(PERIODIC.flatMap((p) => PERIODIC_VARIANTS.map((v) => ({ ...v, problem: p }))))(
  "GridPoissonSolver on the GPU, periodic: $problem.name, $name",
  ({ options, maxIterations, problem }) => {
    const level = problem.level();
    const b = randomRhs(level, 5);
    const periodic = level.periodic!;
    it("converges as far as the CPU reference", async () => {
      const reference = solveReference(level, b, { preconditioner: options.preconditioner ?? "multigrid", maxIterations, singular: true, smoother: options.smoother });
      const { x, iterations } = await gpuSolve(level, b, { ...options, maxIterations, singular: true, periodic });
      expect(relativeResidual(level, b, x, true)).toBeLessThan(Math.max(10 * reference.relativeResidual, 1e-4));
      if (!options.preconditioner) expect(Math.abs(iterations - reference.iterations)).toBeLessThanOrEqual(2);
    });
    if (!options.preconditioner) {
      it("applies the same V-cycle as the CPU reference", async () => {
        const levels = [level];
        for (const _ of levelDims(level.dims, periodic).slice(1)) levels.push(coarsenLevel(levels[levels.length - 1]!));
        const input = Float32Array.from(b, (v, c) => (level.flags[c] ? v : 0));
        const unknowns = level.flags.reduce((s, f) => s + f, 0);
        const mean = input.reduce((s, v) => s + v, 0) / unknowns;
        for (let c = 0; c < input.length; c++) if (level.flags[c]) input[c]! -= mean;
        const expected = (options.smoother === "rbgs" ? vCycleRbgs : vCycle)(levels, levels.map(inverseDiagonal), input);
        const { z } = await gpuSolve(level, input, { ...options, maxIterations: 0, singular: true, periodic });
        expect(relativeDifference(z, expected)).toBeLessThan(1e-5);
      });
    }
  },
);

describe("GridPoissonSolver periodic: option checks", () => {
  it("rejects sparse with periodic axes", async () => {
    const level = periodicProblem([16, 16, 16], { radius: 6.5 });
    await expect(gpuSolve(level, randomRhs(level, 1), { maxIterations: 4, singular: true, sparse: true, periodic: level.periodic })).rejects.toThrow(/periodic/);
  });
  it("defaults to red-black, and to Jacobi where the colouring can't wrap or Jacobi's options are set", () => {
    const make = (dims: Dims, options: Partial<GridPoissonOptions>) => {
      const buffer = () => createStorageBuffer(device, 4 * 4 * (dims[0] + 1) * (dims[1] + 1) * (dims[2] + 1));
      const io = { beta: buffer(), flags: buffer(), rhs: buffer(), x: buffer() };
      const solver = new GridPoissonSolver(device, new PipelineCache(device), dims, io, { maxIterations: 1, ...options });
      const { smoother } = solver;
      solver.destroy();
      for (const b of Object.values(io)) b.destroy();
      return smoother;
    };
    expect(make([32, 32, 32], {})).toBe("rbgs");
    expect(make([33, 32, 32], {})).toBe("rbgs");
    expect(make([33, 32, 32], { periodic: [true, false, false] })).toBe("jacobi");
    expect(make([32, 32, 32], { fusion: "none" })).toBe("jacobi");
    expect(make([32, 32, 32], { preconditioner: "jacobi" })).toBe("jacobi");
  });
  it("rejects red-black on an odd periodic axis", async () => {
    const level = periodicProblem([17, 16, 16]);
    await expect(gpuSolve(level, randomRhs(level, 1), { maxIterations: 4, singular: true, smoother: "rbgs", periodic: level.periodic })).rejects.toThrow(/even number/);
  });
});
