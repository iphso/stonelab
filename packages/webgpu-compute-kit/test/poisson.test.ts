import { describe, expect, it } from "vitest";
import { createMockDevice } from "./mock-gpu.js";
import { PipelineCache } from "../src/pipeline.js";
import { GridPoissonSolver } from "../src/poisson.js";
import { COARSEST_SWEEPS, levelDims } from "../src/poisson-reference.js";

function io(device: GPUDevice, n: number, faces: number) {
  const buf = (size: number) => device.createBuffer({ size, usage: GPUBufferUsage.STORAGE });
  return { beta: buf(faces * 4), flags: buf(n * 4), rhs: buf(n * 4), x: buf(n * 4) };
}

describe("GridPoissonSolver (structure; numerics are tested via poisson-reference)", () => {
  it("builds the same level hierarchy as the reference", () => {
    const { device } = createMockDevice();
    const solver = new GridPoissonSolver(device, new PipelineCache(device), [40, 80, 40], io(device, 128000, 400000), { maxIterations: 1 });
    expect(solver.levelCount).toBe(levelDims([40, 80, 40]).length);
  });

  it("encodes a fixed, predictable number of dispatches per solve", () => {
    const { device, dispatches } = createMockDevice();
    const dims: [number, number, number] = [8, 8, 8];
    // The plain layout: no single-workgroup tail.
    const solver = new GridPoissonSolver(device, new PipelineCache(device), dims, io(device, 512, 3 * 9 * 64), { maxIterations: 3, tailCells: 0 });
    const pass = device.createCommandEncoder().beginComputePass();
    solver.encode(pass);
    const levels = solver.levelCount;
    // V-cycle: 5 dispatches per non-coarsest level (2 pre-smooths fused, residual,
    // restrict, prolong + smooth fused, smooth) + COARSEST_SWEEPS on the coarsest.
    const vcycle = 5 * (levels - 1) + COARSEST_SWEEPS;
    const hierarchy = 1 + 3 * (levels - 1);
    // "cg" fusion: the V-cycle's last level-0 sweep writes r.z partials, folded by one
    // dispatch per scalar; A d writes d.q partials and applies the direction update.
    const setup = 1 /* cgInit */ + vcycle + 2 /* fold rz, rzInit */ + 1 /* d = z */;
    const perIteration = 1 /* A d + partials */ + 1 /* fold */ + 1 /* x, r */ + vcycle + 1 /* fold */;
    // Then one dispatch clearing the convergence flag.
    expect(dispatches.length).toBe(hierarchy + setup + 3 * perIteration + 1);
  });

  it("collapses the coarse tail into one dispatch", () => {
    const { device, dispatches } = createMockDevice();
    // 16^3: levels 16^3, 8^3, 4^3 -- the tail (<= 1024 cells) starts at 8^3.
    const solver = new GridPoissonSolver(device, new PipelineCache(device), [16, 16, 16], io(device, 4096, 3 * 17 * 256), { maxIterations: 4 });
    expect(solver.levelCount).toBe(3);
    solver.encode(device.createCommandEncoder().beginComputePass());
    // Level 0 keeps its 5 (partly fused) V-cycle steps; everything below is one tail dispatch.
    const vcycle = 5 + 1;
    // Level 0 invDiag, coarsen flags/beta into the tail (its invDiag is the tail setup's), tail setup.
    const hierarchy = 1 + 2 + 1;
    const setup = 1 + vcycle + 2 + 1;
    const perIteration = 1 + 1 + 1 + vcycle + 1;
    expect(dispatches.length).toBe(hierarchy + setup + 4 * perIteration + 1);
  });

  it("adds the tile-list build when sparse, and nothing per iteration", () => {
    const count = (sparse: boolean, maxIterations: number) => {
      const { device, dispatches } = createMockDevice();
      const solver = new GridPoissonSolver(device, new PipelineCache(device), [40, 24, 20], io(device, 19200, 3 * 41 * 480), { maxIterations, sparse, fusion: "smooth,prolong,cg" });
      solver.encode(device.createCommandEncoder().beginComputePass());
      return dispatches.length;
    };
    // Zero the last list's stale x, then mark + block scan + scatter.
    expect(count(true, 0) - count(false, 0)).toBe(4);
    expect(count(true, 3) - count(true, 0)).toBe(count(false, 3) - count(false, 0));
  });

  it("rejects sparse without a multigrid V-cycle", () => {
    const { device } = createMockDevice();
    expect(() => new GridPoissonSolver(device, new PipelineCache(device), [8, 8, 8], io(device, 512, 3 * 9 * 64), { maxIterations: 1, sparse: true, preconditioner: "jacobi" })).toThrow(/sparse/);
  });

  it("adds mean removal only for singular (sealed) systems", () => {
    const count = (singular: boolean) => {
      const { device, dispatches } = createMockDevice();
      const solver = new GridPoissonSolver(device, new PipelineCache(device), [8, 8, 8], io(device, 512, 3 * 9 * 64), { maxIterations: 0, singular });
      solver.encode(device.createCommandEncoder().beginComputePass());
      return dispatches.length;
    };
    // sum b + count unknowns + subtract, then sum x + subtract (the warm-start re-centring).
    expect(count(true) - count(false)).toBe(2 * 2 + 1 + 2 + 1);
  });
});

describe("GridPoissonSolver input validation", () => {
  it("rejects unknown fusion names", () => {
    const { device } = createMockDevice();
    expect(() => new GridPoissonSolver(device, new PipelineCache(device), [8, 8, 8], io(device, 512, 3 * 9 * 64), { maxIterations: 1, fusion: "smoth,prolong" })).toThrow(/unknown fusion smoth/);
    expect(() => new GridPoissonSolver(device, new PipelineCache(device), [8, 8, 8], io(device, 512, 3 * 9 * 64), { maxIterations: 1, fusion: "none" })).not.toThrow();
  });

  it("rejects rhs and x sharing one buffer (a WebGPU same-dispatch usage conflict)", () => {
    const { device } = createMockDevice();
    const shared = device.createBuffer({ size: 4096, usage: GPUBufferUsage.STORAGE });
    const beta = device.createBuffer({ size: 4096, usage: GPUBufferUsage.STORAGE });
    expect(
      () =>
        new GridPoissonSolver(device, new PipelineCache(device), [4, 4, 4], {
          beta,
          flags: beta,
          rhs: { buffer: shared, offset: 0, size: 256 },
          x: { buffer: shared, offset: 256, size: 256 },
        }, { maxIterations: 1 }),
    ).toThrow(/separate GPUBuffers/);
  });
});
