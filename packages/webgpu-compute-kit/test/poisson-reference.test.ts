import { describe, expect, it } from "vitest";
import {
  applyA,
  coarsenLevel,
  faceCounts,
  faceIndex,
  levelDims,
  solveReference,
  vCycle,
  inverseDiagonal,
  randomRhs,
  relativeResidual,
  syntheticProblem,
  periodicProblem,
  type Dims,
  type Level,
} from "../src/poisson-reference.js";

const sealedProblem = (d: Dims, airDensity: number, options: { slab?: boolean; open?: boolean } = {}): Level =>
  syntheticProblem(d, { ...options, airDensity });

describe("poisson reference: hierarchy", () => {
  it("halves each level down to a small grid", () => {
    expect(levelDims([40, 80, 40])).toEqual([
      [40, 80, 40],
      [20, 40, 20],
      [10, 20, 10],
      [5, 10, 5],
      [3, 5, 3],
      [2, 3, 2],
    ]);
    expect(levelDims([3, 3, 3])).toEqual([[3, 3, 3]]);
  });

  it("coarsens a uniform open-interior operator to the same coefficients", () => {
    const fine = sealedProblem([8, 8, 8], 1);
    const coarse = coarsenLevel(fine);
    // An interior coarse face sits on four fully-open fine faces with beta 1.
    expect(coarse.beta[faceIndex(coarse.dims, 0, 2, 1, 1)]).toBe(1);
    // The outer walls stay closed.
    expect(coarse.beta[faceIndex(coarse.dims, 0, 0, 1, 1)]).toBe(0);
    expect(Array.from(coarse.flags).every((f) => f === 1)).toBe(true);
  });
});

describe("poisson reference: operator and preconditioner", () => {
  it("the operator is symmetric", () => {
    const level = sealedProblem([6, 8, 5], 0.001, { slab: true });
    const u = randomRhs(level, 1);
    const v = randomRhs(level, 2);
    const au = new Float32Array(u.length);
    const av = new Float32Array(u.length);
    applyA(level, u, au);
    applyA(level, v, av);
    const uav = u.reduce((s, x, i) => s + x * av[i]!, 0);
    const vau = v.reduce((s, x, i) => s + x * au[i]!, 0);
    expect(uav).toBeCloseTo(vau, 2);
  });

  it("the V-cycle is a symmetric linear operator (valid CG preconditioner)", () => {
    const fine = sealedProblem([12, 16, 12], 0.01, { slab: true });
    const levels = [fine];
    for (const _ of levelDims(fine.dims).slice(1)) levels.push(coarsenLevel(levels[levels.length - 1]!));
    const inv = levels.map(inverseDiagonal);
    const u = randomRhs(fine, 3);
    const v = randomRhs(fine, 4);
    const mu = vCycle(levels, inv, u);
    const mv = vCycle(levels, inv, v);
    const umv = u.reduce((s, x, i) => s + x * mv[i]!, 0);
    const vmu = v.reduce((s, x, i) => s + x * mu[i]!, 0);
    expect(Math.abs(umv - vmu) / Math.abs(umv)).toBeLessThan(1e-4);
  });
});

describe("poisson reference: convergence", () => {
  const d: Dims = [20, 40, 20];

  it("multigrid-PCG solves a sealed 1000:1 bubble problem in a handful of iterations", () => {
    const level = sealedProblem(d, 0.001, { slab: true });
    const b = randomRhs(level, 5);
    const mg = solveReference(level, b, { preconditioner: "multigrid", maxIterations: 200, singular: true });
    expect(mg.relativeResidual).toBeLessThan(1e-3);
    expect(mg.iterations).toBeLessThan(40);
    const jacobi = solveReference(level, b, { preconditioner: "jacobi", maxIterations: mg.iterations, singular: true });
    // Same iteration budget, Jacobi is nowhere near.
    expect(jacobi.relativeResidual).toBeGreaterThan(20 * mg.relativeResidual);
  });

  it("also converges fast with an open (Dirichlet) top, the free-surface-like case", () => {
    const level = sealedProblem(d, 1, { open: true });
    const b = randomRhs(level, 6);
    const mg = solveReference(level, b, { preconditioner: "multigrid", maxIterations: 200 });
    expect(mg.relativeResidual).toBeLessThan(1e-3);
    expect(mg.iterations).toBeLessThan(25);
  });
});

describe("poisson reference: iteration counts (informational)", () => {
  it("reports MG vs Jacobi iterations to 1e-10 r.z", () => {
    for (const ratio of [1, 0.01, 0.001]) {
      const level = sealedProblem([20, 40, 20], ratio, { slab: true });
      const b = randomRhs(level, 9);
      const mg = solveReference(level, b, { preconditioner: "multigrid", maxIterations: 2000, singular: true });
      const jac = solveReference(level, b, { preconditioner: "jacobi", maxIterations: 2000, singular: true });
      console.log(`density ratio ${1 / ratio}: MG ${mg.iterations} its (res ${mg.relativeResidual.toExponential(1)}), Jacobi ${jac.iterations} its (res ${jac.relativeResidual.toExponential(1)})`);
    }
  });
});

describe("relativeResidual", () => {
  it("agrees with the reference solver and ignores a constant on a sealed domain", () => {
    const level = sealedProblem([10, 12, 8], 0.01, { slab: true });
    const b = randomRhs(level, 11);
    const sol = solveReference(level, b, { preconditioner: "multigrid", maxIterations: 100, singular: true });
    const res = relativeResidual(level, b, sol.x, true);
    expect(Math.abs(res - sol.relativeResidual)).toBeLessThan(1e-6);
    expect(relativeResidual(level, b, sol.x.map((v) => v + 3), true)).toBeCloseTo(res, 4);
    expect(relativeResidual(level, b, new Float32Array(b.length), true)).toBeCloseTo(1, 6);
  });
});

describe("poisson reference: periodic axes", () => {
  it("stops coarsening a periodic axis at an odd size", () => {
    expect(levelDims([16, 12, 8], [false, true, false])).toEqual([
      [16, 12, 8],
      [8, 6, 4],
      [4, 3, 2],
    ]);
    // Without periodic axes, unchanged.
    expect(levelDims([16, 12, 8])).toEqual([[16, 12, 8], [8, 6, 4], [4, 3, 2]]);
    expect(levelDims([20, 20, 20], [true, true, true])).toEqual([[20, 20, 20], [10, 10, 10], [5, 5, 5]]);
  });

  it("wraps the operator: symmetric, and constants are its null space", () => {
    const level = periodicProblem([8, 8, 12], { radius: 3.5 });
    const n = level.flags.length;
    const u = randomRhs(level, 1);
    const v = randomRhs(level, 2);
    const au = new Float64Array(n);
    const av = new Float64Array(n);
    applyA(level, u, au);
    applyA(level, v, av);
    let uav = 0;
    let vau = 0;
    for (let c = 0; c < n; c++) (uav += u[c]! * av[c]!), (vau += v[c]! * au[c]!);
    expect(Math.abs(uav - vau)).toBeLessThan(1e-9 * Math.abs(uav));
    const one = Float32Array.from(level.flags);
    const a1 = new Float64Array(n);
    applyA(level, one, a1);
    expect(Math.max(...a1.map(Math.abs))).toBe(0);
    // The wrap is really there: a z-face count of (nz + 1) layers with face 0 shared.
    const c0 = 4 + 8 * (4 + 8 * 0);
    const cTop = 4 + 8 * (4 + 8 * 11);
    const e = new Float32Array(n);
    e[cTop] = 1;
    const ae = new Float64Array(n);
    applyA(level, e, ae);
    expect(ae[c0]).toBe(-1); // cell k = 0 couples to cell k = nz - 1
  });

  it("recovers a manufactured periodic solution", () => {
    const d: Dims = [16, 8, 8];
    const level = periodicProblem(d);
    const lambda = 2 * (1 - Math.cos((2 * Math.PI) / d[0]));
    const exact = new Float32Array(d[0] * d[1] * d[2]);
    for (let k = 0; k < d[2]; k++) for (let j = 0; j < d[1]; j++) for (let i = 0; i < d[0]; i++) exact[i + d[0] * (j + d[1] * k)] = Math.sin((2 * Math.PI * (i + 0.5)) / d[0]);
    const b = Float32Array.from(exact, (v) => lambda * v);
    const res = solveReference(level, b, { preconditioner: "multigrid", maxIterations: 50, singular: true, relativeRz: 1e-14 });
    // Up to a constant (zero here: the exact solution has zero mean).
    let mean = 0;
    for (const v of res.x) mean += v / res.x.length;
    let err = 0;
    for (let c = 0; c < exact.length; c++) err = Math.max(err, Math.abs(res.x[c]! - mean - exact[c]!));
    expect(err).toBeLessThan(1e-4);
  });

  it("MGPCG converges on a periodic pipe with anisotropic coefficients", () => {
    const level = periodicProblem([24, 24, 32], { radius: 10.5, beta: [1, 1, 0.25] });
    const b = randomRhs(level, 7);
    const mg = solveReference(level, b, { preconditioner: "multigrid", maxIterations: 200, singular: true, relativeRz: 1e-12 });
    const jac = solveReference(level, b, { preconditioner: "jacobi", maxIterations: 400, singular: true, relativeRz: 1e-12 });
    expect(mg.relativeResidual).toBeLessThan(1e-5);
    expect(relativeResidual(level, b, mg.x, true)).toBeLessThan(1e-5);
    expect(mg.iterations).toBeLessThan(jac.iterations / 2);
  });
});
