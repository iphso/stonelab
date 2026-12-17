/**
 * GPU SIMPLEC (f32, gpuSimplec.ts) against the f64 CPU FlowSolver on three flows that exercise every
 * boundary path: the Qu & Mudawar unit cell (inlet, pressure outlet, conjugate solid walls), the
 * backward-facing step (inlet patch on part of a side, separation) and the lid-driven cavity (moving
 * wall, closed domain with the pinned pressure correction). Recorded 2026-11-25: unit cell Re 1454,
 * 71k cells, GPU 0.9 s vs CPU 4.7 s, inlet p within 4e-7, max |du| 5e-6 of max u; at 571k cells
 * 2.7 s vs 68 s.
 */
import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "webgpu-compute-kit";
import { quMudawarCase } from "../../../src/coldplate/cases/quMudawar2002";
import { FlowSolver, type FlowProblem } from "../../../src/coldplate/flow";
import { GpuSimplec } from "../../../src/coldplate/gpuSimplec";
import { Grid3, axisFaces, uniformFaces } from "../../../src/coldplate/grid";

const hasGpu = (globalThis as { __solver3dGpu?: boolean }).__solver3dGpu === true;
let device: GPUDevice;
beforeAll(async () => {
  if (!hasGpu) return;
  ({ device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"], onUncapturedError: (e) => { throw new Error(e.message); } }));
});

async function both(prob: FlowProblem, cpuTol: number, gpuTol = 1e-6) {
  const cpu = new FlowSolver(prob);
  const rc = cpu.solve({ tol: cpuTol, maxOuter: 10000 });
  const gs = new GpuSimplec(device, new FlowSolver(prob));
  const rg = await gs.solve({ tol: gpuTol, maxOuter: 10000 });
  let du = 0, um = 0;
  for (let a = 0; a < 3; a++)
    for (let f = 0; f < cpu.vel[a]!.length; f++) {
      du = Math.max(du, Math.abs(cpu.vel[a]![f]! - gs.cpu.vel[a]![f]!));
      um = Math.max(um, Math.abs(cpu.vel[a]![f]!));
    }
  return { cpu, gpu: gs.cpu, rc, rg, du: du / um };
}

describe.skipIf(!hasGpu)("GPU SIMPLEC vs f64 CPU", () => {
  it("Qu & Mudawar unit cell, Re 1454: same velocities and pressure drop; projected fluxes conservative", async () => {
    const p = quMudawarCase({ Re: 1454, qEff: 100, slotTop: 2e-3 });
    const fluid = Uint8Array.from(p.mat, (m) => (m === 1 ? 1 : 0));
    const { cpu, gpu, rc, rg, du } = await both({ grid: p.grid, fluid, rho: 999.1, mu: 1.1e-3, boundaries: p.flowBoundaries }, 1e-8);
    const g = p.grid;
    const inlet = (s: FlowSolver) => {
      let a = 0, A = 0;
      for (let k = 0; k < g.nz; k++) for (let j = 0; j < g.ny; j++) { const c = g.idx(0, j, k); if (fluid[c]) { a += s.p[c]! * g.dy[j]! * g.dz[k]!; A += g.dy[j]! * g.dz[k]!; } }
      return a / A;
    };
    console.log(`unit cell: CPU ${rc.outer} outer, GPU ${rg.outer} (floor ${rg.floor}); inlet p ${inlet(cpu).toFixed(3)} vs ${inlet(gpu).toFixed(3)}; max |du| ${du.toExponential(2)}; mass ${rg.projection![0].toExponential(1)} -> ${rg.projection![1].toExponential(1)}`);
    expect(rc.converged && (rg.converged || rg.floor)).toBe(true);
    expect(Math.abs(inlet(gpu) / inlet(cpu) - 1)).toBeLessThan(1e-5);
    expect(du).toBeLessThan(1e-4);
    expect(rg.projection![1]).toBeLessThan(1e-12);
  }, 120_000);

  it("backward-facing step 120 x 20, Re 800: same separation and reattachment", async () => {
    const grid = new Grid3(
      axisFaces([{ length: 15, n: 90, cluster: "start", beta: 1.2 }, { length: 15, n: 30, cluster: "start", beta: 1.5 }]),
      axisFaces([{ length: 0.5, n: 10, cluster: "both", beta: 1.2 }, { length: 0.5, n: 10, cluster: "both", beta: 1.2 }], -0.5),
      uniformFaces(0, 0.1, 1),
    );
    const { cpu, gpu, du } = await both({
      grid, fluid: new Uint8Array(grid.n).fill(1), rho: 1, mu: 1 / 800,
      boundaries: [
        { name: "inlet", side: "x-", kind: "inlet", rect: [0, 0.5, -1, 1], velocity: (_x, y) => 24 * y * (0.5 - y) },
        { name: "outlet", side: "x+", kind: "outlet", p: 0 },
        { name: "z-", side: "z-", kind: "symmetry" },
        { name: "z+", side: "z+", kind: "symmetry" },
      ],
    }, 1e-9);
    const cross = (s: FlowSolver, j: number) => {
      const u = s.vel[0]!, X = grid.nx + 1, out: number[] = [];
      for (let i = 1; i < grid.nx; i++) { const a = u[i + X * j]!, b = u[i + 1 + X * j]!; if (a < 0 !== b < 0) out.push(grid.xf[i]! + (grid.xf[i + 1]! - grid.xf[i]!) * (a / (a - b))); }
      return out;
    };
    const c = [...cross(cpu, 0), ...cross(cpu, grid.ny - 1)], g = [...cross(gpu, 0), ...cross(gpu, grid.ny - 1)];
    console.log(`step: CPU ${c.map((x) => x.toFixed(4)).join(" ")} GPU ${g.map((x) => x.toFixed(4)).join(" ")}; max |du| ${du.toExponential(2)}`);
    expect(g.length).toBe(c.length);
    c.forEach((x, i) => expect(Math.abs(g[i]! - x)).toBeLessThan(2e-3));
  }, 120_000);

  it("lid-driven cavity 32^2, Re 1000 (closed domain): same psi_min", async () => {
    const m = 32;
    const grid = new Grid3(axisFaces([{ length: 1, n: m, cluster: "both", beta: 1.5 }]), axisFaces([{ length: 1, n: m, cluster: "both", beta: 1.5 }]), uniformFaces(0, 0.1, 1));
    const { cpu, gpu, du } = await both({
      grid, fluid: new Uint8Array(grid.n).fill(1), rho: 1, mu: 1 / 1000,
      boundaries: [{ name: "lid", side: "y+", kind: "wall", velocity: [1, 0, 0] }, { name: "z-", side: "z-", kind: "symmetry" }, { name: "z+", side: "z+", kind: "symmetry" }],
    }, 1e-9, 1e-8);
    const psi = (s: FlowSolver) => {
      let best = 0;
      for (let i = 1; i < grid.nx; i++) { let q = 0; for (let j = 0; j < grid.ny; j++) { q += s.vel[0]![i + (grid.nx + 1) * j]! * grid.dy[j]!; best = Math.min(best, q); } }
      return best;
    };
    console.log(`cavity (GPU tol 1e-8): psi_min CPU ${psi(cpu).toFixed(6)} GPU ${psi(gpu).toFixed(6)}; max |du| ${du.toExponential(2)}`);
    expect(Math.abs(psi(gpu) - psi(cpu))).toBeLessThan(1e-5);
  }, 120_000);
});
