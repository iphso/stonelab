/**
 * The GPU k-omega SST update (gpuSst.ts) against the CPU SstModel (rans.ts) it twins: from the same
 * frozen flow (a coarse U-port cold plate at 1 L/min after a laminar spin-up) and the same initial
 * k, omega, twenty updates must give the same nu_t, k, omega and mu_eff to f32 accuracy, and the
 * wall-function viscosity must reach the flow solver.
 */
import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "webgpu-compute-kit";
import { parallelPlate, type PlateSpec } from "../../../src/coldplate/cases/parallelPlate";
import { FlowSolver } from "../../../src/coldplate/flow";
import { GpuSimplec } from "../../../src/coldplate/gpuSimplec";
import { GpuSst } from "../../../src/coldplate/gpuSst";
import { SstModel } from "../../../src/coldplate/rans";

const hasGpu = (globalThis as { __solver3dGpu?: boolean }).__solver3dGpu === true;
let device: GPUDevice;
beforeAll(async () => {
  if (!hasGpu) return;
  ({ device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"], onUncapturedError: (e) => { throw new Error(e.message); } }));
});

describe.skipIf(!hasGpu)("GPU SST vs CPU SstModel", () => {
  it("U plate, 1 L/min, frozen flow: 20 updates agree to f32 accuracy", async () => {
    const wall = 3e-3;
    const spec: PlateSpec = {
      nCh: 4, wCh: 1e-3, wFin: 1e-3, hCh: 3e-3, lCh: 20e-3, base: 2e-3, lid: 1e-3, sideWall: 2e-3,
      header: { length: 5e-3 }, endWall: wall, ports: "U",
      metal: { name: "copper", k: 390 }, coolant: { name: "water", rho: 998, cp: 4182, k: 0.6, mu: 8.9e-4 },
      flowRate: 1e-3 / 60, Tin: 298.15,
      heaters: [{ rect: [wall + 5e-3, wall + 20e-3, 0, 1], power: 50 }],
      cells: { ch: 4, fin: 2, x: 24, header: 6, base: 3, depth: 6, lid: 2 },
    };
    const p = parallelPlate(spec);
    const g = p.grid;
    const fluid = Uint8Array.from(p.mat, (m) => (m === p.fluidMaterial ? 1 : 0));
    const flow = new FlowSolver({ grid: g, fluid, rho: 998, mu: new Float64Array(g.n).fill(8.9e-4), boundaries: p.flowBoundaries });
    const gs = new GpuSimplec(device, flow, {});
    gs.setDt(2e-3);
    for (let s = 0; s < 30; s++) await gs.step({ tol: 1e-5, maxOuter: 30 });
    await gs.download();
    const cpu = new SstModel(flow), twin = new SstModel(flow);
    const gsst = await GpuSst.create(device, gs, twin, { refreshEvery: 5 });
    const rel = (a: Float64Array, b: Float64Array) => {
      let d = 0, m = 0;
      for (let c = 0; c < g.n; c++) if (fluid[c]) { d = Math.max(d, Math.abs(a[c]! - b[c]!)); m = Math.max(m, Math.abs(a[c]!)); }
      return d / m;
    };
    let rc = { dNut: 0, nutMax: 0 }, rg = { dNut: 0, nutMax: 0, du: 0 };
    for (let u = 0; u < 20; u++) {
      rc = cpu.update();
      rg = await gsst.update();
    }
    const muCpu = Float64Array.from(flow.mu), muwCpu = Float64Array.from(flow.muWall);
    await gsst.download();
    const e = { nut: rel(cpu.nut, twin.nut), k: rel(cpu.k, twin.k), omega: rel(cpu.omega, twin.omega), mu: rel(muCpu, flow.mu) };
    let wf = 0, dw = 0;
    for (let c = 0; c < g.n; c++) if (!Number.isNaN(muwCpu[c]!)) { if (muwCpu[c]! > 1.01 * twin.muLam[c]!) wf++; dw = Math.max(dw, Math.abs(flow.muWall[c]! / muwCpu[c]! - 1)); }
    console.log(`grid ${g.n}; nutMax ${rc.nutMax.toExponential(3)} vs ${rg.nutMax.toExponential(3)}; rel diff nut ${e.nut.toExponential(1)} k ${e.k.toExponential(1)} omega ${e.omega.toExponential(1)} mu ${e.mu.toExponential(1)}; ${wf} wall-function cells, muWall diff ${dw.toExponential(1)}`);
    expect(e.nut).toBeLessThan(3e-3);
    expect(e.k).toBeLessThan(1e-3);
    expect(e.omega).toBeLessThan(1e-3);
    expect(e.mu).toBeLessThan(3e-3);
    expect(Math.abs(rg.dNut / rc.dNut - 1)).toBeLessThan(0.05);
    expect(dw).toBeLessThan(3e-3);
  }, 300_000);
});
