// Time a loop round's non-judge part: GPU=0 ID=h0 npx vitest run --root . scripts/profile-round.test.ts
import { it } from "vitest";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { GpuTopo } from "@stonelab/physics/solid/gpuTopo";
import { TopoOpt } from "@stonelab/physics/solid/topopt";
import { grow, topo } from "../src/design/cases";
import { aligned, stressField } from "../src/design/align";
import { caseById } from "../src/design/family";
it("times a round", async () => {
  const E = process.env; await selectNvidiaGpu(E.GPU ? +E.GPU : "auto", 2048); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => { throw new Error(e.message); } });
  const k = caseById(E.ID ?? "h0"), g = new GpuTopo(device, 3e-4); let solves = 0, st = 0;
  const solve: typeof g.solve = async (...a) => { solves++; const t = performance.now(); const r = await g.solve(...a); st += performance.now() - t; return r; };
  const t = new TopoOpt(topo(k, { volume: 0.2, up: 2, objective: "strength", weld: 0.6 }), solve);
  let t0 = performance.now(); await grow(t, "strength"); console.log(`grow ${((performance.now() - t0) / 1000).toFixed(1)} s, ${solves} solves, ${(st / 1000).toFixed(1)} s in solve`);
  t.objective = "strength"; const e = await t.evaluate(); t.objective = "both"; t.mix = { c: e.compliance, p: e.pnorm!, share: 1 };
  solves = 0; st = 0; t0 = performance.now(); t.sharpen(t.beta); for (let s = 0; s < 12; s++) await t.step(0.05);
  console.log(`12 steps ${((performance.now() - t0) / 1000).toFixed(1)} s, ${solves} solves, ${(st / 1000).toFixed(1)} s in solve`);
  solves = 0; st = 0; t0 = performance.now(); const rho = Float32Array.from(t.forward(t.x).rho); aligned(await stressField(k, rho, solve), 2, [0], "own");
  console.log(`stressField ${((performance.now() - t0) / 1000).toFixed(1)} s, ${solves} solves, ${(st / 1000).toFixed(1)} s in solve`);
}, 3600_000);
