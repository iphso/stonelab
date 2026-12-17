// One design: CASE=shelf OBJ=strength UP=2 WELD=0.6 VOL=0.2 ITER=60 TAG=x OUT=dir npx vitest run --root . scripts/design-run.test.ts
import { writeFileSync } from "node:fs";
import { it } from "vitest";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { GpuTopo } from "@stonelab/physics/solid/gpuTopo";
import { solveVoxelsGpu } from "@stonelab/physics/solid/gpuVoxel";
import { TopoOpt } from "@stonelab/physics/solid/topopt";
import { CASES, topo, NX, NY } from "../src/design/cases";
it("designs", async () => {
  await selectNvidiaGpu("auto", 2048); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => { throw new Error(e.message); } });
  const E = process.env, k = CASES.find((c) => c.id === (E.CASE ?? "shelf"))!, g = new GpuTopo(device, 3e-4);
  const t = new TopoOpt(topo(k, { volume: +(E.VOL ?? 0.2), up: +(E.UP ?? 2) as 2, objective: (E.OBJ ?? "strength") as "strength", weld: +(E.WELD ?? 0.6) }), async (p) => {
    if (E.TIME) { const a = performance.now(); const s = await solveVoxelsGpu(device, p, { tol: 1e-3, innerTol: 3e-4, maxPasses: 1, blocks: 60 }); console.log("general solver", (performance.now() - a).toFixed(0), "ms", s.iterations); }
    const a = performance.now(), o = await g.solve(p); if (E.TIME) console.log("multigrid", (performance.now() - a).toFixed(0), "ms", g.iterations); return o;
  }), N = +(E.ITER ?? 60), t0 = performance.now();
  for (let i = 0; i < N; i++) {
    if (i && i % 30 === 0) t.sharpen(Math.min(8, t.beta * 2));
    const r = await t.step(0.1);
    if (i % 5 === 0 || i === N - 1) { let gy = 0; for (const v of t.rho) gy += (4 * v * (1 - v)) / t.n; console.log(i, r.value.toPrecision(4), "C", r.compliance.toPrecision(4), "worst", r.worst.toPrecision(3), "vol", r.volume.toFixed(3), "grey", gy.toFixed(3), "cg", g.iterations, JSON.stringify(g.ms), `${((performance.now() - t0) / 1000).toFixed(0)}s`); }
  }
  t.rho = t.forward(t.x).rho;
  writeFileSync(`${E.OUT}/${E.TAG ?? "run"}.f32`, Buffer.from(Float32Array.from(t.rho).buffer));
  for (const z of [1, 5, 10]) { console.log("z", z); for (let j = NY - 1; j >= 0; j -= 2) { let s = ""; for (let i = 0; i < NX; i++) { const v = t.rho[i + NX * (j + NY * z)]!; s += v > 0.7 ? "#" : v > 0.3 ? "+" : "."; } console.log(s); } }
}, 3600000);
