// Exactness + speed check for optimizer changes: re-grow h0's two starts, compare bit for bit with the saved run in RUN, time it.
import { it, expect } from "vitest";
import { existsSync, readFileSync } from "node:fs";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { GpuTopo } from "@stonelab/physics/solid/gpuTopo";
import { TopoOpt } from "@stonelab/physics/solid/topopt";
import { grow, topo } from "../src/design/cases";
import { caseById } from "../src/design/family";
// A saved sampled run to compare against (PRINT_RUN, e.g. runs/print/sampled-2026-12-03); skipped without one.
const RUN = process.env.PRINT_RUN ?? "";
it.skipIf(!RUN || !existsSync(RUN))("regrows h0 bit for bit", async () => {
  const E = process.env; await selectNvidiaGpu(E.GPU ? +E.GPU : "auto", 2048); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => { throw new Error(e.message); } });
  const id = E.ID ?? "h0", k = caseById(id), g = new GpuTopo(device, 3e-4);
  for (const [name, up, obj] of [["stiff", -1, "stiffness"], ["model", 2, "strength"]] as const) {
    const t0 = performance.now(), t = new TopoOpt(topo(k, { volume: 0.2, up, objective: obj, weld: 0.6 }), g.solve); await grow(t, obj); if (name === "stiff") t.beta = 4;
    const rho = Float32Array.from(t.forward(t.x).rho), saved = new Float32Array(readFileSync(`${RUN}/${id}-${name}.f32`).buffer.slice(0));
    let d = 0; for (let c = 0; c < rho.length; c++) d = Math.max(d, Math.abs(rho[c]! - saved[c]!));
    console.log(`${name}: ${((performance.now() - t0) / 1000).toFixed(1)} s, max diff ${d}`); expect(d).toBe(0);
  }
}, 3600_000);
