// Writes the G-code of a bracket printed along its stress, regions and stream, for a look. CASE RUN OUT
import { readFileSync, writeFileSync } from "node:fs";
import { it } from "vitest";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { GpuTopo } from "@stonelab/physics/solid/gpuTopo";
import { CASES, field, part } from "../src/design/cases";
import { aligned, stressField } from "../src/design/align";
import { gcode } from "../src/break/parts";
it("peeks", async () => {
  const E = process.env; await selectNvidiaGpu(0, 2048); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"] });
  const k = CASES.find((c) => c.id === E.CASE)!, b = readFileSync(`${E.RUN}/${k.id}-stiff.f32`), rho = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)), g = new GpuTopo(device, 3e-4);
  const f = await stressField(k, rho, g.solve), P = part(k, field(rho), 0.5), t0 = performance.now();
  for (const paths of ["regions", "stream"] as const) { const p = aligned(f, 1, [0], "stiff"); writeFileSync(`${E.OUT}/${k.id}-${paths}.gcode`, gcode(P, { ...p, o: { ...p.o, paths } })); console.log(paths, ((performance.now() - t0) / 1000).toFixed(1), "s"); }
  g.destroy();
}, 600_000);
