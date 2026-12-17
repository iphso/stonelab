// Where it cracks: fine break at weld 0.6, the crack map summed through the thickness, per print. CASE RUN OUT
import { readFileSync, writeFileSync } from "node:fs";
import { it } from "vitest";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { GpuTopo } from "@stonelab/physics/solid/gpuTopo";
import { CASES, field, part, NX, NY, NZ } from "../src/design/cases";
import { aligned, stressField } from "../src/design/align";
import { breakIt, weigh } from "../src/design/evaluate";
import { crackMap } from "../src/design/loop";
import { PROGRAMS } from "./coopt-programs";
it("maps cracks", async () => {
  const E = process.env; await selectNvidiaGpu(0, 2048); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"] });
  const k = CASES.find((c) => c.id === E.CASE)!, b = readFileSync(`${E.RUN}/${k.id}-stiff.f32`), rho = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)), g = new GpuTopo(device, 3e-4);
  const f = await stressField(k, rho, g.solve), a = aligned(f, 1, [0], "stiff"), F = field(rho), out: Record<string, unknown> = { NX, NY, NZ, rho: Array.from(rho) };
  for (const [label, p] of [["G", PROGRAMS.find((q) => q.name === (E.G ?? "flat, 2 walls, 55/-55"))!], ["stream", { ...a, o: { ...a.o, paths: "stream" as const } }]] as const) {
    const w = weigh((iso) => part(k, F, iso), p, 18, 0.01, 0.53), r = await breakIt(device, w.part, p, w.r, 0.6, 1), m = crackMap(r, p.pose, 0);
    out[label] = { peak: r.peak, kind: r.kind, map: Array.from(m) }; console.log(label, r.peak.toFixed(0), r.kind);
  }
  writeFileSync(`${E.OUT}/${k.id}-cracks.json`, JSON.stringify(out)); g.destroy();
}, 3600_000);
