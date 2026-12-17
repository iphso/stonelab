// Fill of the as-printed solid: share of cells inside the outline that are part-empty, regions vs stream. CASE RUN
import { readFileSync } from "node:fs";
import { it } from "vitest";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { GpuTopo } from "@stonelab/physics/solid/gpuTopo";
import { breakField } from "@stonelab/physics/manufacturing/fdm/failure";
import { CASES, field, part } from "../src/design/cases";
import { aligned, stressField } from "../src/design/align";
import { PLA_DESIGN, printed } from "../src/design/evaluate";
import { PROGRAMS } from "./coopt-programs";
it("peeks at fill", async () => {
  const E = process.env; await selectNvidiaGpu(0, 2048); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"] });
  const k = CASES.find((c) => c.id === E.CASE)!, b = readFileSync(`${E.RUN}/${k.id}-stiff.f32`), rho = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)), g = new GpuTopo(device, 3e-4);
  const f = await stressField(k, rho, g.solve), P = part(k, field(rho), 0.5), a = aligned(f, 1, [0], "stiff");
  for (const [label, p] of [["G 2w 55", PROGRAMS.find((q) => q.name === "flat, 2 walls, 55/-55")!], ["regions", a], ...[1, 0.75, 0.6, 0.5].map((q) => [`stream ${q}`, { ...a, o: { ...a.o, paths: "stream" as const, streamStop: q } }] as const)] as const) {
    const r = printed(P, p), bf = breakField(r.deposit, PLA_DESIGN), h = [0, 0, 0, 0, 0]; let n = 0;
    for (let c = 0; c < bf.phi.length; c++) { if (bf.mat[c]! < 0 && bf.phi[c]! === 0) continue; const v = bf.phi[c]!; n++; h[Math.min(4, Math.floor(v * 5))]!++; }
    console.log(label, "mass", (r.mass * 1e3).toFixed(2), "g; cells", n, "phi bins 0-.2/.2-.4/.4-.6/.6-.8/.8-1:", h.map((v) => ((100 * v) / n).toFixed(1) + "%").join(" "), "grid", bf.nx, bf.ny, bf.nz, bf.h.map((v) => v.toFixed(2)).join(","));
  }
  g.destroy();
}, 600_000);
