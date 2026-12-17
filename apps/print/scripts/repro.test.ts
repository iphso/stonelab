// Is the stream judge reproducible? Same shape, stress field from solvers with different histories and tolerances.
import { it } from "vitest";
import { appendFileSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import { crackMap } from "../src/design/loop";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { GpuTopo } from "@stonelab/physics/solid/gpuTopo";
import { TopoOpt } from "@stonelab/physics/solid/topopt";
import { breakIt, weigh } from "../src/design/evaluate";
import { field, grow, part, topo } from "../src/design/cases";
import { aligned, stressField, type Field } from "../src/design/align";
import { caseById } from "../src/design/family";
// A saved sampled run to compare against (PRINT_RUN, e.g. runs/print/sampled-2026-12-03); skipped without one.
const RUN = process.env.PRINT_RUN ?? "";
import type { Program } from "../src/break/parts";
it.skipIf(!RUN || !existsSync(RUN))("judge reproducibility", async () => {
  const E = process.env; await selectNvidiaGpu(E.GPU ? +E.GPU : "auto", 2048); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => { throw new Error(e.message); } });
  const id = E.ID ?? "h0", k = caseById(id), rho = new Float32Array(readFileSync(`${RUN}/${id}-${E.KIND ?? "loop"}.f32`).buffer.slice(0)), F = field(rho);
  let ref: Field | null = null; const out = E.SAVE ? `${E.SAVE}/${id}-${E.KIND ?? "loop"}-repro-cracks.f32` : null; if (out) writeFileSync(out, ""); // SAVE=dir: the crack map of each judge
  const judge = async (label: string, f: Field) => {
    const a = aligned(f, 2, [0], "own"), p: Program = { ...a, name: "s", o: { ...a.o, paths: "stream" } }, w = weigh((iso) => part(k, F, iso), p, 18, 0.01, 0.53), b = await breakIt(device, w.part, p, w.r, 0.6, 1);
    let d = 0, n = 0; if (ref) for (let c = 0; c < f.deg.length; c++) if (rho[c]! >= 0.5) { const x = Math.abs(f.deg[c]! - ref.deg[c]!) % 180; d = Math.max(d, Math.min(x, 180 - x)); n++; }
    if (out) appendFileSync(out, Buffer.from(Float32Array.from(crackMap(b, p.pose)).buffer)); ref ??= f; console.log(`${label.padEnd(40)} ${b.peak.toFixed(0)} N   max bead-angle change vs first ${d.toFixed(2)} deg`);
  };
  for (const tol of [3e-4, 2e-4, 1e-4, 5e-5, 2e-5, 1e-5, 3e-6]) { const g1 = new GpuTopo(device, tol); await judge(`${id} tol ${tol}`, await stressField(k, rho, g1.solve)); g1.destroy(); }
}, 3600_000);
