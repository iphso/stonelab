// Is a loop's gain the shape or the print? The loop's best shape printed with the case's base program (uniform), and
// the base shape printed along its own stress was already judged (stiff+S). Appends `final: "loop+B"` to the case file.
// IDS=f0,shelf DIR=<family run dir> [GPU=0] npx vitest run --root . scripts/family-cross.test.ts
import { readFileSync, writeFileSync } from "node:fs";
import { it } from "vitest";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { breakIt, weigh } from "../src/design/evaluate";
import { field, part } from "../src/design/cases";
import { WELDS } from "../src/design/loop";
import { caseById } from "../src/design/family";
import { PROGRAMS } from "./coopt-programs";

it("prints the loop's shape uniformly", async () => {
  const E = process.env; await selectNvidiaGpu(E.GPU ? +E.GPU : "auto", 2048); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => { throw new Error(e.message); } });
  const dir = E.DIR!;
  for (const id of (E.IDS ?? "f0").split(",")) {
    const k = caseById(id), file = `${dir}/${k.id}-family.json`, d = JSON.parse(readFileSync(file, "utf8"));
    const base = d.rows.find((r: { final?: string }) => r.final === "base"), p = PROGRAMS.find((q) => q.name === base.program)!;
    const b = readFileSync(`${dir}/${k.id}-loop.f32`), rho = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
    const F = field(rho), w = weigh((iso) => part(k, F, iso), p, 18, 0.01, 0.53), coarse: number[] = [], fine: number[] = [];
    for (const weld of WELDS) { coarse.push((await breakIt(device, w.part, p, w.r, weld, 2)).peak); fine.push((await breakIt(device, w.part, p, w.r, weld, 1)).peak); }
    d.rows = d.rows.filter((r: { final?: string }) => r.final !== "loop+B"); d.rows.push({ final: "loop+B", program: p.name, coarse, fine, mass: w.r.mass * 1e3 });
    writeFileSync(file, JSON.stringify(d)); console.log(`${k.id} loop+B: coarse ${coarse.map((v) => v.toFixed(0)).join(" ")} fine ${fine.map((v) => v.toFixed(0)).join(" ")}`);
  }
}, 6 * 3600_000);
