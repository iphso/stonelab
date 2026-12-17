// Do the seams between direction regions cost strength that the coarse break grid does not see?
// CASE=shelf RUN=<coalign run dir> [GPU=0] [ONLY=stream TAG=stream: streamline paths instead of regions] [ONLY=plies PLIES="45/-45;55/-55"] npx vitest run --root . scripts/seams.test.ts -> RUN/CASE-seams.json
// The stiffest shape, printed with coalign's recipe along its own stress, the field cut into regions 15/30/45/90 deg
// apart and smoothed over 2 or 4 cells; each broken at weld 0.6 on the coarse grid and the fine one (plane 1).
import { readFileSync, writeFileSync } from "node:fs";
import { it } from "vitest";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { GpuTopo } from "@stonelab/physics/solid/gpuTopo";
import { breakIt } from "../src/design/evaluate";
import { CASES } from "../src/design/cases";
import { judge } from "../src/design/loop";
import { aligned, stressField } from "../src/design/align";
import type { Program } from "../src/break/parts";
import { PROGRAMS } from "./coopt-programs";

it("prices the seams", async () => {
  const E = process.env; await selectNvidiaGpu(E.GPU ? +E.GPU : "auto", 2048); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => { throw new Error(e.message); } });
  const k = CASES.find((c) => c.id === (E.CASE ?? "shelf"))!, run = E.RUN!, g = new GpuTopo(device, 3e-4), rows: Record<string, unknown>[] = [];
  const b = readFileSync(`${run}/${k.id}-stiff.f32`), rho = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
  const rec = (JSON.parse(readFileSync(`${run}/${k.id}-coalign.json`, "utf8")) as { recipe?: boolean; walls: number; offs: number[]; G: string }[]).find((r) => r.recipe)!;
  const progs: { label: string; p: Program }[] = [{ label: "G", p: PROGRAMS.find((q) => q.name === rec.G)! }];
  const tag = E.TAG ?? "seams", only = E.ONLY === "stream";
  if (only) for (const reach of [2, 4]) { const f = await stressField(k, rho, g.solve, 0.5, reach); for (const walls of [1, 2]) { const p = aligned(f, walls, [0], "stiff"); progs.push({ label: `stream, ${walls} wall${walls > 1 ? "s" : ""}, reach ${reach}`, p: { ...p, name: `${p.name}, stream, reach ${reach}`, o: { ...p.o, paths: "stream" } } }); } }
  if (E.ONLY === "plies") { const f = await stressField(k, rho, g.solve, 0.5, 2); for (const offs of (E.PLIES ? E.PLIES.split(";").map((s) => s.split("/").map(Number)) : [[0], [0, 90], [0, 0, 90], [0, 45, 0, -45], [0, 30, 0, -30]])) { const p = aligned(f, 1, offs, "stiff"); progs.push({ label: `stream, plies ${offs.join("/")}`, p: { ...p, name: `${p.name}, stream, plies ${offs.join("/")}`, o: { ...p.o, paths: "stream" } } }); } }
  if (!only && E.ONLY !== "plies") for (const reach of [2, 4]) { const f = await stressField(k, rho, g.solve, 0.5, reach); for (const step of reach === 2 ? [15, 30, 45, 90] : [15, 45]) { const p = aligned(f, rec.walls, rec.offs, "stiff"); progs.push({ label: `step ${step}, reach ${reach}`, p: { ...p, name: `${p.name}, step ${step}, reach ${reach}`, o: { ...p.o, dirStep: step } } }); } }
  for (const { label, p } of progs) {
    const r = await judge(device, k, rho, p, 18, 0, [0.6]), fine = (await breakIt(device, r.part, p, r.r!, 0.6, 1)).peak;
    rows.push({ label, program: p.name, coarse: r.loads[0], fine, mass: r.mass }); writeFileSync(`${run}/${k.id}-${tag}.json`, JSON.stringify(rows));
    console.log(`${k.id} | ${label}: coarse ${r.loads[0]!.toFixed(0)} N, fine ${fine.toFixed(0)} N (${(100 * (fine / r.loads[0]! - 1)).toFixed(0)}%), ${r.mass.toFixed(1)} g`);
  }
  g.destroy();
}, 4 * 3600_000);
