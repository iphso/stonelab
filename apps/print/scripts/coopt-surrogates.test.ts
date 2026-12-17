// Cheap predictors of the judge, scored on every (shape, program) that coopt.test.ts printed and broke.
// CASE=bridge OUT=dir [GPU=0] npx vitest run --root . scripts/coopt-surrogates.test.ts -> OUT/CASE-surrogates.json
// Each shape is cut at the level the judge printed it (iso), solid where kept, and solved once (linear, 100 N):
//   stiffness     1 / compliance, plain plastic; knows nothing of the print.
//   solid-first   load at first crack in plain plastic (55 MPa every way, 70 crushing): 100 / worst crack index.
//   solid-pnorm   the same through the optimizer's p-norm (p = 8) instead of the worst cell.
//   print-first   the crack index in the print frame of the program's pose (weld 0.6 between beads and layers),
//                 beads along the principal stress: knows the pose, not the walls or fill angles.
//   print-pnorm   its p-norm.
//   solid-break   gpuFracture on the shape in plain plastic (judgeSolid): nonlinear, program-blind.
//   weld-0.6      the judge itself at one weld strength instead of three (a third of the cost).
import { readFileSync, writeFileSync } from "node:fs";
import { it } from "vitest";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { GpuTopo } from "@stonelab/physics/solid/gpuTopo";
import { TopoOpt, PN } from "@stonelab/physics/solid/topopt";
import { CASES, topo } from "../src/design/cases";
import { judgeSolid } from "../src/design/loop";
import { PROGRAMS } from "./coopt-programs";

interface Row { arm: string; program: string; pose: "z" | "y"; score: number; loads: number[]; iso: number; sweep?: string; end?: boolean; rescan?: boolean; n: number }
it("scores the surrogates", async () => {
  const E = process.env; await selectNvidiaGpu(E.GPU ? +E.GPU : "auto", 2048); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => { throw new Error(e.message); } });
  const k = CASES.find((c) => c.id === (E.CASE ?? "bridge"))!, out = E.OUT!, g = new GpuTopo(device, 3e-4);
  const rows = (JSON.parse(readFileSync(`${out}/${k.id}-coopt.json`, "utf8")) as Row[]).filter((r) => !r.end && r.loads?.length === 3 && r.n === 0 && !r.rescan);
  // Full sweeps only: seq, model-*, solid-seq, and sweep:<arm>. Shape id = the arm whose best shape was swept.
  const swept = rows.map((r) => ({ ...r, shape: r.sweep ?? r.arm })).filter((r) => ["seq", "solid-seq", "model-flat", "model-standing"].includes(r.shape) || r.sweep);
  const cache = new Map<string, Float32Array>(), load = (s: string) => { if (!cache.has(s)) { const b = readFileSync(`${out}/${k.id}-${s === "seq" ? "stiff" : s}.f32`); cache.set(s, new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length))); } return cache.get(s)!; };
  const lin = async (rho: Float32Array, iso: number, up: -1 | 1 | 2, weld: number) => {
    const t = new TopoOpt(topo(k, { volume: 0.2, up, objective: "stiffness", weld }), g.solve), bin = Float64Array.from(rho, (v, c) => (Number.isNaN(t.p.keep[c]!) ? (v >= iso ? 1 : 0) : t.p.keep[c]!));
    t.forward = () => ({ rho: bin, back: (q: Float64Array) => q }); const e = await t.evaluate(); let s = 0; for (let c = 0; c < t.n; c++) s += (t.weight[c]! * t.index[c]!) ** PN;
    return { compliance: e.compliance, worst: e.worst, pnorm: s ** (1 / PN) };
  };
  const breaks = new Map<string, number>(), out2: Record<string, unknown>[] = [];
  for (const r of swept) {
    const rho = load(r.shape), p = PROGRAMS.find((q) => q.name === r.program)!, a = await lin(rho, r.iso, -1, 1), b = await lin(rho, r.iso, p.pose === "z" ? 2 : 1, 0.6);
    if (!breaks.has(r.shape)) breaks.set(r.shape, (await judgeSolid(device, k, rho, p, 18, 0)).score);
    out2.push({ shape: r.shape, program: r.program, pose: r.pose, judge: r.score, loads: r.loads, stiffness: 1 / a.compliance, "solid-first": 100 / a.worst, "solid-pnorm": 100 / a.pnorm, "print-first": 100 / b.worst, "print-pnorm": 100 / b.pnorm, "solid-break": breaks.get(r.shape), "weld-0.6": r.loads[1] });
    console.log(`${r.shape} | ${r.program}: judge ${r.score.toFixed(0)}, solid-first ${(100 / a.worst).toFixed(0)}, print-first ${(100 / b.worst).toFixed(0)}, stiffness ${(1 / a.compliance).toPrecision(3)}`);
  }
  writeFileSync(`${out}/${k.id}-surrogates.json`, JSON.stringify(out2)); g.destroy();
}, 4 * 3600_000);
