// Where a judge's time goes: GPU=0 ID=h0 npx vitest run --root . scripts/profile.test.ts
import { it } from "vitest";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { GpuTopo } from "@stonelab/physics/solid/gpuTopo";
import { TopoOpt } from "@stonelab/physics/solid/topopt";
import { reconstruct } from "@stonelab/physics/manufacturing/fdm/compare";
import { breakField, breakModel } from "@stonelab/physics/manufacturing/fdm/failure";
import { GpuFracture } from "@stonelab/physics/solid/gpuFracture";
import { PLA_DESIGN } from "../src/design/evaluate";
import { field, grow, part, topo } from "../src/design/cases";
import { aligned, stressField } from "../src/design/align";
import { caseById } from "../src/design/family";
import { gcode, gripFor, padFor, LAYER, type Program } from "../src/break/parts";
import { PROGRAMS } from "./coopt-programs";

it("profiles one judge", async () => {
  const E = process.env; await selectNvidiaGpu(E.GPU ? +E.GPU : "auto", 2048); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => { throw new Error(e.message); } });
  const k = caseById(E.ID ?? "h0"), g = new GpuTopo(device, 3e-4), T: Record<string, number> = {};
  const tic = async <R>(n: string, f: () => R | Promise<R>): Promise<R> => { const t = performance.now(); const r = await f(); T[n] = (T[n] ?? 0) + performance.now() - t; return r; };
  const s0 = new TopoOpt(topo(k, { volume: 0.2, up: -1, objective: "stiffness", weld: 0.6 }), g.solve);
  await tic("grow", () => grow(s0, "stiffness")); s0.beta = 4; const rho = Float32Array.from(s0.forward(s0.x).rho), F = field(rho);
  const flat = PROGRAMS.filter((p) => p.pose === "z")[0]!;
  const f = await tic("stressField", () => stressField(k, rho, g.solve)); const a = aligned(f, 2, [0], "own");
  const stream: Program = { ...a, name: a.name + ", stream", o: { ...a.o, paths: "stream" } };
  for (const [label, p, plane] of [["uniform coarse", flat, 2], ["stream fine", stream, 1]] as const) {
    for (const key of Object.keys(T)) if (key !== "grow" && key !== "stressField") delete T[key];
    const P = part(k, F, 0.53);
    const gc = await tic("gcode (slice)", () => gcode(P, p));
    const r = await tic("reconstruct", () => reconstruct(gc, { h: LAYER * 1e-3, material: { name: "PLA", E: 3e9, nu: 0.35, density: 1240 } }));
    const bf = await tic("breakField", () => breakField(r.deposit, { ...PLA_DESIGN, weld: 0.6 }, { plane }));
    const s = await tic("GpuFracture build", () => new GpuFracture(device, breakModel(bf, gripFor(P, p.pose, bf.h[0]), padFor(P, p.pose)), { speed: P.speed * 0.5, ramp: 1, damping: 1 }));
    let reads = 0, peak = 0;
    await tic("GPU stepping", async () => { while (s.travel < P.stop) { s.step(128); s.step(128); const q = (await s.read())!; reads++; if (q.held > peak) peak = q.held; if (q.held < 0.5 * peak && q.travel > 0.15) break; } });
    await tic("states", () => s.states());
    console.log(`${label}: grid ${bf.nx}x${bf.ny}x${bf.nz}, nE ${s.nE}, nN ${s.nN}, dt ${s.dt.toExponential(2)}, steps ${s.steps}, reads ${reads}, peak ${peak.toFixed(0)} N, mass ${(r.mass * 1e3).toFixed(1)} g`);
    console.log(Object.entries(T).map(([n, t]) => `  ${n.padEnd(20)} ${(t / 1000).toFixed(2)} s`).join("\n"));
    // pure GPU throughput: 2048 steps with no reads
    const s2 = new GpuFracture(device, breakModel(bf, gripFor(P, p.pose, bf.h[0]), padFor(P, p.pose)), { speed: P.speed * 0.5, ramp: 1, damping: 1 });
    const t = performance.now(); for (let i = 0; i < 8; i++) s2.step(256); await device.queue.onSubmittedWorkDone(); console.log(`  2048 steps no reads   ${((performance.now() - t) / 1000).toFixed(2)} s -> ${((performance.now() - t) / 2048 * 1000).toFixed(0)} us/step`); s2.destroy(); s.destroy();
  }
  console.log(`grow ${(T.grow! / 1000).toFixed(1)} s, stressField ${(T.stressField! / 1000).toFixed(2)} s`);
}, 3600_000);
