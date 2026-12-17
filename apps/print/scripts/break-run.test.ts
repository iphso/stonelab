import { it } from "vitest";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { reconstruct } from "@stonelab/physics/manufacturing/fdm/compare";
import { breakField, breakModel, PLA_BREAK } from "@stonelab/physics/manufacturing/fdm/failure";
import { GpuFracture } from "@stonelab/physics/solid/gpuFracture";
import { PARTS, PROGRAMS, gcode, gripFor, padFor, LAYER } from "../src/break/parts";
it("runs", async () => {
  await selectNvidiaGpu("auto", 2048); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => { console.log(e.message); } });
  const only = process.env.PART, scale = (process.env.SPEEDS ?? "1").split(",").map(Number);
  for (const p of PARTS) if (!only || p.id === only) for (const g of PROGRAMS[p.id]!) {
    let t = performance.now(); const text = gcode(p, g), t1 = performance.now() - t; t = performance.now();
    const r = reconstruct(text, { h: LAYER * 1e-3, material: { name: "PLA", E: 3e9, nu: 0.35, density: 1240 } }), t2 = performance.now() - t, f = breakField(r.deposit, PLA_BREAK, { plane: Number(process.env.PLANE ?? 2) });
    const row: string[] = [];
    for (const k of scale) {
      const damp = Number(process.env.DAMP ?? 1);
      const s = new GpuFracture(device, breakModel(f, gripFor(p, g.pose, f.h[0]), padFor(p, g.pose)), { speed: p.speed * k, ramp: 0.5 / k, damping: damp }); t = performance.now();
      let peak = 0, at = 0, W = 0, px = 0, ke = 0; const curve: string[] = [];
      while (s.travel < p.stop && s.steps < 400000) { for (let i = 0; i < 4; i++) s.step(128); const q = (await s.read())!; W += q.force * (q.travel - px); px = q.travel; if (q.held > peak) { peak = q.held; at = q.travel; ke = q.kinetic / W; } curve.push(q.held.toFixed(0)); if (q.held < 0.15 * peak && q.travel > at * 1.15 && q.travel > 0.2) break; }
      const st = await s.states(); let dead = 0, dam = [0, 0, 0]; for (let e = 0; e < s.nE; e++) { if (st[4 * e + 3]! < 0) dead++; for (let d = 0; d < 3; d++) if (st[4 * e + d]! > 3) dam[d]!++; }
      row.push(`x${k}: peak ${peak.toFixed(0)} N at ${at.toFixed(2)} mm (kinetic ${(100 * ke).toFixed(1)}% of work, end ${s.travel.toFixed(1)}, ${s.steps} steps ${((performance.now() - t) / 1e3).toFixed(1)} s, cracked bead/weld/layer ${dam} dead ${dead})\n      ${curve.filter((_, i) => i % Math.ceil(curve.length / 16) === 0).join(" ")}`); s.destroy();
    }
    console.log(`${p.id} | ${g.name}: ${(r.mass * 1e3).toFixed(2)} g, unsupported ${(100 * r.unsupported).toFixed(0)}%, ${f.mat.reduce((a, v) => a + (v >= 0 ? 1 : 0), 0)} el, slice ${t1 | 0} ms, rebuild ${t2 | 0} ms, beads ${r.beads.n}, phi>0 mean\n   ${row.join("\n   ")}`);
  }
}, 900000);
