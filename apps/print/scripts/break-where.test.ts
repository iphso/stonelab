import { it } from "vitest";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { reconstruct } from "@stonelab/physics/manufacturing/fdm/compare";
import { breakField, breakModel, PLA_BREAK } from "@stonelab/physics/manufacturing/fdm/failure";
import { GpuFracture } from "@stonelab/physics/solid/gpuFracture";
import { PARTS, PROGRAMS, gcode, gripFor, padFor, toPart, LAYER } from "../src/break/parts";
it("where", async () => {
  await selectNvidiaGpu("auto", 2048); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => { console.log(e.message); } });
  const p = PARTS[0]!, g = PROGRAMS["hook"]![Number(process.env.G ?? 3)]!, r = reconstruct(gcode(p, g), { h: LAYER * 1e-3, material: { name: "PLA", E: 3e9, nu: 0.35, density: 1240 } });
  for (const plane of [1, 2]) {
    const f = breakField(r.deposit, PLA_BREAK, { plane }), s = new GpuFracture(device, breakModel(f, gripFor(p, g.pose, f.h[0]), padFor(p, g.pose)), { speed: p.speed * 0.3, ramp: 1, damping: 1 });
    const show = async (label: string) => {
      const st = await s.states(), map = new Map<string, number>(), N = 4; // 4 mm bins in part x,z: worst plane and max r
      for (let e = 0; e < s.nE; e++) { const c = s.cell[e]!, x = [f.origin[0] + f.h[0] * (c % f.nx + 0.5), f.origin[1] + f.h[1] * ((Math.floor(c / f.nx) % f.ny) + 0.5), f.origin[2] + f.h[2] * (Math.floor(c / (f.nx * f.ny)) + 0.5)] as const, q = toPart(g.pose, x), k = `${Math.floor(q[0] / N)},${Math.floor(q[2] / N)}`; map.set(k, Math.max(map.get(k) ?? 0, st[4 * e]!, st[4 * e + 1]!, st[4 * e + 2]!)); }
      console.log(label); for (let z = 14; z >= 0; z--) console.log([...Array(9)].map((_, x) => (map.get(`${x},${z}`)?.toFixed(1) ?? ".").padStart(5)).join(""));
    };
    let last = 0; const marks = [60, 150, 280];
    while (s.travel < 1.6) { for (let i = 0; i < 4; i++) s.step(64); const q = (await s.read())!; if (marks.length && q.held > marks[0]!) { await show(`plane ${plane}: held ${q.held.toFixed(0)} pulled ${q.force.toFixed(0)} travel ${q.travel.toFixed(2)}`); marks.shift(); } if (q.held < 0.5 * last) break; last = Math.max(last, q.held); }
    await show(`plane ${plane}: after`); let n = 0, d = new Set<number>(); s.destroy();
    let rc = 0, hist = new Map<number, number>(); for (const m of f.mat) if (m >= 0) { const T = f.palette[m]!.T, k = Math.round(T[1] / 3) * 3; hist.set(k, (hist.get(k) ?? 0) + 1); } console.log("T2 histogram", [...hist].sort((a, b) => a[0] - b[0]).join(" | "));
  }
}, 900000);
