// Designs x poses x programs, printed to equal plastic and broken. CASE=shelf OUT=dir GRAMS=18 [FINE=1] npx vitest run --root . scripts/design-eval.test.ts
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { it } from "vitest";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { GpuTopo } from "@stonelab/physics/solid/gpuTopo";
import { TopoOpt } from "@stonelab/physics/solid/topopt";
import { CASES, field, grow, part, topo } from "../src/design/cases";
import { breakIt, weigh } from "../src/design/evaluate";
import type { Program } from "../src/break/parts";
const DESIGNS = [...(process.env.EXTRA ?? "").split(",").filter(Boolean).map((id) => ({ id, objective: "stiffness", up: -1, weld: 0.6 }) as const),
  { id: "stiff", objective: "stiffness", up: -1, weld: 0.6 }, { id: "stiff-flat", objective: "stiffness", up: 2, weld: 0.6 },
  { id: "strong", objective: "strength", up: -1, weld: 1 }, { id: "print-flat", objective: "strength", up: 2, weld: 0.6 }, { id: "print-up", objective: "strength", up: 1, weld: 0.6 },
] as const;
const ANG: [string, number[]][] = [["±45", [45, -45]], ["0/90", [0, 90]], ["±55", [55, -55]], ["0", [0]], ["90", [90]], ["0/45/90/-45", [0, 45, 90, -45]]];
const PROGS: Program[] = process.env.FINAL ? (process.env.CASE === "bridge" ? ([["z", 2, 45], ["z", 4, 55], ["y", 2, 45], ["y", 4, 55]] as const) : ([["z", 2, 45], ["z", 2, 55], ["y", 2, 45]] as const)).map(([pose, walls, a]) => ({ name: `${pose} up, ${walls} walls, ±${a}`, pose, o: { density: 1, walls, skins: 0, angles: [a, -a] } })) : (process.env.WIDE ? ["z"] : ["z", "y"]).flatMap((pose) => process.env.WIDE ? [0, 1, 2, 4].flatMap((walls) => ANG.map(([n, angles]) => ({ name: `${pose} up, ${walls} walls, ${n}`, pose: pose as "z", o: { density: 1, walls, skins: 0, angles } }))) : [2, 14].map((walls) => ({ name: `${pose} up, ${walls} walls`, pose: pose as "z", o: { density: 1, walls, skins: 0 } })));
it("evaluates", async () => {
  await selectNvidiaGpu("auto", 2048); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => { throw new Error(e.message); } });
  const E = process.env, k = CASES.find((c) => c.id === (E.CASE ?? "shelf"))!, grams = +(E.GRAMS ?? 18), only = E.ONLY?.split(","), progs = E.PROGS?.split(",").map(Number) ?? PROGS.map((_, i) => i), welds = (E.WELDS ?? "0.6").split(",").map(Number), out: unknown[] = [];
  for (const d of DESIGNS) {
    if (only && !only.includes(d.id)) continue;
    const file = `${E.OUT}/${k.id}-${d.id}.f32`; let rho: Float32Array;
    if (existsSync(file)) { const b = readFileSync(file); rho = new Float32Array(b.buffer, b.byteOffset, b.length / 4); } else {
      const g = new GpuTopo(device, 3e-4), t = new TopoOpt(topo(k, { volume: 0.2, up: d.up, objective: d.objective, weld: d.weld }), g.solve), t0 = performance.now(); let r;
      await grow(t, d.objective, (_, q) => { r = q; });
      rho = Float32Array.from(t.forward(t.x).rho); writeFileSync(file, Buffer.from(rho.buffer)); let gy = 0; for (const v of rho) gy += (4 * v * (1 - v)) / t.n; g.destroy();
      console.log(`== ${d.id} value ${r!.value.toPrecision(4)} C ${r!.compliance.toPrecision(4)} worst ${r!.worst.toPrecision(3)} vol ${r!.volume.toFixed(3)} grey ${gy.toFixed(3)} ${((performance.now() - t0) / 1000).toFixed(0)}s`);
    }
    const F = field(rho);
    for (const q of progs) {
      const g = PROGS[q]!, t0 = performance.now(), w = weigh((iso) => part(k, F, iso), g, grams), t1 = performance.now(); if (E.SLOWMO) w.part.stop = 30;
      for (const weld of welds) for (const plane of E.FINE ? [2, 1] : [2]) { const b = await breakIt(device, w.part, g, w.r, weld, plane); const { worst: _, xyz: __, ...row } = b; out.push({ design: d.id, prog: g.name, iso: w.iso, mass: w.r.mass * 1e3, unsupported: w.r.unsupported, ...row }); console.log(`${d.id} | ${g.name} | weld ${weld} plane ${plane}: ${b.peak.toFixed(0)} N at ${b.at.toFixed(2)} mm, ke ${b.kinetic.toFixed(3)}, ${(w.r.mass * 1e3).toFixed(2)} g iso ${w.iso.toFixed(2)} unsup ${w.r.unsupported.toFixed(3)}, nE ${b.nE}, broke ${b.kind}, print ${((t1 - t0) / 1000).toFixed(0)}s total ${((performance.now() - t0) / 1000).toFixed(0)}s`); }
      writeFileSync(`${E.OUT}/${k.id}${E.TAG ?? ""}.json`, JSON.stringify(out));
    }
  }
}, 7200000);
