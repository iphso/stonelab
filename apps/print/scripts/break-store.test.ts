// Breaking loads stored for the page: the shown programs over weld strengths and two grids, and a search over
// hook programs. STEP=programs|search|verify npx vitest run --root . scripts/break-store.test.ts
import { readFileSync, writeFileSync } from "node:fs";
import { it } from "vitest";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { reconstruct } from "@stonelab/physics/manufacturing/fdm/compare";
import { breakField, breakModel, PLA_BREAK } from "@stonelab/physics/manufacturing/fdm/failure";
import { GpuFracture } from "@stonelab/physics/solid/gpuFracture";
import { PARTS, PROGRAMS, gcode, gripFor, padFor, LAYER, type Part, type Program } from "../src/break/parts";
const R4 = (x: number) => Number(x.toPrecision(4));
it("stores", async () => {
  await selectNvidiaGpu("auto", 2048); await installNodeWebGpu();
  const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage", "maxStorageBufferBindingSize", "maxBufferSize"], onUncapturedError: (e) => { throw new Error(e.message); } });
  const run = async (p: Part, g: Program, cases: { weld: number; plane: number }[], k: number) => {
    const r = reconstruct(gcode(p, g), { h: LAYER * 1e-3, material: { name: "PLA", E: 3e9, nu: 0.35, density: 1240 } }), out = [];
    for (const c of cases) {
      const f = breakField(r.deposit, { ...PLA_BREAK, weld: c.weld }, { plane: c.plane }), s = new GpuFracture(device, breakModel(f, gripFor(p, g.pose, f.h[0]), padFor(p, g.pose)), { speed: p.speed * k, ramp: 0.5 / k, damping: 1 });
      let peak = 0, at = 0, work = 0, px = 0, ke = 0;
      while (s.travel < p.stop) { for (let i = 0; i < 2; i++) s.step(128); const q = (await s.read())!; work += q.force * (q.travel - px); px = q.travel; if (q.held > peak) { peak = q.held; at = q.travel; ke = q.kinetic / work; } if (q.held < 0.4 * peak && q.travel > 0.15) break; }
      out.push({ ...c, peak: R4(peak), at: R4(at), kinetic: R4(ke) }); s.destroy();
    }
    return { name: g.name, pose: g.pose, o: g.o, mass: R4(r.mass * 1e3), minutes: R4(r.duration / 60), unsupported: R4(r.unsupported), runs: out };
  };
  if (process.env.STEP === "search") {
    const list: Program[] = [];
    for (const pose of ["flat", "standing"] as const) for (const [an, angles] of [["±45°", [45, -45]], ["0/90°", [0, 90]], ["along the shank", [90]]] as const) {
      if (pose === "standing" && an !== "±45°") continue;
      for (const walls of [1, 2, 3, 4, 6]) for (const density of [0, 0.1, 0.2, 1 / 3, 0.5, 1]) if (density > 0 || an === "±45°") for (const skins of density === 1 ? [3] : [1, 3]) list.push({ pose, name: `${pose === "flat" ? "On its side" : "Standing up"}, ${walls} wall${walls > 1 ? "s" : ""}, ${density === 1 ? "solid" : density ? `${Math.round(100 * density)}% infill` : "no infill"}${density ? ` ${an}` : ""}, ${skins} skin${skins > 1 ? "s" : ""}`, o: { walls, density, skins, angles } });
    }
    const out = []; console.log(list.length);
    for (const g of list) { try { out.push(await run(PARTS[0]!, g, [0.4, 0.6, 0.8].map((weld) => ({ weld, plane: 2 })), 0.5)); } catch (e) { console.log("skip", g.name, (e as Error).message); } if (out.length % 10 === 0) console.log(out.length, g.name, out.at(-1)!.mass, out.at(-1)!.runs.map((r) => r.peak).join(" ")); writeFileSync("src/break/search.json", JSON.stringify(out)); }
  } else if (process.env.STEP === "verify") {
    // The finer grid for everything near the front, and for the shown programs, at the same weld strengths.
    const S = JSON.parse(readFileSync("src/break/search.json", "utf8")), P = JSON.parse(readFileSync("src/break/programs.json", "utf8")), best = (q: { runs: { weld: number; plane: number; peak: number }[] }) => q.runs.find((r) => r.weld === 0.6 && r.plane === 2)!.peak;
    const fine = [0.4, 0.6, 0.8].map((weld) => ({ weld, plane: 1 })), cap = (m: number) => Math.max(...S.filter((q: { mass: number }) => q.mass <= m).map(best));
    for (const q of P.hook) q.runs = [...q.runs.filter((r: { plane: number }) => r.plane === 2), ...(await run(PARTS[0]!, q, fine, 0.3)).runs];
    writeFileSync("src/break/programs.json", JSON.stringify(P));
    const near = S.filter((q: { mass: number; runs: never[] }) => q.mass < 7 && best(q) > 0.9 * cap(q.mass)); console.log("near the front", near.length);
    for (const q of near) { q.runs = [...q.runs.filter((r: { plane: number }) => r.plane === 2), ...(await run(PARTS[0]!, q, fine, 0.4)).runs]; console.log(q.name, q.mass, q.runs.map((r: { peak: number }) => r.peak).join(" ")); writeFileSync("src/break/search.json", JSON.stringify(S)); }
  } else {
    const out: Record<string, unknown> = {};
    for (const p of PARTS) { out[p.id] = []; for (const g of PROGRAMS[p.id]!) { const q = await run(p, g, [...[0.25, 0.4, 0.6, 0.8, 1].map((weld) => ({ weld, plane: 2 })), { weld: 0.6, plane: 1 }], 0.3); (out[p.id] as unknown[]).push(q); console.log(p.id, q.name, q.mass, q.runs.map((r) => `${r.weld}/${r.plane}: ${r.peak}`).join("  ")); } }
    writeFileSync("src/break/programs.json", JSON.stringify(out));
  }
}, 3600000);
