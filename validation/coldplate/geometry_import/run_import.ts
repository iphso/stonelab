// Geometry import, end to end on the GPU (geometry.ts).
//   plate <L/min> [cell mm] (env EXT port stub m, default 20 mm; MINC min cells per gap, default 3): the demonstration U plate (plate_demo) written to STL files (body, lid,
//     coolant, mm), read back, imported and solved. Compare R, dp and the channel flows with the
//     hand-built case (BASELINE.md 2026-12-04: 139.5 mK/W / 0.21 kPa / 15.7% at 0.3 L/min, 89.1 / 1.39 / 22.2% at 1).
// (The round-pipe study of curved walls is run_pipe.ts.)
// Usage: npx vite-node run_import.ts plate 0.3 [0.5]
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { requestComputeDevice } from "webgpu-compute-kit";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { solveChtGpu, waterConductivity, waterViscosity } from "../../../packages/physics/src/coldplate/cht";
import { parallelPlate, type PlateSpec } from "../../../packages/physics/src/coldplate/cases/parallelPlate";
import { boxMesh, importPlate, importedMetrics, mergeMeshes } from "../../../packages/physics/src/coldplate/geometry";
import type { Box } from "../../../packages/physics/src/coldplate/grid";
import { parseMeshFile, writeStl } from "../../../packages/physics/src/mesh/io";

await selectNvidiaGpu("auto", 2048);
await installNodeWebGpu();
const { device } = await requestComputeDevice({ raiseLimits: ["maxStorageBuffersPerShaderStage"] });
const mode = process.argv[2] ?? "plate";
if (mode !== "plate") throw new Error("usage: run_import.ts plate <L/min> [cell mm] (the pipe study moved to run_pipe.ts)");
const water = { name: "water", rho: 998, cp: 4182, k: waterConductivity, mu: waterViscosity };
const out = new URL("./stl/", import.meta.url).pathname;
mkdirSync(out, { recursive: true });

if (mode === "plate") {
  const lpm = Number(process.argv[3] ?? 0.3), h = Number(process.argv[4] ?? 0.5) * 1e-3, ext = Number(process.env.EXT ?? 20e-3), minCells = Number(process.env.MINC ?? 3);
  // The demonstration plate, painted by parallelPlate; its boxes become three STL files.
  const spec: PlateSpec = {
    nCh: 10, wCh: 1e-3, wFin: 1e-3, hCh: 3e-3, lCh: 50e-3, base: 3e-3, lid: 2e-3, sideWall: 3e-3,
    header: { length: 6e-3 }, endWall: 3e-3, ports: "U", metal: { name: "copper", k: 390 }, coolant: water,
    flowRate: (lpm * 1e-3) / 60, Tin: 298.15, heaters: [{ rect: [19e-3, 49e-3, 0, 1], power: 200 }],
  };
  const ref = parallelPlate(spec), T = 20e-3;
  const PX = 2 * 3e-3 + 2 * 6e-3 + 50e-3, PY = 2 * 3e-3 + 10e-3 + 9e-3;
  const plate: Box = [0, PX, T, T + PY, 0, 8e-3];
  const clip = (b: Box): Box | null => {
    const c: Box = [Math.max(b[0], plate[0]), Math.min(b[1], plate[1]), Math.max(b[2], plate[2]), Math.min(b[3], plate[3]), Math.max(b[4], plate[4]), Math.min(b[5], plate[5])];
    return c[1] > c[0] && c[3] > c[2] && c[5] > c[4] ? c : null;
  };
  const mm = (b: Box): Box => [b[0] * 1e3, b[1] * 1e3, (b[2] - T) * 1e3, (b[3] - T) * 1e3, b[4] * 1e3, b[5] * 1e3];
  const names = ["body", "coolant", "lid"];
  for (const m of [0, 1, 2]) {
    const boxes = ref.boxes.filter((b) => b.material === m).map((b) => clip(b.box)).filter((b): b is Box => !!b).map(mm);
    writeFileSync(`${out}plate_${names[m]}.stl`, new Uint8Array(writeStl(mergeMeshes(boxes.map(boxMesh)))));
  }
  const load = (n: string) => { const b = readFileSync(`${out}plate_${n}.stl`); return parseMeshFile(`${n}.stl`, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); };
  const t0 = performance.now();
  const p = importPlate({
    parts: [{ name: "body", mesh: load("body"), material: 0 }, { name: "lid", mesh: load("lid"), material: 2 }, { name: "coolant", mesh: load("coolant"), material: 1 }],
    units: "mm", materials: [{ name: "copper", k: 390 }, { name: "water", k: 0.6 }, { name: "copper", k: 390 }], fluidMaterial: 1, coolant: water, Tin: 298.15,
    ports: [
      { name: "in", side: "y-", near: [6, 4.5], kind: "inlet", flowRate: spec.flowRate, extend: ext },
      { name: "out", side: "y-", near: [62, 4.5], kind: "outlet", extend: ext },
    ],
    heaters: [{ side: "z-", rect: [19, 49, 0, PY * 1e3], power: 200 }],
    cellSize: h, minCells,
  });
  const g = p.grid;
  console.log(`imported in ${((performance.now() - t0) / 1e3).toFixed(2)} s: ${g.nx}x${g.ny}x${g.nz} = ${g.n} cells (hand-built ${ref.grid.n}); planes ${p.diagnostics.planes}; leaks ${JSON.stringify(p.diagnostics.leaks)}; openings ${p.openings.length} (unused ${p.diagnostics.unusedOpenings})`);
  const t1 = performance.now();
  const r = await solveChtGpu(device, p, { log: console.log });
  const m = importedMetrics(p, r.flow.vel, r.flow.p, r.T);
  // Channel flows at mid-length (channels at y = 3 + 2k .. 4 + 2k mm, z 3..6 mm).
  const iF = (() => { let b = 0; for (let i = 0; i <= g.nx; i++) if (Math.abs(g.xf[i]! - 34e-3) < Math.abs(g.xf[b]! - 34e-3)) b = i; return b; })();
  const ch = Array.from({ length: 10 }, (_, k) => {
    let q = 0;
    for (let kk = 0; kk < g.nz; kk++) for (let j = 0; j < g.ny; j++) {
      const y = g.yc[j]!, z = g.zc[kk]!;
      if (y > 3e-3 + 2e-3 * k && y < 4e-3 + 2e-3 * k && z > 3e-3 && z < 6e-3) q += r.flow.vel[0]![iF + (g.nx + 1) * (j + g.ny * kk)]! * g.dy[j]! * g.dz[kk]!;
    }
    return q;
  });
  const mean = ch.reduce((a, b) => a + b, 0) / 10;
  console.log(`U ${lpm} L/min imported: ${((performance.now() - t1) / 1e3).toFixed(1)} s, ${r.couplings} couplings; dp ${(m.dp / 1e3).toFixed(2)} kPa; heater max ${(m.heaterMax - 273.15).toFixed(2)} mean ${(m.heaterMean - 273.15).toFixed(2)} C; R ${(m.resistance * 1e3).toFixed(1)} mK/W; outlet flow ${(m.outletFlow[0]! / spec.flowRate).toFixed(6)} of inlet; closure ${r.audit.closure.toExponential(1)}${r.unsteady ? (r.unsteady.fluctuation > 1e-3 ? `; UNSTEADY: time-averaged over ${r.unsteady.steps} steps, fluctuation ${r.unsteady.fluctuation.toExponential(1)} of max |u|` : `; steady state reached by time-stepping (${r.unsteady.steps} steps, fluctuation ${r.unsteady.fluctuation.toExponential(1)})`) : ""}`);
  console.log(`   channel flow / mean: ${ch.map((q) => (q / mean).toFixed(3)).join(" ")}  (spread ${(((Math.max(...ch) - Math.min(...ch)) / mean) * 100).toFixed(1)}%)`);
}
process.exit(0);
