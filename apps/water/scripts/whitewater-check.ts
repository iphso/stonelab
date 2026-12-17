// npm run whitewater:check [-- --scene=double] [--detail=1,3] [--seconds=4] [--gpu=auto]
//
// White water against resolution: one scene at several details (multiples of its own cells per
// meter, as the film script's `detail`), each built and stepped as the film script does
// (advanceFrameExact), printing every second the live white-water particles per surface cell
// (liquid cells with an air neighbour). Foam renders by particles per cell volume
// (render-shaders.ts foamNorm), so this ratio is what has to hold level as the grid gets finer
// for a finer film to look as white as the gallery's (whitewater.ts whitewaterRefinement).
import { readBuffers } from "webgpu-compute-kit";
import { SCENES, type SceneKey } from "@stonelab/physics/liquid/scene";
import { createSimulation, BENCH_SEED } from "@stonelab/physics/liquid/setup";
import { nodeDevice, parseArgs } from "./common.js";

const args = parseArgs();
const sceneKey = (typeof args.scene === "string" ? args.scene : "double") as SceneKey;
const details = (typeof args.detail === "string" ? args.detail : "1,3").split(",").map(Number);
const seconds = Number(args.seconds ?? 4);
const device = await nodeDevice();
const base = SCENES[sceneKey].build().cellsPerMeter;
const rows: string[][] = [];
for (const detail of details) {
  const res = Math.round(base * detail);
  const { solver } = createSimulation(device, sceneKey, { res, seed: BENCH_SEED, offline: true });
  const g = solver.grid;
  const row = [`${detail}x (${res}/m)`];
  for (let t = 1; t <= seconds; t++) {
    while (solver.simTime < t - 1e-6) await solver.advanceFrameExact(Math.min(1 / 30, t - solver.simTime));
    const [types] = await readBuffers(device, [{ buffer: solver.cellType, byteLength: g.numCells * 4 }], "u32");
    const liquid = (i: number, j: number, k: number) => i >= 0 && j >= 0 && k >= 0 && i < g.nx && j < g.ny && k < g.nz && (types![i + g.nx * (j + g.ny * k)]! & 2) !== 0;
    let surface = 0;
    for (let k = 0; k < g.nz; k++)
      for (let j = 0; j < g.ny; j++)
        for (let i = 0; i < g.nx; i++)
          if (liquid(i, j, k) && (!liquid(i + 1, j, k) || !liquid(i - 1, j, k) || !liquid(i, j + 1, k) || (j > 0 && !liquid(i, j - 1, k)) || !liquid(i, j, k + 1) || !liquid(i, j, k - 1))) surface++;
    let alive = 0;
    if (solver.whitewater) {
      const [ww] = await readBuffers(device, [{ buffer: solver.whitewater.positions, byteLength: solver.whitewater.capacity * 16 }]);
      for (let i = 3; i < ww!.length; i += 4) if (ww![i]! > 0) alive++;
    }
    row.push(`${(alive / Math.max(surface, 1)).toFixed(3)} (${alive.toLocaleString()})`);
  }
  rows.push(row);
  solver.destroy();
}
console.log(`${sceneKey}: live white water per surface cell (live count), by second`);
for (const r of rows) console.log(r.map((c, i) => (i === 0 ? c.padEnd(14) : c.padStart(20))).join(""));
device.destroy();
process.exit(0);
