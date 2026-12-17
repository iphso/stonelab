// npm run ocean-drift [-- --detail=3] [--seconds=24] [--every=2] [--gpu=auto]
//
// The open ocean's patch against the sea round it, over time: the mean height of the water's
// surface (each column's highest liquid cell) and the live white water, in bands by distance in
// from the patch's nearest sea side -- the outer half of the relaxation zone, its inner half,
// and the rest. The swell's mean is the sea's level, so any band rising above it while the others
// don't is water piling up where the patch meets the far-field sea (STATUS 2026-11-30: at
// detail 3, or past ~20 s at detail 2). Built as the film script builds it (offline, narrow band).
import { readBuffers } from "webgpu-compute-kit";
import { SCENES } from "@stonelab/physics/liquid/scene";
import { createSimulation, BENCH_SEED } from "@stonelab/physics/liquid/setup";
import { nodeDevice, parseArgs } from "./common.js";

const args = parseArgs();
const num = (k: string, d: number) => (typeof args[k] === "string" ? Number(args[k]) : d);
const detail = num("detail", 3);
const seconds = num("seconds", 24);
const every = num("every", 2);
const device = await nodeDevice();
const res = Math.round(SCENES.ocean.build().cellsPerMeter * detail);
const { solver, scene } = createSimulation(device, "ocean", { res, seed: BENCH_SEED, offline: true });
const g = solver.grid;
const zone = scene.sea!.waves!.zone;
const level = scene.sea!.level;
const bands = [
  { label: "zone outer", lo: 0, hi: zone / 2 },
  { label: "zone inner", lo: zone / 2, hi: zone },
  { label: "interior", lo: zone, hi: Infinity },
];
console.log(`ocean at ${res} cells/m (${g.nx}x${g.ny}x${g.nz}), sea level ${level} m, zone ${zone} m; mean surface - level (mm) and live white water by band`);
console.log(`t (s)  ${bands.map((b) => b.label.padStart(12)).join("")}   ${bands.map((b) => `${b.label} ww`.padStart(16)).join("")}`);
for (let t = every; t <= seconds + 1e-6; t += every) {
  while (solver.simTime < t - 1e-6) await solver.advanceFrameExact(Math.min(1 / 30, t - solver.simTime));
  const [types] = await readBuffers(device, [{ buffer: solver.cellType, byteLength: g.numCells * 4 }], "u32");
  const sum = bands.map(() => 0), n = bands.map(() => 0), ww = bands.map(() => 0);
  const bandOf = (x: number, z: number) => {
    const d = Math.min(x, z, g.nx * g.dx - x, g.nz * g.dx - z);
    return bands.findIndex((b) => d >= b.lo && d < b.hi);
  };
  for (let k = 0; k < g.nz; k++)
    for (let i = 0; i < g.nx; i++) {
      let top = -1;
      for (let j = g.ny - 1; j >= 0; j--) if ((types![i + g.nx * (j + g.ny * k)]! & 2) !== 0) { top = j; break; }
      const b = bandOf((i + 0.5) * g.dx, (k + 0.5) * g.dx);
      sum[b]! += (top + 1) * g.dx - level;
      n[b]!++;
    }
  if (solver.whitewater) {
    const [p] = await readBuffers(device, [{ buffer: solver.whitewater.positions, byteLength: solver.whitewater.capacity * 16 }]);
    for (let i = 0; i < p!.length; i += 4) if (p![i + 3]! > 0) ww[bandOf(p![i]!, p![i + 2]!)]!++;
  }
  console.log(`${t.toFixed(1).padStart(5)}  ${sum.map((s, b) => ((1000 * s) / n[b]!).toFixed(1).padStart(12)).join("")}   ${ww.map((w) => w.toLocaleString().padStart(16)).join("")}`);
}
device.destroy();
process.exit(0);
