// npm run ocean-drift [-- --detail=3] [--seconds=24] [--every=2] [--roam=0] [--scene=ocean] [--cfl=4] [--gpu=auto]
//
// The open ocean's patch against the sea round it, over time: the mean height of the water's
// surface (each column's highest liquid cell) and the live white water, in bands by distance in
// from the patch's nearest sea side -- the outer half of the relaxation zone, its inner half,
// and the rest. The swell's mean is the sea's level, so any band rising above it while the others
// don't is water piling up where the patch meets the far-field sea (STATUS 2026-11-30: at
// detail 3, or past ~20 s at detail 2). Built as the film script builds it (offline, narrow band).
// --roam=V sails the window across the sea at V m/s (along +x, then turning a quarter every 20 s),
// shifted by whole cells after each frame as the live app's TankMover follows small moves.
import { readBuffers } from "webgpu-compute-kit";
import { PARTICLES_PER_CELL, SCENES, type SceneKey } from "@stonelab/physics/liquid/scene";
import { CELL_MASS_UNITS, NB_COUNT } from "@stonelab/physics/liquid/narrowband";
import { createSimulation, BENCH_SEED } from "@stonelab/physics/liquid/setup";
import { nodeDevice, parseArgs } from "./common.js";

const args = parseArgs();
const num = (k: string, d: number) => (typeof args[k] === "string" ? Number(args[k]) : d);
const detail = num("detail", 3);
const seconds = num("seconds", 24);
const every = num("every", 2);
const roam = num("roam", 0);
const device = await nodeDevice();
const sceneKey = (typeof args.scene === "string" ? args.scene : "ocean") as SceneKey;
const res = Math.round(SCENES[sceneKey].build().cellsPerMeter * detail);
const { solver, scene } = createSimulation(device, sceneKey, { res, seed: BENCH_SEED, offline: true, cfl: num("cfl", 4) });
const g = solver.grid;
const zone = scene.sea!.waves!.zone;
const level = scene.sea!.level;
const bands = [
  { label: "zone outer", lo: 0, hi: zone / 2 },
  { label: "zone inner", lo: zone / 2, hi: zone },
  { label: "interior", lo: zone, hi: Infinity },
];
let travelled = 0;
// The tank's liquid in cells: live particles plus the grid-carried (virtual) mass.
let deepFill = NaN, maxFill = 0, maxAt = "", live = 0;
async function liquidCells(): Promise<number> {
  if (!solver.nb) return solver.numParticles / PARTICLES_PER_CELL;
  const [counts, mass] = await readBuffers(device, [
    { buffer: solver.nb.counts, byteLength: NB_COUNT.SIZE * 4 },
    { buffer: solver.nb.virtualMass, byteLength: g.numCells * 4 },
  ], "i32");
  let m = 0, deep = 0, full = 0;
  maxFill = 0;
  live = counts![NB_COUNT.LIVE]!;
  for (let i = 0; i < mass!.length; i++) {
    if (mass![i]! / CELL_MASS_UNITS > maxFill) {
      maxFill = mass![i]! / CELL_MASS_UNITS;
      maxAt = `${i % g.nx},${Math.floor(i / g.nx) % g.ny},${Math.floor(i / (g.nx * g.ny))}`;
    }
    m += mass![i]!;
    // Deep cells (a full cell's mass or near it): how full the grid packs them, on average.
    if (mass![i]! > 0.5 * CELL_MASS_UNITS) { deep += mass![i]!; full++; }
  }
  deepFill = deep / Math.max(full, 1) / CELL_MASS_UNITS;
  return counts![NB_COUNT.LIVE]! / PARTICLES_PER_CELL + m / CELL_MASS_UNITS;
}
const mass0 = await liquidCells();
console.log(`${sceneKey} at ${res} cells/m (${g.nx}x${g.ny}x${g.nz}), sea level ${level} m, zone ${zone} m; mean surface - level (mm) and live white water by band`);
console.log(`t (s)  ${bands.map((b) => b.label.padStart(12)).join("")}   ${bands.map((b) => `${b.label} ww`.padStart(16)).join("")}      mass  deep fill`);
for (let t = every; t <= seconds + 1e-6; t += every) {
  while (solver.simTime < t - 1e-6) {
    await solver.advanceFrameExact(Math.min(1 / 30, t - solver.simTime));
    // Sailing: whole cells along this leg's way, as far as the window lags roam * time.
    const cells = Math.trunc((roam * solver.simTime - travelled) / g.dx);
    if (cells > 0) {
      const [ax, az] = ([[1, 0], [0, 1], [-1, 0], [0, -1]] as const)[Math.floor(solver.simTime / 20) % 4]!;
      solver.shiftWindow(ax * cells, az * cells);
      travelled += cells * g.dx;
    }
  }
  const [types] = await readBuffers(device, [{ buffer: solver.cellType, byteLength: g.numCells * 4 }], "u32");
  let tallest = { h: -Infinity, at: "" };
  const sum = bands.map(() => 0), sq = bands.map(() => 0), n = bands.map(() => 0), ww = bands.map(() => 0);
  const bandOf = (x: number, z: number) => {
    const d = Math.min(x, z, g.nx * g.dx - x, g.nz * g.dx - z);
    return bands.findIndex((b) => d >= b.lo && d < b.hi);
  };
  for (let k = 0; k < g.nz; k++)
    for (let i = 0; i < g.nx; i++) {
      let top = -1;
      for (let j = g.ny - 1; j >= 0; j--) if ((types![i + g.nx * (j + g.ny * k)]! & 2) !== 0) { top = j; break; }
      const b = bandOf((i + 0.5) * g.dx, (k + 0.5) * g.dx);
      if ((top + 1) * g.dx - level > tallest.h) tallest = { h: (top + 1) * g.dx - level, at: `${((i + 0.5) * g.dx).toFixed(1)},${((k + 0.5) * g.dx).toFixed(1)}` };
      sum[b]! += (top + 1) * g.dx - level;
      sq[b]! += ((top + 1) * g.dx - level) ** 2;
      n[b]!++;
    }
  if (solver.whitewater) {
    const [p] = await readBuffers(device, [{ buffer: solver.whitewater.positions, byteLength: solver.whitewater.capacity * 16 }]);
    for (let i = 0; i < p!.length; i += 4) if (p![i + 3]! > 0) ww[bandOf(p![i]!, p![i + 2]!)]!++;
  }
  const mass = (100 * (await liquidCells())) / mass0;
  console.log(`${t.toFixed(1).padStart(5)}  ${sum.map((s, b) => ((1000 * s) / n[b]!).toFixed(1).padStart(12)).join("")}   ${ww.map((w) => w.toLocaleString().padStart(16)).join("")}  ${mass.toFixed(2).padStart(8)}  ${deepFill.toFixed(4).padStart(9)} (max ${maxFill.toFixed(2)} at ${maxAt})  Hs ${sq.map((q, b) => (4 * Math.sqrt(q / n[b]! - (sum[b]! / n[b]!) ** 2)).toFixed(2)).join(" ")} m  highest ${tallest.h.toFixed(2)} m at ${tallest.at}  ${live.toLocaleString()} particles of ${solver.capacity.toLocaleString()}`);
}
device.destroy();
process.exit(0);
