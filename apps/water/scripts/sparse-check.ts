// npm run sparse:check [-- --scene=dambreak] [--res=48] [--seconds=4] [--calibrate] [--compare=p2g:atomic,tiled]
//
// Physics A/B of the sparse grid (SolverSettings.sparseGrid): runs one scene twice from the
// same seed, sparse on and off, and prints a particle census each second -- liquid volume
// (liquid cells), bulk particles per cell, porosity, max speed, escapes -- plus how far the
// two runs' particles have drifted apart (RMS position difference; the sparse runs differ
// in rounding and in extrapolation outside its region, and a splash amplifies any change).
// --calibrate instead compares two dense runs differing only in rounding (the pressure
// solve's dot products summed in another order, kit fusion "cg" on/off): the drift any
// change at all grows into.
// --compare=option:a,b instead runs two values of any SimulationOptions field (two values).

import { particleCensus } from "@stonelab/physics/liquid/census";
import type { SceneKey } from "@stonelab/physics/liquid/scene";
import { createSimulation, BENCH_SEED, advanceTo } from "@stonelab/physics/liquid/setup";
import { nodeDevice, parseArgs } from "./common.js";

const args = parseArgs();
const sceneKey = (typeof args.scene === "string" ? args.scene : "dambreak") as SceneKey;
const res = typeof args.res === "string" ? Number(args.res) : undefined;
const seconds = Number(args.seconds ?? 4);

const device = await nodeDevice();

const [compareKey, compareValues] = typeof args.compare === "string" ? args.compare.split(":") : [];
const parseValue = (v: string) => (v === "true" ? true : v === "false" ? false : Number.isNaN(Number(v)) ? v : Number(v));
const variants = compareKey
  ? compareValues!.split(",").map((v) => ({ label: v.slice(0, 6), options: { [compareKey]: parseValue(v) } }))
  : args.calibrate
  ? [
      { label: "cg", options: { sparseGrid: false, pressureFusion: "smooth,prolong,cg" } },
      { label: "no cg", options: { sparseGrid: false, pressureFusion: "smooth,prolong" } },
    ]
  : [
      { label: "sparse", options: { sparseGrid: true } },
      { label: "dense", options: { sparseGrid: false } },
    ];
const runs = variants.map((v) => ({ label: v.label, ...createSimulation(device, sceneKey, { res, seed: BENCH_SEED, ...v.options }) }));
console.log(`${sceneKey} at ${runs[0]!.scene.cellsPerMeter} cells/m, ${runs[0]!.solver.numParticles.toLocaleString()} particles`);
console.log("t (s)  run     liquid cells  bulk ppc  porosity  max speed  outside  non-finite   rms drift (cells)");
for (let t = 1; t <= seconds; t++) {
  const diags: Awaited<ReturnType<(typeof runs)[number]["solver"]["readDiagnostics"]>>[] = [];
  for (const run of runs) {
    await advanceTo(device, run.solver, t);
    diags.push(await run.solver.readDiagnostics());
  }
  const n = runs[0]!.solver.numParticles;
  let sq = 0;
  for (let i = 0; i < n; i++) for (let a = 0; a < 3; a++) sq += (diags[0]!.positions[i * 4 + a]! - diags[1]!.positions[i * 4 + a]!) ** 2;
  const drift = Math.sqrt(sq / n) / runs[0]!.solver.grid.dx;
  runs.forEach((run, r) => {
    const d = diags[r]!;
    const c = particleCensus(run.scene, run.solver.grid, d.positions, d.velocities, run.solver.numParticles);
    const liquid = d.cellType.reduce((s: number, v: number) => s + ((v & 2) !== 0 ? 1 : 0), 0);
    console.log(
      `${String(t).padStart(5)}  ${run.label.padEnd(6)}  ${liquid.toLocaleString().padStart(12)}  ${c.bulkPpc.toFixed(3).padStart(8)}  ${c.porosity.toFixed(4).padStart(8)}  ${c.maxSpeed.toFixed(3).padStart(9)}  ${String(c.outside).padStart(7)}  ${String(c.nonFinite).padStart(10)}` +
        (r === 0 ? `   ${drift.toFixed(3).padStart(17)}` : ""),
    );
  });
}
device.destroy();
process.exit(0);
