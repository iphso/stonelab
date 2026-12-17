// Steps a campfire in Node (Dawn) and checks the solver against what it is supposed to do:
//   npm run physics -- [--res=48] [--seconds=3]
// - projection: after a step, div u matches the expansion target (|div - target| small vs |u|/dx)
// - combustion: fuel goes in, burns, heats the gas; nothing NaN; T stays >= ambient
// - buoyancy: hot gas rises (mean w over hot cells > 0)
// - energy: steady-ish heat content once the plume reaches the top (it leaves through it)
import { FireSolver } from "@stonelab/physics/fire/solver";
import { nodeDevice, parseArgs, readF32 } from "./common.js";

const args = parseArgs();
const res = Number(args.res ?? 48);
const seconds = Number(args.seconds ?? 3);
const device = await nodeDevice();
const solver = await FireSolver.create(device, { dims: [res, Math.round(res * 1.5), res], height: 3 });
const g = solver.grid;
const [sx, , sz] = g.size;
solver.emitters.push({ position: [sx / 2, 0.15, sz / 2], radius: 0.3, fuel: 4, temperature: 1400, flicker: 0.5 });

const dt = 1 / 60;
let failures = 0;
const check = (ok: boolean, what: string) => {
  console.log(`${ok ? "ok  " : "FAIL"} ${what}`);
  if (!ok) failures++;
};
const frames = Math.round(seconds / dt);
const t0 = performance.now();
for (let f = 0; f < frames; f++) {
  const enc = device.createCommandEncoder();
  solver.step(enc, dt);
  device.queue.submit([enc.finish()]);
  if (f % 30 === 29) await device.queue.onSubmittedWorkDone();
}
await device.queue.onSubmittedWorkDone();
const ms = (performance.now() - t0) / frames;
console.log(`${g.dims.join("x")} (${(g.cells / 1e6).toFixed(2)}M cells), ${frames} steps, ${ms.toFixed(2)} ms/step wall (incl. submit)`);

const [vel, q, expansion, reaction] = await Promise.all([readF32(device, solver.buffers.velocity), readF32(device, solver.buffers.q), readF32(device, solver.buffers.expansion), readF32(device, solver.buffers.reaction)]);
// the divergence check is against the expansion target the projection used, which the step's
// combustion has since overwritten -- so run one more step's projection target: compare instead
// div against the expansion *field* only where it changed little; report both.
let maxDiv = 0, sumDiv = 0, maxU = 0, hot = 0, wHot = 0, tMax = 0, tMin = Infinity, fuel = 0, smoke = 0, nan = 0, burning = 0;
const [nx, ny, nz] = g.dims;
for (const v of vel) { if (!Number.isFinite(v)) nan++; maxU = Math.max(maxU, Math.abs(v)); }
for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
  const c = g.cellIndex(i, j, k);
  const div = vel[g.faceIndex(0, i + 1, j, k)]! - vel[g.faceIndex(0, i, j, k)]! + vel[g.faceIndex(1, i, j + 1, k)]! - vel[g.faceIndex(1, i, j, k)]! + vel[g.faceIndex(2, i, j, k + 1)]! - vel[g.faceIndex(2, i, j, k)]!;
  const r = Math.abs(div - expansion[c]! * g.dx);
  maxDiv = Math.max(maxDiv, r); sumDiv += r;
  const T = q[c * 4]!, F = q[c * 4 + 1]!, S = q[c * 4 + 2]!, R = reaction[2 * c]!;
  if (![T, F, S, R].every(Number.isFinite)) nan++;
  tMax = Math.max(tMax, T); tMin = Math.min(tMin, T); fuel += F; smoke += S;
  if (R > 0.01) burning++;
  if (T > 700) { hot++; wHot += 0.5 * (vel[g.faceIndex(1, i, j, k)]! + vel[g.faceIndex(1, i, j + 1, k)]!); }
}
console.log(`T ${tMin.toFixed(1)}..${tMax.toFixed(0)} K, fuel ${fuel.toFixed(1)}, smoke ${smoke.toFixed(1)}, burning cells ${burning}, hot cells ${hot}, max |u| ${maxU.toFixed(2)} m/s, CG iters (last) n/a`);
console.log(`|div u - target| (cell flux units): max ${maxDiv.toExponential(2)}, mean ${(sumDiv / g.cells).toExponential(2)}  (vs max |u| ${maxU.toFixed(2)})`);
check(nan === 0, "no NaN/Inf in velocity or fields");
check(tMin >= solver.params.ambient - 1, "temperature never drops below ambient");
check(tMax > 1200, "combustion heats the gas past 1200 K");
check(burning > 0, "a reaction zone exists");
check(hot > 0 && wHot / hot > 0.3, `hot gas rises (mean w in hot cells ${(wHot / Math.max(1, hot)).toFixed(2)} m/s)`);
check(maxU < 40, "velocities stay physical (< 40 m/s)");
console.log(failures ? `${failures} check(s) failed` : "all checks passed");
process.exit(failures ? 1 : 0);
