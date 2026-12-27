// Measures a fire against the correlations fire science uses for real ones:
//   npm run validate -- [--scene=campfire] [--res=96] [--warmup=3] [--seconds=6] [--params=k:v,...]
// - heat release rate Q (kW): sum of the reaction field x the heat per fuel unit
// - radiative fraction chi_r = radiated / Q   (wood and pool fires: ~0.2-0.35)
// - mean flame height: where the flame (T > 1100 K) is present 50% of the time (Heskestad's
//   definition), against L = 0.235 Q^(2/5) - 1.02 D   (Heskestad 1983/2016)
// - centreline: peak time-mean upward velocity against McCaffrey's ~1.9 Q^(1/5) m/s in the
//   intermittent region, and time-mean temperature in the continuous flame (~1100-1250 K)
import { applyScene, createFire, FireDirector } from "../src/setup.js";
import { isSceneKey, SCENES, type Scene } from "../src/scenes.js";
import { nodeDevice, parseArgs, readF32 } from "./common.js";

const args = parseArgs();
const key = typeof args.scene === "string" ? args.scene : "campfire";
if (!isSceneKey(key)) throw new Error(`unknown scene ${key}`);
const device = await nodeDevice();
const { sim, solver, renderer } = await createFire(device, Number(args.res ?? 96), (SCENES[key] as Scene).domain, { ...(args.tol ? { pressureTolerance: Number(args.tol) } : {}), ...(typeof args.smoother === "string" ? { pressureSmoother: args.smoother as "jacobi" | "rbgs" } : {}), ...(args.dense !== undefined ? { sparse: false } : {}) });
const director = new FireDirector();
director.load(solver, applyScene(renderer, key));
const ov = (s: unknown) => Object.fromEntries((typeof s === "string" ? s.split(",") : []).map((kv) => { const [k, v] = kv.split(":"); return [k!, v === "true" ? true : v === "false" ? false : Number(v)]; }));
Object.assign(solver.params, ov(args.params));
const g = solver.grid, [nx, ny, nz] = g.dims, dx = g.dx, V = dx ** 3;
const dt = 1 / Number(args.hz ?? 60), warm = Number(args.warmup ?? 3), seconds = Number(args.seconds ?? 6);
const step = () => {
  const enc = device.createCommandEncoder();
  director.update(solver, dt);
  sim.step(enc, dt);
  device.queue.submit([enc.finish()]);
};
for (let t = 0; t < warm; t += dt) step();
// fire centre and diameter from the first bed (or emitter)
const bed = solver.beds[0], em = solver.emitters[0];
const deps = solver.deposits;
const dep = deps.length ? [deps.reduce((a, d) => a + d.center[0], 0) / deps.length, deps.reduce((a, d) => a + d.center[2], 0) / deps.length] : null;
const cx = bed ? bed.center[0] : dep ? dep[0]! : em ? em.position[0] : g.size[0] / 2, cz = bed ? bed.center[1] : dep ? dep[1]! : em ? em.position[2] : g.size[2] / 2;
// the fire's area: the fuel that is burning (bed hotter than 700 K with fuel left), else the
// first bed's or emitter's footprint
const gnd = await readF32(device, solver.buffers.ground);
let burningCols = 0;
for (let c = 0; c < gnd.length; c += 4) if (gnd[c + 1]! > 700 && gnd[c + 2]! > 0) burningCols++;
const area = burningCols > 4 ? burningCols * g.dx * g.dx : bed ? (bed.halfExtents ? 4 * bed.halfExtents[0] * bed.halfExtents[1] : Math.PI * (bed.radius ?? 0.3) ** 2) : Math.PI * (em?.radius ?? 0.3) ** 2;
const D = Math.sqrt((4 * area) / Math.PI);
const ci = Math.min(nx - 1, Math.floor(cx / dx)), ck = Math.min(nz - 1, Math.floor(cz / dx));
const r = Math.max(1, Math.round(0.08 / dx)); // centreline: a ~16 cm column
const P = solver.params, cpEff = 1300, rhoA = 1.2;
const wField = new Float64Array(g.cells);
const present = new Float64Array(ny), meanT = new Float64Array(ny), meanW = new Float64Array(ny), meanO = new Float64Array(ny), meanF = new Float64Array(ny), maxT = new Float64Array(ny);
let Qsum = 0, radSum = 0, samples = 0;
for (let t = 0; t < seconds; t += 0.1) {
  for (let k = 0; k < 6; k++) step();
  const [q, vel, reaction, q2] = await Promise.all([readF32(device, solver.buffers.q), readF32(device, solver.buffers.velocity), readF32(device, solver.buffers.reaction), readF32(device, solver.buffers.q2)]);
  let Q = 0, rad = 0;
  for (let c = 0; c < g.cells; c++) {
    Q += reaction[2 * c]! * P.heatRelease * rhoA * cpEff * V;
    rad += reaction[2 * c + 1]! * V;
  }
  Qsum += Q; radSum += rad; samples++;
  for (let j = 0; j < ny; j++) {
    let flame = false, Tc = 0, wc = 0, n = 0, oc = 0, fc = 0;
    for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
      const c = g.cellIndex(i, j, k);
      if (q[4 * c]! > 1100) flame = true;
      wField[c]! += 0.5 * (vel[g.faceIndex(1, i, j, k)]! + vel[g.faceIndex(1, i, j + 1, k)]!);
      if (Math.abs(i - ci) <= r && Math.abs(k - ck) <= r) {
        Tc += q[4 * c]!; oc += q2[4 * c]!; fc += q[4 * c + 1]!; maxT[j] = Math.max(maxT[j]!, q[4 * c]!);
        wc += 0.5 * (vel[g.faceIndex(1, i, j, k)]! + vel[g.faceIndex(1, i, j + 1, k)]!);
        n++;
      }
    }
    if (flame) present[j]!++;
    meanT[j]! += Tc / n;
    meanW[j]! += wc / n; meanO[j]! += oc / n; meanF[j]! += fc / n;
  }
}
const Q = Qsum / samples / 1000; // kW
let L = 0;
for (let j = 0; j < ny; j++) if (present[j]! / samples >= 0.5) L = (j + 1) * dx;
let wMax = 0, wAt = 0;
for (let j = 0; j < ny; j++) if (meanW[j]! / samples > wMax) { wMax = meanW[j]! / samples; wAt = (j + 0.5) * dx; }
// the plume's axis wherever it actually is: the highest time-mean upward velocity anywhere
let wAxis = 0;
for (let c = 0; c < g.cells; c++) wAxis = Math.max(wAxis, wField[c]! / samples);
const Lh = 0.235 * Q ** 0.4 - 1.02 * D;
const wMc = 1.9 * Q ** 0.2;
// mean centreline T in the continuous-flame region of McCaffrey: z / Q^(2/5) < 0.08
const zCont = 0.08 * Q ** 0.4;
let Tcont = 0, nc = 0;
for (let j = 0; j < ny; j++) if ((j + 0.5) * dx < zCont && (j + 0.5) * dx > 0.05) { Tcont += meanT[j]! / samples; nc++; }
const row = (name: string, sim: string, ref: string) => console.log(`${name.padEnd(28)} ${sim.padStart(10)}   ${ref}`);
console.log(`\n${key}: ${g.dims.join("x")}, dx ${(dx * 100).toFixed(1)} cm, D ${D.toFixed(2)} m, ${samples} samples over ${seconds} s`);
row("heat release Q", `${Q.toFixed(0)} kW`, "");
row("radiative fraction", `${((radSum / samples / 1000) / Q).toFixed(2)}`, "0.20-0.35 (wood, pool fires)");
row("mean flame height", `${L.toFixed(2)} m`, `Heskestad ${Lh.toFixed(2)} m`);
row("peak mean centreline w", `${wMax.toFixed(1)} m/s`, `McCaffrey ~${wMc.toFixed(1)} m/s (at ${wAt.toFixed(2)} m)`);
row("peak time-mean w anywhere", `${wAxis.toFixed(1)} m/s`, `(the plume axis, wherever it wandered)`);
row("mean T, continuous flame", `${nc ? (Tcont / nc).toFixed(0) : "n/a"} K`, `McCaffrey ~1100-1250 K (below ${zCont.toFixed(2)} m)`);
if (args.profile) {
  console.log("  z (m)   mean T   max T   oxygen   fuel    w");
  for (let j = 0; j < ny; j += Math.max(1, Math.round(0.15 / dx))) console.log(`  ${((j + 0.5) * dx).toFixed(2).padStart(5)}  ${(meanT[j]! / samples).toFixed(0).padStart(6)}  ${maxT[j]!.toFixed(0).padStart(6)}   ${(meanO[j]! / samples).toFixed(2).padStart(5)}  ${(meanF[j]! / samples).toFixed(2).padStart(5)}  ${(meanW[j]! / samples).toFixed(1).padStart(5)}`);
}
process.exit(0);
