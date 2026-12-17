// Prints per-time statistics of a scene (Node, Dawn), for catching blow-ups:
//   npm run trace -- --scene=fireball --res=64 --seconds=3 [--every=0.1] [--params=k:v,...]
import { applyScene, createFire, FireDirector } from "../src/setup.js";
import { isSceneKey, SCENES, type Scene } from "../src/scenes.js";
import { nodeDevice, parseArgs, readF32 } from "./common.js";

const args = parseArgs();
const key = typeof args.scene === "string" ? args.scene : "campfire";
if (!isSceneKey(key)) throw new Error(`unknown scene ${key}`);
const device = await nodeDevice();
const { sim, solver, renderer } = await createFire(device, Number(args.res ?? 64), (SCENES[key] as Scene).domain, { ...(args.tol ? { pressureTolerance: Number(args.tol) } : {}), ...(args.dense !== undefined ? { sparse: false } : {}) });
const director = new FireDirector();
director.load(solver, applyScene(renderer, key));
const overrides = (s: unknown) => Object.fromEntries((typeof s === "string" ? s.split(",") : []).map((kv) => { const [k, v] = kv.split(":"); return [k!, Number(v)]; }));
Object.assign(solver.params, overrides(args.params));
const hose = typeof args.hose === "string" ? args.hose.split(",").map(Number) : null;
const hoseAt = Number(args["hose-at"] ?? 0);
const hoseStop = Number(args["hose-stop"] ?? Infinity);
const dt = 1 / 60, every = Number(args.every ?? 0.1), seconds = Number(args.seconds ?? 3);
let next = every;
for (let t = 0; t < seconds; ) {
  const enc = device.createCommandEncoder();
  director.update(solver, dt);
  if (t >= hoseStop) sim.spray.sources.length = 0;
  if (hose && t >= hoseAt && t < hoseStop && !sim.spray.sources.some((w) => w.kind === "nozzle")) {
    sim.spray.sources.push({ kind: "nozzle", position: [hose[0]!, hose[1]!, hose[2]!], velocity: [hose[3]!, hose[4]!, hose[5]!], spread: 0.08, flow: hose[6] ?? 1.5, dropRadius: Number(args.drop ?? 5e-4) });
  }
  sim.step(enc, dt);
  const stats = solver.encodeStats(enc);
  device.queue.submit([enc.finish()]);
  if (stats) await solver.readStats();
  t += dt;
  if (t >= next - 1e-9) {
    next += every;
    const [q, v, ex, wet] = await Promise.all([readF32(device, solver.buffers.q), readF32(device, solver.buffers.velocity), readF32(device, solver.buffers.expansion), readF32(device, solver.buffers.ground)]);
    let tMax = 0, fuel = 0, smoke = 0, sMax = 0, nan = 0, uMax = 0, exMax = 0, steam = 0, hot = 0, misty = 0, mistMax = 0;
    const sat = (T: number) => (610.94 * Math.exp((17.625 * (T - 273.15)) / (T - 273.15 + 243.04))) / (461.5 * T);
    const cellVol = solver.grid.dx ** 3;
    for (let i = 0; i < q.length; i += 4) {
      if (!Number.isFinite(q[i]! + q[i + 1]! + q[i + 2]!)) { nan++; continue; }
      tMax = Math.max(tMax, q[i]!); fuel += q[i + 1]!; smoke += q[i + 2]!; sMax = Math.max(sMax, q[i + 2]!); steam += q[i + 3]! * cellVol; if (q[i]! > 900) hot++;
      const mist = Math.max(0, q[i + 3]! + 0.7 * sat(300) - sat(q[i]!)); mistMax = Math.max(mistMax, mist); if (mist * 150 > 1) misty++;
    }
    for (const x of v) { if (!Number.isFinite(x)) nan++; else uMax = Math.max(uMax, Math.abs(x)); }
    for (const x of ex) exMax = Math.max(exMax, x);
    let waterSum = 0, loadSum = 0, burning = 0, Tbmax = 0;
    for (let c = 0; c < wet.length; c += 4) { waterSum += wet[c]!; loadSum += wet[c + 2]!; Tbmax = Math.max(Tbmax, wet[c + 1]!); if (wet[c + 1]! > 700 && wet[c + 2]! > 0) burning++; }
    const water = waterSum * solver.grid.dx ** 2;
    const burningArea = burning * solver.grid.dx ** 2, fuelLeft = loadSum * solver.grid.dx ** 2;
    // water standing under the scene's first emitter (its footprint), kg/m^2
    const e0 = director.base[0];
    let under = 0, underN = 0;
    if (e0) {
      const [nx] = solver.grid.dims, ext = e0.halfExtents ?? [e0.radius, e0.radius, e0.radius];
      for (let k = 0; k < solver.grid.dims[2]; k++) for (let i = 0; i < nx; i++) {
        const x = (i + 0.5) * solver.grid.dx, z = (k + 0.5) * solver.grid.dx;
        if (Math.abs(x - e0.position[0]) < ext[0] && Math.abs(z - e0.position[2]) < ext[2]) { under += wet[4 * (i + nx * k)]!; underN++; }
      }
    }
    // fuel aloft (a tree: above 0.8 m): what is left of it, its water, and how hot it gets
    let aloft = "";
    if (args.aloft !== undefined) {
      const f = await readF32(device, solver.buffers.fuel);
      const [nx, ny] = solver.grid.dims, j0 = Math.ceil(0.8 / solver.grid.dx);
      let m = 0, m0 = 0, w = 0, T = 0, hotM = 0;
      for (let c = 0; c < f.length / 4; c++) {
        if (Math.floor(c / nx) % ny < j0 || f[4 * c + 3]! <= 0) continue;
        m += f[4 * c]!; m0 += f[4 * c + 3]!; w += f[4 * c + 2]!; T = Math.max(T, f[4 * c + 1]!); if (f[4 * c + 1]! > 600) hotM += f[4 * c]!;
      }
      const v = solver.grid.dx ** 3;
      aloft = `  aloft: ${(m * v).toFixed(1)}/${(m0 * v).toFixed(1)} kg, water ${(w * v).toFixed(1)} kg, Tmax ${T.toFixed(0)}, >600 K ${(hotM * v).toFixed(1)} kg`;
    }
    console.log(`t=${t.toFixed(2)}${aloft}  bed: burning ${burningArea.toFixed(2)} m2, fuel ${fuelLeft.toFixed(1)} kg, Tmax ${Tbmax.toFixed(0)}  flame cells ${hot}  steam ${(steam * 1000).toFixed(1)} g (mist: ${misty} cells >1/m, max ${(mistMax * 1000).toFixed(1)} g/m3)  ground water ${(water * 1000).toFixed(0)} g (fuel bed ${(under / Math.max(1, underN)).toFixed(2)} kg/m2)  Tmax ${tMax.toFixed(0)}  fuel ${fuel.toFixed(0)}  smoke ${smoke.toFixed(0)} (max ${sMax.toFixed(2)})  |u|max ${uMax.toFixed(1)}  expansion max ${exMax.toFixed(1)}  CG ${solver.lastIterations}/${solver.pressure.maxIterations}${nan ? `  NaN ${nan}` : ""}`);
  }
}
process.exit(0);
