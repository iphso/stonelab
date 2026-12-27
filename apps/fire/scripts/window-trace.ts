// Runs a scene with the window following the fire (window.ts), in Node (Dawn), and reports
// every window change and the fuel accounting across them:
//   npm run window-trace -- [--scene=wildfire] [--res=64] [--seconds=60] [--every=5]
//   --profile: GPU time per pass at each report (one step + a 960x600 render from the app's camera)
import { activityDims } from "@stonelab/physics/grid/activity";
import { HdrPost } from "@stonelab/render/post/post";
import { groupByLabel, TimestampProfiler } from "webgpu-compute-kit";
import { applyScene, cameraFor, createFire, FireDirector } from "../src/setup.js";
import { FireSim } from "@stonelab/physics/fire/sim";
import type { FireSolverOptions } from "@stonelab/physics/fire/solver";
import { FireRenderer } from "@stonelab/render/fire/renderer";
import { isSceneKey, SCENES, type Scene } from "../src/scenes.js";
import { migrate, WindowManager } from "@stonelab/physics/fire/window";
import { prewarm } from "@stonelab/physics/stack/pipelines";
import { mkdirSync, writeFileSync } from "node:fs";
import { nodeDevice, parseArgs, png, readF32 } from "./common.js";

const args = parseArgs();
if (args.timings !== undefined) (globalThis as { __windowTimings?: boolean }).__windowTimings = true;
const key = typeof args.scene === "string" ? args.scene : "wildfire";
if (!isSceneKey(key)) throw new Error(`unknown scene ${key}`);
const device = await nodeDevice();
// --smoother=jacobi|rbgs: the pressure solve's (GridPoissonOptions.smoother), for A/B runs
const pressure: Partial<FireSolverOptions> = typeof args.smoother === "string" ? { pressureSmoother: args.smoother as FireSolverOptions["pressureSmoother"] } : {};
let { sim, solver, renderer } = await createFire(device, Number(args.res ?? 64), (SCENES[key] as Scene).domain, pressure);
const director = new FireDirector();
const surface = sim.surface;
/** A fire at an explicit window (the app's FireWorld does this in the background). */
const createFireAt = async (d: GPUDevice, opts: FireSolverOptions) => {
  const s = await FireSim.create(d, { ...opts, ...pressure, surface });
  return { sim: s, solver: s.solver, renderer: new FireRenderer(d, s) };
};
director.load(solver, applyScene(renderer, key));
const windows = new WindowManager();
// the app's budgets (physics fire/world.ts)
{
  const base = Number(args.res ?? 64) ** 3 * 1.5;
  windows.options.budget = Math.min(6e6, 3 * base);
  windows.options.smokeBudget = Math.min(windows.options.budget, 1.25 * base);
}
const post = new HdrPost(device, "rgba8unorm");
post.resize(960, 600);
const camera = cameraFor(solver.grid.size);
async function profile(): Promise<string> {
  const prof = new TimestampProfiler(device, 128);
  const enc = device.createCommandEncoder();
  solver.step(enc, dt, prof);
  renderer.encode(enc, post.hdrView, 960, 600, camera.viewProj(1.6), camera.eye, solver.time, prof);
  prof.resolve(enc);
  device.queue.submit([enc.finish()]);
  const rows = groupByLabel(await prof.readResults());
  prof.destroy();
  const ms = (r: { totalMicroseconds: number }) => r.totalMicroseconds / 1000;
  const sim = rows.filter((r) => !r.label.startsWith("r:")), ren = rows.filter((r) => r.label.startsWith("r:"));
  const sum = (a: typeof rows) => a.reduce((s, r) => s + ms(r), 0);
  const top = (a: typeof rows) => [...a].sort((x, y) => ms(y) - ms(x)).slice(0, 6).map((r) => `${r.label} ${ms(r).toFixed(2)}`).join(", ");
  return `    sim ${sum(sim).toFixed(2)} ms [${top(sim)}]\n    render ${sum(ren).toFixed(2)} ms [${top(ren)}]`;
}
const dt = 1 / 60, seconds = Number(args.seconds ?? 60), every = Number(args.every ?? 5);
const fuelKg = async () => {
  const f = await readF32(device, solver.buffers.fuel);
  let m = 0, laid = 0;
  for (let i = 0; i < f.length; i += 4) { m += f[i]!; laid += f[i + 3]!; }
  let paged = 0, pagedLaid = 0;
  for (const p of windows.pages.values()) for (let i = 0; i < p.fuel.length; i += 4) { paged += p.fuel[i]!; pagedLaid += p.fuel[i + 3]!; }
  const v = solver.grid.dx ** 3;
  return { window: m * v, laid: laid * v, paged: paged * v, pagedLaid: pagedLaid * v };
};
// --maps=dir: a top-down picture of the world (0.25 m pixels over the scene's 60 m) at each
// report -- red = ground burnt, green = solid fuel temperature, blue = flame gas in the lowest
// metre, white = the window's outline. Pages (fuel out of the window) are drawn burnt-only.
const world = new Float32Array(240 * 240 * 3);
const writeMap = async (dir: string, t: number, q: Float32Array) => {
  mkdirSync(dir, { recursive: true });
  const g = solver.grid, [nx, ny, nz] = g.dims, dx = g.dx, o = solver.origin, px = 0.25;
  const fuel = await readF32(device, solver.buffers.fuel);
  const W = 240;
  // fade the gas/temperature channels outside the window (they are only known inside)
  for (let i = 0; i < W * W; i++) { world[3 * i + 1] = 0; world[3 * i + 2] = 0; }
  const cols = new Map<number, [number, number, number, number]>();
  for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
    const X = Math.floor((o[0] + (i + 0.5) * dx) / px), Z = Math.floor((o[2] + (k + 0.5) * dx) / px);
    if (X < 0 || Z < 0 || X >= W || Z >= W) continue;
    const id = X + W * Z;
    const c = cols.get(id) ?? [0, 0, 0, 0];
    for (let j = 0; j < Math.min(ny, Math.ceil(1 / dx)); j++) {
      const n = i + nx * (j + ny * k);
      c[0] += fuel[4 * n]!; c[1] += fuel[4 * n + 3]!;
      if (fuel[4 * n + 3]! > 0) c[2] = Math.max(c[2], fuel[4 * n + 1]!);
      c[3] = Math.max(c[3], q[4 * n]!);
    }
    cols.set(id, c);
  }
  // the burnt-over ground in the window (more than 90% gone): what is still going on there
  {
    const hist = { n: 0, rbFrac: 0, hotFuel: 0, Tf: 0, gasHot: 0, gasT: 0 };
    for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) for (let j = 0; j < 2; j++) {
      const n = i + nx * (j + ny * k);
      const laid = fuel[4 * n + 3]!;
      if (laid <= 0 || fuel[4 * n]! / laid > 0.1) continue;
      hist.n++; hist.rbFrac += fuel[4 * n]! / laid; hist.Tf += fuel[4 * n + 1]!; hist.gasT += q[4 * n]!;
      if (fuel[4 * n + 1]! > 600) hist.hotFuel++;
      if (q[4 * n]! > 900) hist.gasHot++;
    }
    if (hist.n) console.log(`  burnt cells ${hist.n}: mean left ${(100 * hist.rbFrac / hist.n).toFixed(2)}%, mean Tfuel ${(hist.Tf / hist.n).toFixed(0)} K (${(100 * hist.hotFuel / hist.n).toFixed(0)}% > 600 K), mean gas ${(hist.gasT / hist.n).toFixed(0)} K (${(100 * hist.gasHot / hist.n).toFixed(0)}% > 900 K)`);
  }
  for (const [id, c] of cols) {
    world[3 * id] = c[1] > 0 ? 1 - c[0] / c[1] : world[3 * id]!;
    world[3 * id + 1] = Math.min(1, Math.max(0, (c[2] - 350) / 900));
    world[3 * id + 2] = Math.min(1, Math.max(0, (c[3] - 500) / 900));
  }
  const rgba = new Uint8Array(W * W * 4);
  for (let i = 0; i < W * W; i++) {
    rgba[4 * i] = 255 * world[3 * i]!; rgba[4 * i + 1] = 255 * world[3 * i + 1]!; rgba[4 * i + 2] = 255 * world[3 * i + 2]!; rgba[4 * i + 3] = 255;
  }
  const b = solver.bounds;
  const box = [b.lo[0] / px, b.lo[2] / px, b.hi[0] / px, b.hi[2] / px].map(Math.round) as [number, number, number, number];
  for (let x = box[0]; x <= box[2]; x++) for (const z of [box[1], box[3]]) if (x >= 0 && x < W && z >= 0 && z < W) rgba.fill(255, 4 * (x + W * z), 4 * (x + W * z) + 3);
  for (let z = box[1]; z <= box[3]; z++) for (const x of [box[0], box[2]]) if (x >= 0 && x < W && z >= 0 && z < W) rgba.fill(255, 4 * (x + W * z), 4 * (x + W * z) + 3);
  writeFileSync(`${dir}/map-${t.toFixed(0).padStart(3, "0")}.png`, png(rgba, W, W));
};
let next = every, step = 0;
const t0 = performance.now();
for (let t = 0; t < seconds; t += dt, step++) {
  const enc = device.createCommandEncoder();
  director.update(solver, dt);
  sim.step(enc, dt);
  const stats = step % 30 === 0 && solver.encodeStats(enc);
  device.queue.submit([enc.finish()]);
  if (stats) await solver.readStats();
  // --pingpong=T: at T s move the window away from the fire (paging its fuel out), at T + 1 s
  // back -- the fuel must come back exactly as it left
  const pp = Number(args.pingpong ?? -1);
  if (pp >= 0 && (Math.abs(t - pp) < dt / 2 || Math.abs(t - pp - 1) < dt / 2)) {
    const away = Math.abs(t - pp) < dt / 2;
    const shift = Math.ceil((solver.grid.size[0] + 1) / (8 * solver.grid.dx)) * 8 * solver.grid.dx;
    const before = await fuelKg();
    const o = solver.origin;
    const plan = { origin: [o[0] + (away ? shift : -shift), 0, o[2]] as [number, number, number], dims: solver.grid.dims as [number, number, number] };
    const fresh = await createFireAt(device, { dims: plan.dims, height: plan.dims[1] * solver.grid.dx, origin: plan.origin });
    await migrate(device, sim, fresh.sim, windows.pages);
    renderer.destroy();
    sim.destroy();
    ({ sim, solver, renderer } = fresh);
    const after = await fuelKg();
    console.log(`  pingpong ${away ? "away" : "back"} @ t=${t.toFixed(2)}: window+paged ${(before.window + before.paged).toFixed(3)} -> ${(after.window + after.paged).toFixed(3)} kg (fresh laid ${(after.laid + after.pagedLaid - before.laid - before.pagedLaid).toFixed(3)} kg), ${windows.pages.size} pages, window fuel ${after.window.toFixed(3)} kg`);
    continue;
  }
  if (step % 30 === 15 && args.pingpong === undefined) {
    const plan = await windows.check(device, solver);
    if (plan) {
      const before = await fuelKg();
      const tw = performance.now();
      const opts = { dims: plan.dims, height: plan.dims[1] * solver.grid.dx, origin: plan.origin };
      if (args.prewarm !== "0") await prewarm(device, (d) => createFireAt(d, opts));
      const ts = performance.now();
      const fresh = await createFireAt(device, opts);
      const tb = performance.now();
      await migrate(device, sim, fresh.sim, windows.pages);
      renderer.destroy();
      sim.destroy();
      ({ sim, solver, renderer } = fresh);
      const after = await fuelKg();
      console.log(`  window @ t=${t.toFixed(1)}: origin ${plan.origin.map((x) => x.toFixed(1))} dims ${plan.dims} (${(solver.grid.cells / 1e6).toFixed(2)}M cells) prewarm ${(ts - tw).toFixed(0)} ms, build ${(tb - ts).toFixed(0)} ms, migrate ${(performance.now() - tb).toFixed(0)} ms; fuel window+paged ${(before.window + before.paged).toFixed(1)} -> ${(after.window + after.paged).toFixed(1)} kg (fresh ground laid: ${(after.laid + after.pagedLaid - before.laid - before.pagedLaid).toFixed(1)} kg), ${windows.pages.size} pages`);
    }
  }
  if (t >= next - 1e-9) {
    next += every;
    const q = await readF32(device, solver.buffers.q);
    let hot = 0, smoke = 0;
    for (let i = 0; i < q.length; i += 4) { if (q[i]! > 900) hot++; smoke += q[i + 2]!; }
    const f = await fuelKg();
    if (typeof args.maps === "string") await writeMap(args.maps, t, q);
    console.log(`t=${t.toFixed(1)} window ${solver.bounds.lo.map((x) => x.toFixed(0))}..${solver.bounds.hi.map((x) => x.toFixed(0))} ${(100 * solver.activeFraction).toFixed(0)}% active, flame cells ${hot}, smoke ${smoke.toFixed(0)}, fuel left ${(f.window + f.paged).toFixed(1)} of ${(f.laid + f.pagedLaid).toFixed(1)} kg laid, pressure ${solver.lastIterations} it`);
    if (args.profile !== undefined) console.log(await profile());
  }
}
console.log(`done in ${((performance.now() - t0) / 1000).toFixed(0)} s wall`);
void activityDims;
