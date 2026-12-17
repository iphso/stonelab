// npm run twofluid [-- --gpu=auto]
//
// Checks of the two-fluid model (unifluids.ts) inside the ST-FLIP solver, beyond the census
// checks of npm run physics:
//  - a settling cloud of spray falls through the air at its closure's terminal slip (see
//    cloud()), sealed and with the lid open (the air's hydrostatic pressure past it),
//  - glugging drains faster than the mixture it replaces, which locks air and water together,
//  - a still pool with its air simulated stays still (the bulk's mass noise must not read
//    as air: see normalizeSource's face fraction),
//  - the whirlpool drains as fast with its air simulated as without (the drain is outside air),
//  - the air band (UniFluidsParams.airBand, off by default) changes nothing that shows:
//    splash and dam break in air against the whole domain's air.
// Exit status 1 when a check fails.
import { readBuffers } from "webgpu-compute-kit";
import { DEFAULT_SETTINGS, FlipSolver } from "@stonelab/physics/liquid/solver";
import type { Scene } from "@stonelab/physics/liquid/scene";
import { particleCensus } from "@stonelab/physics/liquid/census";
import { advanceTo, BENCH_SEED, createSimulation } from "@stonelab/physics/liquid/setup";
import { nodeDevice } from "./common.js";

const device = await nodeDevice();
let failed = 0;
function report(name: string, value: number, ok: boolean, note: string): void {
  console.log(`  ${ok ? "ok  " : "FAIL"} ${name}: ${+value.toPrecision(4)} ${note}`);
  if (!ok) failed++;
}

/** A settling cloud: one particle per cell (dispersed: phi_q ~ 1/8 < phi_UR) filling the
 * tank's width, so the air can't come down with the drops and every horizontal plane carries
 * zero net volume flux. Steady settling then has slip u_s - u_a = (1 - rho_a) g 2 r^2 / (9 mu)
 * on every face (Stokes regime), whatever the volume fraction: the drag carries the drops'
 * weight less the hydrostatic pressure of the mixture. r is the closure's face radius (c2f of
 * the cells' effective radii, Eq. 27). The viscosity is raised ~10^4-fold so the drops are in
 * the Stokes regime. (A lone drop is no such test: 1/8 of a cell of water outweighs the cell's
 * air ~100-fold, and the grid can't let that air flow round the drop, so the drop drags its
 * column of air down with it.) */
async function cloud(open: boolean): Promise<void> {
  const mu = 1.67e-4;
  const scene: Scene = {
    name: "cloud",
    domain: [0.32, 0.64, 0.32],
    cellsPerMeter: 50,
    liquid: [],
    gravity: 9.81,
    targetCfl: 1,
    airDensity: 0.0012,
    ...(open ? { open: { y1: true } } : {}),
  };
  const solver = new FlipSolver(device, scene, { ...DEFAULT_SETTINGS, seed: BENCH_SEED, uniFluids: { mu } });
  const g = solver.grid;
  const pts: number[] = [];
  let s = 12345;
  const rand = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296 - 0.5) * 0.2 * g.dx;
  for (let i = 0; i < g.nx; i++)
    for (let j = 2; j < Math.round(0.5 / g.dx); j++)
      for (let k = 0; k < g.nz; k++) pts.push((i + 0.5) * g.dx + rand(), (j + 0.5) * g.dx + rand(), (k + 0.5) * g.dx + rand(), 0);
  solver.spawn(new Float32Array(pts), new Float32Array(pts.length));
  await advanceTo(device, solver, 0.3);
  const uf = (solver as unknown as { uf: { faceFrac: GPUBuffer; closure: GPUBuffer } }).uf;
  const [gv, air, frac, closure, phq, pressure] = await readBuffers(device, [
    { buffer: solver.gridVel, byteLength: g.numFaces * 8 },
    { buffer: solver.airVel!, byteLength: g.numFaces * 4 },
    { buffer: uf.faceFrac, byteLength: g.numFaces * 4 },
    { buffer: uf.closure, byteLength: g.numCells * 16 },
    { buffer: solver.particlePhi!, byteLength: solver.numParticles * 4 },
    { buffer: solver.pressureField, byteLength: g.numCells * 4 },
  ]);
  // Vertical faces well inside the cloud (y 0.15-0.4 m): measured slip against the closure's.
  let slip = 0;
  let stokes = 0;
  let drag = 0;
  let dnl = 0;
  let accel = 0;
  let load = 0;
  let n = 0;
  for (let i = 0; i < g.nx; i++)
    for (let j = Math.round(0.15 / g.dx); j < Math.round(0.4 / g.dx); j++)
      for (let k = 0; k < g.nz; k++) {
        const f = g.offV + i + g.nx * (j + (g.ny + 1) * k);
        if (frac![f]! <= 0) continue;
        const cl = (jj: number) => 4 * (i + g.nx * (jj + g.ny * k));
        const lo = cl(j - 1);
        const hi = cl(j);
        const W = closure![lo + 3]! + closure![hi + 3]!;
        const r = (closure![lo]! * closure![lo + 3]! + closure![hi]! * closure![hi + 3]!) / W;
        // The face's steady balance (Stokes drag carries the drops' weight less the pressure
        // gradient the solve found): u_s - u_a = (g - grad p) 2 r^2 / (9 mu phi_a).
        const gradP = (pressure![lo / 4 + g.nx]! - pressure![lo / 4]!) / g.dx;
        const phs = frac![f]!;
        const slipF = gv![f]! - air![f]!;
        slip += slipF;
        stokes += -((1 - 0.0012) * 9.81 * 2 * r * r) / (9 * mu);
        drag += ((phs * (1 - phs) * 9 * mu) / (2 * r * r)) * slipF;
        {
          const rhof = phs + (1 - phs) * 0.0012;
          const af = (closure![lo + 1]! * closure![lo + 3]! + closure![hi + 1]! * closure![hi + 3]!) / W;
          dnl += ((1 - af) * phs * (1 - phs) * 3 * rhof * Math.abs(slipF)) / (8 * r) * slipF;
          accel += (phs * (gv![f]! - gv![g.numFaces + f]!)) / solver.lastDt;
        }
        load += phs * (-9.81 - gradP);
        n++;
      }
  let dispersed = 0;
  for (let q = 0; q < solver.numParticles; q++) if (phq![q]! < 0.3) dispersed++;
  const ratio = drag / load;
  const tag = open ? " (open lid)" : "";
  report(`settling cloud${tag}: dispersed particles`, dispersed / solver.numParticles, dispersed / solver.numParticles > 0.95, "(fraction, > 0.95)");
  // The coupling: each face's momentum balance, summed -- load = drag + the liquid's
  // acceleration over the step. Exact up to the read-back's rounding.
  const residual = (load - drag - dnl - accel) / load;
  report(`settling cloud${tag}: face momentum balance residual`, residual, Math.abs(residual) < 0.02, "(fraction of the load, < 0.02)");
  // At steady settling the drag would carry all of the load; it carries ~87%: each step the
  // heavier faces still accelerate, and the particles' round trip drops it (ST-FLIP deposits
  // with poly6 x temporal weights and samples trilinearly, which conserves momentum only on
  // average). So spray settles ~15% faster than the closure says.
  report(`settling cloud${tag}: drag / load`, ratio, ratio > 0.8 && ratio < 1.05, `(0.8-1.05; mean slip ${(slip / n).toFixed(4)} m/s, lone-drop Stokes slip ${(stokes / n).toFixed(4)}; ${n} faces)`);
  solver.destroy();
}

async function glug(model: "unifluids" | "mixture", seconds: number): Promise<number> {
  const { scene, solver } = createSimulation(device, "glug", { seed: BENCH_SEED, twoPhaseModel: model });
  await advanceTo(device, solver, seconds);
  const d = await solver.readDiagnostics();
  const c = particleCensus(scene, solver.grid, d.positions, d.velocities, solver.numParticles, 0.45);
  solver.destroy();
  return c.belowFraction;
}

/** The still pool, its air simulated (the lid opened, as setup.ts does): nothing moves. */
async function stillPool(): Promise<void> {
  const { solver } = createSimulation(device, "pool", { seed: BENCH_SEED, airDensity: 0.0012 });
  await advanceTo(device, solver, 1.5);
  const d = await solver.readDiagnostics();
  let vmax = 0;
  for (let q = 0; q < solver.numParticles; q++) vmax = Math.max(vmax, Math.hypot(d.velocities[4 * q]!, d.velocities[4 * q + 1]!, d.velocities[4 * q + 2]!));
  report("still pool in air: max particle speed at 1.5 s", vmax, vmax < 0.05, "m/s (< 0.05; free surface 0.03, before the fix 0.9 and growing)");
  solver.destroy();
}

/** The whirlpool with and without its air simulated: the water left at 4 s. */
async function whirlpool(): Promise<void> {
  const left = async (air: boolean): Promise<number> => {
    const { solver } = createSimulation(device, "whirlpool", { seed: BENCH_SEED, ...(air ? { airDensity: 0.0012 } : {}) });
    await advanceTo(device, solver, 4);
    const d = await solver.readDiagnostics();
    let live = 0;
    for (let q = 0; q < solver.numParticles; q++) if (d.positions[4 * q + 1]! > 0) live++;
    const n = solver.numParticles;
    solver.destroy();
    return 1 - live / n;
  };
  const free = await left(false);
  const air = await left(true);
  report("whirlpool: drained by 4 s, air / free surface", air / free, Math.abs(air / free - 1) < 0.15, `(within 15%; free ${(free * 100).toFixed(1)}%, air ${(air * 100).toFixed(1)}%)`);
}

/** An open scene with the air band (UniFluidsParams.airBand) and with the whole domain's air:
 * where the water went (centroid, the highest 1% -- the crown and jet), how much is spray,
 * and the cost. */
async function band(key: "splash" | "dambreakAir", seconds: number, res?: number): Promise<void> {
  type Out = { cy: number; cx: number; top: number; spray: number; ms: number; iters: number };
  const run = async (airBand: number): Promise<Out> => {
    const { solver } = createSimulation(device, key, { seed: BENCH_SEED, uniFluids: { airBand }, ...(res ? { res } : {}) });
    await advanceTo(device, solver, 0.05);
    let iters = 0;
    let frames = 0;
    const t0 = performance.now();
    while (solver.simTime < seconds - 1e-6) {
      solver.advanceFrame(1 / 60);
      await device.queue.onSubmittedWorkDone();
      iters += solver.pressureIterationsUsed;
      frames++;
    }
    const ms = (performance.now() - t0) / frames;
    const d = await solver.readDiagnostics();
    const [phq] = await readBuffers(device, [{ buffer: solver.particlePhi!, byteLength: solver.numParticles * 4 }]);
    const n = solver.numParticles;
    const ys: number[] = [];
    let cx = 0;
    let cy = 0;
    let spray = 0;
    for (let q = 0; q < n; q++) {
      cx += d.positions[4 * q]!;
      cy += d.positions[4 * q + 1]!;
      ys.push(d.positions[4 * q + 1]!);
      if (phq![q]! < 0.3) spray++;
    }
    ys.sort((a, b) => a - b);
    const top = ys.slice(Math.floor(0.99 * n)).reduce((a, b) => a + b, 0) / (n - Math.floor(0.99 * n));
    solver.destroy();
    return { cx: cx / n, cy: cy / n, top, spray: spray / n, ms, iters: iters / frames };
  };
  const whole = await run(0);
  const banded = await run(6);
  const fmt = (o: Out) => `centroid (${o.cx.toFixed(4)}, ${o.cy.toFixed(4)}) m, top 1% at ${o.top.toFixed(4)} m, spray ${(o.spray * 100).toFixed(2)}%, ${o.ms.toFixed(1)} ms/frame, ${o.iters.toFixed(1)} CG iterations`;
  const tag = res ? ` (${res} cells/m)` : "";
  console.log(`  ${key}${tag} at ${seconds} s, whole domain: ${fmt(whole)}`);
  console.log(`  ${key}${tag} at ${seconds} s, air band 6: ${fmt(banded)}`);
  const dc = Math.hypot(banded.cx - whole.cx, banded.cy - whole.cy);
  report(`${key}${tag}: centroid shift, band vs whole`, dc, dc < 0.01, "m (< 0.01)");
  const dt = Math.abs(banded.top - whole.top) / whole.top;
  report(`${key}${tag}: highest 1%, band vs whole`, dt, dt < 0.1, "(relative, < 0.1)");
}

console.log("settling spray cloud, terminal slip");
await cloud(false);
await cloud(true);
console.log("glugging: drained fraction at 4 s");
const mix = await glug("mixture", 4);
const two = await glug("unifluids", 4);
console.log(`  mixture ${mix.toFixed(4)}, two fluids ${two.toFixed(4)}`);
report("glugging: two fluids drain faster than the mixture", two / Math.max(mix, 1e-9), two > mix, "(ratio)");
console.log("free-surface scenes with their air simulated");
await stillPool();
await whirlpool();
console.log("air band against the whole domain's air");
await band("splash", 0.6);
await band("dambreakAir", 1.5);
await band("splash", 0.6, 96);
await band("dambreakAir", 1.5, 64);
console.log(failed ? `${failed} check(s) failed` : "all checks passed");
process.exit(failed ? 1 : 0);
