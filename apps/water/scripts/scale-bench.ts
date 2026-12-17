// npm run bench:scale [-- --scene=dambreak] [--res=32,48,64,96,128] [--seconds=1] [--samples=10] [--sparse=0]
//
// How big can Tide get and stay real time? Runs one scene at increasing resolution (cells per
// meter; particles grow with the cube), offline in Node on the GPU, and for each size reports
// what a displayed frame costs:
//
//   frame = steps per frame x step time + render time
//
// Steps per frame come from the adaptive CFL step at the moment measured (finer cells ->
// smaller steps -> more of them per 1/60 s frame), so frame cost grows faster than the
// particle count. A size is real time at 60 fps while frame <= 16.7 ms.
//
// Each size is simulated `seconds` into the flow first (the default, 1 s, is mid-splash for
// the dam break -- a fast, busy state), then snapshotted, and every timed sample restores the
// snapshot and runs the same step. Stops early once a size is far past the budget.
//
// --gpu=auto/0/1 picks the GPU (see scripts/common.ts). On a GPU shared with other work the
// absolute times swing several-fold; compare code with npm run bench:ab instead.
//
// --film: film-scale sizes instead (P-4). No renderer and no snapshot (each would double what
// the GPU holds), the solver built as the film script builds it (offline, white water on), and
// each size is run with advanceFrameExact for --frames film frames of 1/30 s after `seconds`.
// Reports GPU memory (every createBuffer summed: per cell, per particle slot) and wall time per
// film frame. --narrow-band=N sets the band (0: full FLIP; default: the solver's).

import { measureGpuSamples, readBuffers, summarize } from "webgpu-compute-kit";
import { LiquidRenderer } from "@stonelab/render/liquid/renderer";
import type { SceneKey } from "@stonelab/physics/liquid/scene";
import { createSimulation, defaultCamera, domainOf, BENCH_SEED, advanceTo } from "@stonelab/physics/liquid/setup";
import { particleCensus } from "@stonelab/physics/liquid/census";
import { nodeDevice, parseArgs } from "./common.js";

const args = parseArgs();
const sceneKey = (typeof args.scene === "string" ? args.scene : "dambreak") as SceneKey;
const resolutions = (typeof args.res === "string" ? args.res : "32,48,64,80,96,128,160,192,256").split(",").map(Number);
const seconds = Number(args.seconds ?? 1);
const samples = Number(args.samples ?? 10);
const sparseGrid = args.sparse !== "0";
const FRAME = 1 / 60;
const BUDGET_MS = 1000 * FRAME;
const RENDER_SIZE: [number, number] = [1280, 720];

const device = await nodeDevice();
if (args.film) {
  await filmScale();
  device.destroy();
  process.exit(0);
}
console.log(`${sceneKey}, measured at t = ${seconds} s; frame budget ${BUDGET_MS.toFixed(1)} ms; sparse grid ${sparseGrid ? "on" : "off"}\n`);

const ms = (x: number) => x.toFixed(2).padStart(7);
console.log("res/m  grid            cells       particles  steps/frame  step ms  render ms  frame ms  fps   pressure its");

for (const res of resolutions) {
  const { solver } = createSimulation(device, sceneKey, { res, seed: BENCH_SEED, sparseGrid });
  const g = solver.grid;
  const renderer = new LiquidRenderer(device, "bgra8unorm", solver, solver.scene.glass);
  await renderer.ready;
  const target = device.createTexture({ size: RENDER_SIZE, format: "bgra8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const offscreen = { getCurrentTexture: () => target };
  const camera = defaultCamera(domainOf(solver));

  const wall = performance.now();
  const steps = await advanceTo(device, solver, seconds);
  const simWall = (performance.now() - wall) / 1000;
  const snap = solver.snapshot();
  const dt = solver.lastDt;
  const stepsPerFrame = Math.ceil(FRAME / dt - 1e-6);

  const step = await measureGpuSamples(device, { samples, warmupMs: 1000, sample: (p) => (solver.restore(snap), solver.step(dt, p, { total: "step" })) });
  const sections = await measureGpuSamples(device, { samples, warmupMs: 200, sample: (p) => (solver.restore(snap), solver.step(dt, p, "sections")) });
  const render = await measureGpuSamples(device, {
    samples,
    warmupMs: 200,
    derived: { render: ["splat", "smooth + resolve", "raymarch"] },
    sample: (p) => {
      solver.restore(snap);
      solver.step(dt);
      renderer.render(offscreen, camera, RENDER_SIZE[0] / RENDER_SIZE[1], undefined, p);
    },
  });

  const stepMs = summarize(step.step!).median;
  const renderMs = summarize(render.render!).median;
  const frameMs = stepsPerFrame * stepMs + renderMs;
  const stepTotal = Object.values(sections).reduce((s, v) => s + summarize(v).median, 0);
  const top = Object.entries(sections)
    .map(([label, v]) => [label, summarize(v).median] as const)
    .sort((a, b) => b[1] - a[1])
    .map(([label, t]) => `${label} ${t.toFixed(2)} (${Math.round((100 * t) / stepTotal)}%)`)
    .join(", ");
  console.log(
    `${String(res).padStart(5)}  ${`${g.nx}x${g.ny}x${g.nz}`.padEnd(14)} ${g.numCells.toLocaleString().padStart(11)} ${solver.numParticles.toLocaleString().padStart(14)}` +
      `  ${String(stepsPerFrame).padStart(11)}  ${ms(stepMs)}  ${ms(renderMs).padStart(9)}  ${ms(frameMs).padStart(8)}  ${String(Math.min(999, Math.floor(1000 / frameMs))).padStart(3)}` +
      `   ${`${solver.pressureIterationsUsed}/${solver.pressureBudget}`.padStart(12)}   (${steps} steps to warm up in ${simWall.toFixed(1)} s wall)`,
  );
  console.log(`       stages, ms: ${top}`);
  console.log(`       render, ms: ` + ["splat", "smooth + resolve", "raymarch"].map((k) => `${k} ${summarize(render[k]!).median.toFixed(2)}`).join(", "));

  for (const b of snap.buffers) b.destroy();
  target.destroy();
  renderer.destroy();
  solver.destroy();
  if (frameMs > 6 * BUDGET_MS) {
    console.log("\n(stopping: far past the frame budget)");
    break;
  }
}
device.destroy();
process.exit(0);

async function filmScale(): Promise<void> {
  const frames = Number(args.frames ?? 3);
  const narrowBand = typeof args["narrow-band"] === "string" ? Number(args["narrow-band"]) : undefined;
  let bytes = 0;
  const realBuffer = device.createBuffer.bind(device);
  device.createBuffer = (d: GPUBufferDescriptor) => ((bytes += d.size), realBuffer(d));
  console.log(`${sceneKey} (film scale: offline, white water, narrow band ${narrowBand ?? "default"}), ${seconds} s in, then ${frames} frames of 1/30 s`);
  console.log("res/m  grid               cells   particles (capacity)      GB  B/cell  B/slot  build s  warm s   s/frame  steps/frame  white water");
  for (const res of resolutions) {
    bytes = 0;
    const t0 = performance.now();
    const { solver } = createSimulation(device, sceneKey, { res, seed: BENCH_SEED, sparseGrid, offline: true, narrowBand });
    await device.queue.onSubmittedWorkDone();
    await solver.syncParticleCount();
    const build = (performance.now() - t0) / 1000;
    const g = solver.grid;
    const t1 = performance.now();
    while (solver.simTime < seconds - 1e-6) await solver.advanceFrameExact(Math.min(1 / 30, seconds - solver.simTime));
    await device.queue.onSubmittedWorkDone();
    const warm = (performance.now() - t1) / 1000;
    const t2 = performance.now();
    let steps = 0;
    for (let f = 0; f < frames; f++) steps += await solver.advanceFrameExact(1 / 30);
    await device.queue.onSubmittedWorkDone();
    const perFrame = (performance.now() - t2) / 1000 / frames;
    await solver.syncParticleCount();
    const ww = solver.whitewater ? `${solver.whitewater.capacity.toLocaleString()} slots` : "off";
    // Per particle slot: the buffers sized by capacity (positions, velocities, transient, tile lists).
    const perSlot = 16 + 16 + 48 + 8;
    const perCell = (bytes - perSlot * solver.capacity) / g.numCells;
    console.log(
      `${String(res).padStart(5)}  ${`${g.nx}x${g.ny}x${g.nz}`.padEnd(14)} ${g.numCells.toLocaleString().padStart(11)}  ${`${solver.numParticles.toLocaleString()} (${solver.capacity.toLocaleString()})`.padStart(24)}` +
        `  ${(bytes / 2 ** 30).toFixed(2).padStart(6)}  ${perCell.toFixed(0).padStart(6)}  ${String(perSlot).padStart(6)}  ${build.toFixed(1).padStart(7)}  ${warm.toFixed(1).padStart(6)}  ${perFrame.toFixed(2).padStart(8)}  ${(steps / frames).toFixed(1).padStart(11)}  ${ww}`,
    );
    // Health at this size: the particles' census (seeded at 8 per bulk cell; nothing non-finite
    // or out of the tank) and the white water alive.
    const d = await solver.readDiagnostics();
    const c = particleCensus(solver.scene, g, d.positions, d.velocities, solver.numParticles);
    let foam = 0;
    if (solver.whitewater) {
      const [ww] = await readBuffers(device, [{ buffer: solver.whitewater.positions, byteLength: solver.whitewater.capacity * 16 }]);
      for (let i = 3; i < ww!.length; i += 4) if (ww![i]! > 0) foam++;
    }
    console.log(`       t = ${solver.simTime.toFixed(2)} s: bulk ppc ${c.bulkPpc.toFixed(2)}, porosity ${c.porosity.toFixed(4)}, max speed ${c.maxSpeed.toFixed(2)} m/s, outside ${c.outside}, non-finite ${c.nonFinite}, white water alive ${foam.toLocaleString()}`);
    solver.destroy();
    await device.queue.onSubmittedWorkDone();
  }
}
