// Shader compiles per window build: builds a window (solver, renderer, child + nest) of one shape, then the same
// shape at other cells and places, and prints how many pipelines each build compiled (a warm shape: none).
// Usage: npm run compile-count
import { pipelineStats, SurfaceMap } from "@stonelab/physics/stack";
import { FireSim } from "@stonelab/physics/fire/sim";
import { FireWorld } from "@stonelab/physics/fire";
import { migrate, prolongWindow } from "@stonelab/physics/fire/window";
import { FireRenderer } from "@stonelab/render/fire";
import { nodeDevice } from "./common.js";

const device = await nodeDevice();
(globalThis as { __windowTimings?: boolean }).__windowTimings = true;
const surface = new SurfaceMap(device);
const grass = { load: () => 0.4 };
const ground = (x: number, z: number) => 0.1 * Math.sin(x) + 0.05 * z;
async function build(label: string, dims: [number, number, number], dx: number, origin: [number, number, number], child?: { dims: [number, number, number]; dx: number }) {
  const b0 = pipelineStats.built;
  const sim = await FireSim.create(device, { dims, height: dims[1] * dx, origin, surface, ground, groundFuel: grass, frontGate: true });
  const r = new FireRenderer(device, sim, null);
  let c: FireSim | null = null, cr: FireRenderer | null = null;
  if (child) {
    c = await FireSim.create(device, { dims: child.dims, height: child.dims[1] * child.dx, origin, surface, ground, groundFuel: grass });
    cr = new FireRenderer(device, c, r);
    const enc = device.createCommandEncoder();
    sim.setChild(c, enc, true);
    sim.step(enc, 1 / 60);
    device.queue.submit([enc.finish()]);
  } else {
    const enc = device.createCommandEncoder();
    sim.step(enc, 1 / 60);
    device.queue.submit([enc.finish()]);
  }
  await device.queue.onSubmittedWorkDone();
  const n = pipelineStats.built - b0;
  console.log(`${label}: ${n} compiled${n && n < 30 ? ` (${pipelineStats.recent.slice(-n).join(" | ")})` : ""}`);
  sim.setChild(null); c?.destroy(); cr?.destroy(); r.destroy(); sim.destroy();
}
const W: [number, number, number] = [64, 48, 64], F: [number, number, number] = [40, 24, 40], C: [number, number, number] = [128, 40, 128];
if (process.argv.includes("--warm")) {
  const b0 = pipelineStats.built, t0 = performance.now();
  await FireWorld.warm(device, { window: [W, F], child: C }, { ground, groundFuel: grass, frontGate: true }, [(d, sim, prev) => new FireRenderer(d, sim, prev as FireRenderer | null)]);
  console.log(`warm: ${pipelineStats.built - b0} compiled in ${(performance.now() - t0).toFixed(0)} ms`);
}
await build("64x48x64 at 27 cm", W, 0.27, [100, 2, 100]);
await build("64x48x64 at 13.5 cm, elsewhere", W, 0.135, [37.3, 5.1, -12.7]);
await build("64x48x64 + child at 4x", W, 0.27, [100, 2, 100], { dims: C, dx: 0.0675 });
await build("64x48x64 + child at 2x", W, 0.27, [100, 2, 100], { dims: C, dx: 0.135 });
await build("40x24x40 at 54 cm", F, 0.54, [100, 2, 100]);
{
  // a move, a coarsening and a refinement between the shapes
  const b0 = pipelineStats.built;
  const pages = new Map();
  const a = await FireSim.create(device, { dims: W, height: W[1] * 0.27, origin: [0, 0, 0], surface, ground, groundFuel: grass, frontGate: true });
  const b = await FireSim.create(device, { dims: W, height: W[1] * 0.27, origin: [2.16, 0, 4.32], surface, ground, groundFuel: grass, frontGate: true });
  await migrate(device, a, b, pages);
  const c = await FireSim.create(device, { dims: F, height: F[1] * 0.54, origin: [0, 0, 0], surface, ground, groundFuel: grass, frontGate: true });
  await migrate(device, b, c, pages);
  const d = await FireSim.create(device, { dims: W, height: W[1] * 0.27, origin: [4.32, 0, 4.32], surface, ground, groundFuel: grass, frontGate: true });
  await prolongWindow(device, c, d, pages);
  await device.queue.onSubmittedWorkDone();
  const n = pipelineStats.built - b0;
  console.log(`move + coarsen + refine: ${n} compiled${n && n < 30 ? ` (${pipelineStats.recent.slice(-n).join(" | ")})` : ""}`);
}
