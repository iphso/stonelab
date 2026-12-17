// What building a window costs (after warm: no compiles): FireSim.create + its renderer, then the GPU work they queued.
// Usage: npm run build-cost
import { SurfaceMap } from "@stonelab/physics/stack";
import { FireSim } from "@stonelab/physics/fire/sim";
import { FireWorld } from "@stonelab/physics/fire";
import { FireRenderer } from "@stonelab/render/fire";
import { nodeDevice } from "./common.js";

const device = await nodeDevice();
const surface = new SurfaceMap(device);
const grass = { load: () => 0.4 };
const ground = (x: number, z: number) => 0.1 * Math.sin(x) + 0.05 * z;
const W: [number, number, number] = [64, 48, 64], F: [number, number, number] = [40, 24, 40], C: [number, number, number] = [128, 40, 128];
await FireWorld.warm(device, { window: [W, F], child: C }, { ground, groundFuel: grass, frontGate: true }, [(d, sim, prev) => new FireRenderer(d, sim, prev as FireRenderer | null)]);
for (let rep = 0; rep < 3; rep++) for (const [name, dims, dx] of [["window", W, 0.25], ["child", C, 0.0625]] as const) {
  const t0 = performance.now();
  const sim = await FireSim.create(device, { dims, height: dims[1] * dx, origin: [100 + rep, 2, 100], surface, ground, groundFuel: grass, frontGate: name === "window" });
  const t1 = performance.now();
  const r = new FireRenderer(device, sim, null);
  const t2 = performance.now();
  await device.queue.onSubmittedWorkDone();
  const t3 = performance.now();
  const bytes = Object.values(sim.solver.buffers as Record<string, GPUBuffer>).reduce((a, b) => a + (b?.size ?? 0), 0);
  console.log(`${name} ${dims.join("x")}: create ${(t1 - t0).toFixed(0)} ms, renderer ${(t2 - t1).toFixed(0)} ms, gpu after ${(t3 - t2).toFixed(0)} ms; solver buffers ${(bytes / 1e6).toFixed(0)} MB`);
  r.destroy(); sim.destroy();
}
process.exit(0);
