// npm exec vite-node scripts/jetbench.ts -- --n=64 --T=0.5
// The pulsed jet headless: ms per step and the dispersed share, for sizing the live demo.
import { PipelineCache, requestComputeDevice } from "webgpu-compute-kit";
import { installNodeWebGpu, selectNvidiaGpu, describeNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { Nozzle, TwoFluidSolver } from "../../../packages/physics/src/twofluid/index.js";

const args = Object.fromEntries(process.argv.slice(2).map((a) => a.replace(/^--/, "").split("=") as [string, string]));
const n = Number(args.n ?? 64);
const T = Number(args.T ?? 0.5);
const { load } = await selectNvidiaGpu("auto");
await installNodeWebGpu();
const { device } = await requestComputeDevice({ requiredLimits: { maxStorageBufferBindingSize: 512 << 20, maxBufferSize: 1024 << 20 } });
console.log(describeNvidiaGpu(load));
const pc = new PipelineCache(device);
const dims: [number, number, number] = [2 * n, (3 * n) / 2, (3 * n) / 2];
const h = 1.2 / dims[0];
const sim = new TwoFluidSolver(device, pc, dims, h, { openSides: "x+y-y+z-z+", dtMax: 2e-3, pressureRz: 1e-9 }, 1 << 21);
const noz = new Nozzle(0.8 * dims[1] * h, 0.5 * dims[2] * h, 0.02, (t) => 6 * (1 + 0.35 * Math.sin(2 * Math.PI * 12 * t)));
let next = 0;
const t0 = performance.now();
while (sim.time < T) {
  const dt = sim.chooseDt();
  noz.emit(sim, dt);
  sim.step(dt, true);
  if (sim.steps % 8 === 0) await device.queue.onSubmittedWorkDone();
  if (sim.time >= next) {
    next += 0.05;
    await sim.settle();
    const s = sim.stats;
    console.log(`t=${sim.time.toFixed(3)} steps=${sim.steps} live=${s.live} disp=${((100 * s.dispersed) / Math.max(1, s.live)).toFixed(1)}% vmax=${s.maxSpeed.toFixed(1)} pcg=${s.pressureIterations} ms/step=${((performance.now() - t0) / sim.steps).toFixed(1)}`);
  }
}
process.exit(0);
