// npm run encode-cost [-- --cases=dambreak@48,dambreak@80] [--gpu=auto]
//
// What a step costs the CPU: commands recorded per step (dispatches, pipeline and bind-group
// switches, passes, copies) and the time to encode and submit it. Phones have a fraction of a
// desktop's CPU, so a step's command count is a budget like its GPU time. Counts come from
// wrapping the encoders' methods; times are medians over steps from the same snapshot.
import { PassSequence, PipelineCache } from "webgpu-compute-kit";
import type { SceneKey } from "@stonelab/physics/liquid/scene";
import { advanceTo, BENCH_SEED, createSimulation } from "@stonelab/physics/liquid/setup";
import { nodeDevice, parseArgs } from "./common.js";

const args = parseArgs();
const cases = (typeof args.cases === "string" ? args.cases : "dambreak@48,glug,dambreak@80").split(",").map((spec) => {
  const [scene, res] = spec.split("@");
  return { scene: scene as SceneKey, res: res ? Number(res) : undefined };
});
const device = await nodeDevice();

const counts: Record<string, number> = {};
function count(proto: object, names: string[]): void {
  for (const name of names) {
    const p = proto as Record<string, unknown>;
    const real = p[name] as (...a: unknown[]) => unknown;
    p[name] = function (this: unknown, ...a: unknown[]) {
      counts[name] = (counts[name] ?? 0) + 1;
      return real.apply(this, a);
    };
  }
}
const pass = device.createCommandEncoder().beginComputePass();
count(Object.getPrototypeOf(pass), ["dispatchWorkgroups", "dispatchWorkgroupsIndirect", "setPipeline", "setBindGroup"]);
pass.end();
const enc = device.createCommandEncoder();
count(Object.getPrototypeOf(enc), ["beginComputePass", "copyBufferToBuffer", "clearBuffer"]);
count(Object.getPrototypeOf(device.queue), ["submit", "writeBuffer"]);
// Dispatches per PassSequence section.
const bySection: Record<string, number> = {};
const realSection = PassSequence.prototype.section;
PassSequence.prototype.section = function (label, encode) {
  const before = (counts.dispatchWorkgroups ?? 0) + (counts.dispatchWorkgroupsIndirect ?? 0);
  realSection.call(this, label, encode);
  bySection[label] = (bySection[label] ?? 0) + (counts.dispatchWorkgroups ?? 0) + (counts.dispatchWorkgroupsIndirect ?? 0) - before;
};

// Dispatches per kernel label (with --kernels): every kit dispatch goes through PipelineCache.run.
const byKernel: Record<string, number> = {};
const realRun = PipelineCache.prototype.run;
PipelineCache.prototype.run = function (pass, kernel, x, y, z) {
  const key = kernel.label.replace(/[0-9.]+/g, "#");
  byKernel[key] = (byKernel[key] ?? 0) + 1;
  realRun.call(this, pass, kernel, x, y, z);
};
for (const c of cases) {
  const { solver } = createSimulation(device, c.scene, { res: c.res, seed: BENCH_SEED });
  await advanceTo(device, solver, 1);
  const snap = solver.snapshot();
  const dt = solver.lastDt;
  for (const k of Object.keys(counts)) delete counts[k];
  solver.restore(snap);
  for (const k of Object.keys(counts)) delete counts[k];
  for (const k of Object.keys(bySection)) delete bySection[k];
  for (const k of Object.keys(byKernel)) delete byKernel[k];
  solver.step(dt);
  const perStep = { ...counts };
  const sections = Object.entries(bySection).sort((a, b) => b[1] - a[1]);
  const kernels = Object.entries(byKernel).sort((a, b) => b[1] - a[1]);
  await device.queue.onSubmittedWorkDone();
  const times: number[] = [];
  for (let i = 0; i < 60; i++) {
    solver.restore(snap);
    await device.queue.onSubmittedWorkDone();
    const t0 = performance.now();
    solver.step(dt);
    times.push(performance.now() - t0);
    await device.queue.onSubmittedWorkDone();
  }
  times.sort((a, b) => a - b);
  const g = solver.grid;
  console.log(`${c.scene}${c.res ? `@${c.res}` : ""}: ${g.numCells.toLocaleString()} cells, pressure ${solver.pressure.maxIterations} its encoded`);
  console.log(`  per step: ${Object.entries(perStep).map(([k, v]) => `${k} ${v}`).join(", ")}`);
  console.log(`  dispatches by section: ${sections.map(([k, v]) => `${k} ${v}`).join(", ")}`);
  if (args.kernels) console.log(`  dispatches by kernel: ${kernels.map(([k, v]) => `${k} ${v}`).join(", ")}`);
  console.log(`  encode + submit: median ${times[30]!.toFixed(3)} ms (p10 ${times[6]!.toFixed(3)}, p90 ${times[54]!.toFixed(3)})`);
  for (const b of snap.buffers) b.destroy();
  solver.destroy();
}
device.destroy();
process.exit(0);
