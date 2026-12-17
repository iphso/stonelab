// GPU throughput of the batched extended Lengyel vs the f64 CPU reference.
import { readFileSync } from "node:fs";
import { installNodeWebGpu, selectNvidiaGpu } from "webgpu-compute-kit/node-gpu";
import { requestComputeDevice } from "webgpu-compute-kit";
import { impurityCurve } from "../../src/atomic";
import { exampleTokamak, extendedLengyel, LengyelBatch, lengyelRow, LENGYEL_IN_STRIDE } from "../../src/plasma";
await selectNvidiaGpu("auto");
await installNodeWebGpu();
const { device } = await requestComputeDevice({});
const atomic = JSON.parse(readFileSync("test/plasma/fixtures/radas_ar_ne.json", "utf8"));
const seed = { curves: [impurityCurve(atomic.argon, 1e20)], weights: [1] };
const base = exampleTokamak({ seed });
const batch = new LengyelBatch(device, base);
for (const n of [1024, 65536, 1 << 20]) {
  const rows = new Float32Array(n * LENGYEL_IN_STRIDE);
  for (let i = 0; i < n; i++) rows.set(lengyelRow(exampleTokamak({ seed, separatrixElectronDensity: (0.5 + (i % 1024) / 1024) * 1e20, powerCrossingSeparatrix: (50 + 150 * Math.floor(i / 1024) / Math.max(1, n / 1024)) * 1e6 })), i * LENGYEL_IN_STRIDE);
  await batch.run(rows); // warm
  const t0 = performance.now();
  await batch.run(rows);
  const ms = performance.now() - t0;
  console.log(`${n} points: ${ms.toFixed(1)} ms GPU incl. upload+readback  (${(n / ms * 1000 / 1e6).toFixed(2)} M points/s)`);
}
let t0 = performance.now();
for (let i = 0; i < 2000; i++) extendedLengyel({ ...base, separatrixElectronDensity: (0.5 + i / 2000) * 1e20 });
console.log(`CPU f64: ${((performance.now() - t0) / 2000).toFixed(3)} ms/point`);
process.exit(0);
