import { beforeAll, expect, it } from "vitest";
import { requestComputeDevice } from "../../src/device.js";
import { createStorageBuffer, readBuffers, uploadFloat32 } from "../../src/buffers.js";
import { randomFloat32 } from "../../src/verify.js";
import { GpuReduction } from "../../src/reduce.js";

let device: GPUDevice;
beforeAll(async () => {
  ({ device } = await requestComputeDevice({ onUncapturedError: (e) => { throw new Error(e.message); } }));
});

it("a reduction whose map ignores one of its inputs still binds and runs", async () => {
  // Under layout: "auto" the unused input dropped out of the layout, the bind group was
  // rejected, and the reduction silently wrote nothing; the explicit layout keeps it.
  const n = 70_000;
  const host = randomFloat32(n, 7, -10, 10);
  const a = uploadFloat32(device, host);
  const unused = uploadFloat32(device, randomFloat32(n, 8));
  const out = createStorageBuffer(device, 4, GPUBufferUsage.COPY_SRC);
  const reduction = new GpuReduction(device, null, {
    label: "min of a",
    inputs: [{ name: "a", type: "f32" }, { name: "unused", type: "f32" }],
    map: "a[i]",
    combine: "min",
  });
  await reduction.check();
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  reduction.bind([a, unused], n, out).encode(pass);
  pass.end();
  device.queue.submit([encoder.finish()]);
  const [result] = await readBuffers(device, [{ buffer: out, byteLength: 4 }]);
  expect(result![0]).toBe(host.reduce((m, v) => Math.min(m, v), Infinity));
});
