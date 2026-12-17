import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "../../src/device.js";
import { createStorageBuffer, readBuffers, uploadTyped } from "../../src/buffers.js";
import { defineKernel } from "../../src/kernel.js";
import { expectKernel, randomFloat32, randomUint32 } from "../../src/verify.js";
import {
  atomicAddFixed,
  fixedPointModule,
  fixedSumFinishSpec,
  fixedSumGroupCount,
  fixedSumHost,
  fixedSumPartialSpec,
  fixedSumPartialsHost,
  GpuFixedSum,
  toFixed,
} from "../../src/fixed.js";

let device: GPUDevice;
beforeAll(async () => {
  ({ device } = await requestComputeDevice({ onUncapturedError: (e) => { throw new Error(e.message); } }));
});

const SCALE = 2 ** 20;

describe("fixed-point sum on the GPU", () => {
  it("partial pass: quantized products summed exactly (tolerance zero)", async () => {
    const count = 70_001;
    const a = randomFloat32(count, 1, -4, 4);
    const b = randomFloat32(count, 2, -4, 4);
    const numGroups = fixedSumGroupCount(count);
    const terms = Int32Array.from({ length: count }, (_, i) => toFixed(Math.fround(a[i]! * b[i]!), SCALE));
    await expectKernel(device, {
      kernel: defineKernel(device, fixedSumPartialSpec({ label: "dot", scale: SCALE, inputs: [{ name: "a", type: "f32" }, { name: "b", type: "f32" }], map: "a[i] * b[i]" })),
      inputs: { params: { count, numGroups, outIndex: 0 }, partials: numGroups, a, b },
      dispatch: { workgroups: [numGroups] },
      reference: ({ partials }) => (partials as Int32Array).set(fixedSumPartialsHost(terms, count, numGroups)),
      tolerance: { integer: 0 },
    });
  });

  it("partial pass with i32 terms (already fixed point) and a clamp", async () => {
    const count = 10_000;
    const q = new Int32Array(randomUint32(count, 3, 2000).map((v) => v - 1000));
    const numGroups = 7;
    await expectKernel(device, {
      kernel: defineKernel(device, fixedSumPartialSpec({ label: "acc", scale: SCALE, inputs: [{ name: "q", type: "i32" }], map: "q[i] * 2", mapType: "i32" })),
      inputs: { params: { count, numGroups, outIndex: 0 }, partials: numGroups, q },
      dispatch: { workgroups: [numGroups] },
      reference: ({ partials }) => (partials as Int32Array).set(fixedSumPartialsHost(Int32Array.from(q, (v) => 2 * v), count, numGroups)),
      tolerance: { integer: 0 },
    });
    // The clamp: values beyond clampAbs quantize to the clamp.
    const big = randomFloat32(count, 4, -100, 100);
    await expectKernel(device, {
      kernel: defineKernel(device, fixedSumPartialSpec({ label: "clamped", scale: SCALE, clampAbs: 10, inputs: [{ name: "x", type: "f32" }], map: "x[i]" })),
      inputs: { params: { count, numGroups, outIndex: 0 }, partials: numGroups, x: big },
      dispatch: { workgroups: [numGroups] },
      reference: ({ partials }) => (partials as Int32Array).set(fixedSumPartialsHost(Int32Array.from(big, (v) => toFixed(v, SCALE, 10)), count, numGroups)),
      tolerance: { integer: 0 },
    });
  });

  it("finish pass sums the partials exactly", async () => {
    const numGroups = 200;
    const partials = new Int32Array(randomUint32(numGroups, 5).map((v) => v | 0));
    await expectKernel(device, {
      kernel: defineKernel(device, fixedSumFinishSpec),
      inputs: { params: { count: 1, numGroups, outIndex: 2 }, partials, out: 3 },
      dispatch: { workgroups: [1] },
      reference: ({ out }) => (out[2] = fixedSumHost(partials)),
      tolerance: { integer: 0 },
    });
  });

  it("GpuFixedSum matches fixedSumHost under every workgroup count", async () => {
    const count = 123_457;
    const x = randomFloat32(count, 6, -2, 2);
    const terms = Int32Array.from(x, (v) => toFixed(v, SCALE));
    const expected = fixedSumHost(terms);
    const xb = uploadTyped(device, x);
    const out = createStorageBuffer(device, 16, GPUBufferUsage.COPY_SRC);
    const sum = new GpuFixedSum(device, { label: "sum x", scale: SCALE, inputs: [{ name: "x", type: "f32" }], map: "x[i]" });
    await sum.check();
    for (const numGroups of [1, 17, 256]) {
      const bound = sum.bind([xb], count, out, 1, numGroups);
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      bound.encode(pass);
      pass.end();
      device.queue.submit([encoder.finish()]);
      const [result] = await readBuffers(device, [{ buffer: out, byteLength: 16 }], "i32");
      expect(result![1]).toBe(expected);
      bound.destroy();
    }
    xb.destroy();
    out.destroy();
  });

  it("atomicAddFixed: a contended scatter is exact whatever order the atomics land in", async () => {
    const n = 200_000;
    const bins = 64;
    const values = randomFloat32(n, 7, -1, 1);
    const targets = randomUint32(n, 8, bins);
    const kernel = defineKernel(device, {
      label: "deposit",
      workgroupSize: 256,
      uses: [fixedPointModule({ scale: SCALE })],
      bindings: {
        values: { storage: "array<f32>" },
        targets: { storage: "array<u32>" },
        acc: { storage: "array<atomic<i32>>", access: "read_write" },
      },
      preamble: atomicAddFixed("acc"),
      body: `if (index >= arrayLength(&values)) { return; }
accAddFixed(targets[index], values[index] * 0.5);`,
    });
    for (let run = 0; run < 3; run++) {
      await expectKernel(device, {
        kernel,
        inputs: { values, targets, acc: bins },
        dispatch: { count: n },
        reference: ({ acc }) => {
          for (let i = 0; i < n; i++) acc[targets[i]!] = (acc[targets[i]!]! + toFixed(Math.fround(values[i]! * 0.5), SCALE)) | 0;
        },
        tolerance: { integer: 0 },
      });
    }
  });
});
