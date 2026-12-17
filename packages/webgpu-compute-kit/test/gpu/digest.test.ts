import { beforeAll, describe, expect, it } from "vitest";
import { requestComputeDevice } from "../../src/device.js";
import { createStorageBuffer, uploadTyped } from "../../src/buffers.js";
import { defineKernel } from "../../src/kernel.js";
import { expectKernel, randomFloat32, randomUint32 } from "../../src/verify.js";
import {
  DIGEST_MAX_PARTIALS,
  DIGEST_WORKGROUP_SIZE,
  digestBuffer,
  digestCombine,
  digestFinishSpec,
  digestGroupCount,
  digestHex,
  digestHost,
  digestPartialSpec,
  digestPartialsHost,
  digestWord,
  GpuDigest,
} from "../../src/digest.js";

let device: GPUDevice;
beforeAll(async () => {
  ({ device } = await requestComputeDevice({ onUncapturedError: (e) => { throw new Error(e.message); } }));
});

describe("GpuDigest", () => {
  it("partial pass matches the CPU partials exactly (tolerance zero), including a partial last workgroup", async () => {
    const count = 100_003;
    const words = randomUint32(count, 11);
    const numGroups = digestGroupCount(count);
    expect(numGroups).toBe(DIGEST_MAX_PARTIALS);
    await expectKernel(device, {
      kernel: defineKernel(device, digestPartialSpec),
      inputs: { params: { count, numGroups, outIndex: 0 }, data: words, partials: 2 * numGroups },
      dispatch: { workgroups: [numGroups] },
      reference: ({ partials }) => partials.set(digestPartialsHost(words, count, numGroups)),
      tolerance: { integer: 0 },
    });
  });

  it("finish pass folds the partials and the length term exactly", async () => {
    const numGroups = 37;
    const count = 5000;
    const partials = randomUint32(2 * numGroups, 12);
    await expectKernel(device, {
      kernel: defineKernel(device, digestFinishSpec),
      inputs: { params: { count, numGroups, outIndex: 1 }, partials, out: 4 },
      dispatch: { workgroups: [1] },
      reference: ({ out }) => {
        let acc = { lo: 0, hi: 0 };
        for (let g = 0; g < numGroups; g++) acc = digestCombine(acc, { lo: partials[2 * g]!, hi: partials[2 * g + 1]! });
        acc = digestCombine(acc, digestWord((0xffffffff - count) >>> 0, count));
        out[2] = acc.lo;
        out[3] = acc.hi;
      },
      tolerance: { integer: 0 },
    });
  });

  it.each([1, 2, 255, 256, 257, 4096, 70_001])("agrees with digestHost for %i words", async (count) => {
    const words = randomUint32(count, count);
    const buffer = uploadTyped(device, words);
    const gpu = await digestBuffer(device, buffer, count);
    buffer.destroy();
    expect(digestHex(gpu)).toBe(digestHex(digestHost(words)));
  });

  it("gives identical bits under any workgroup count, and for float data", async () => {
    const count = 300_000;
    const floats = randomFloat32(count, 5, -1e6, 1e6);
    const buffer = uploadTyped(device, floats);
    const out = createStorageBuffer(device, 8 * 4, GPUBufferUsage.COPY_SRC);
    const digest = new GpuDigest(device);
    await digest.check();
    const seen = new Set<string>();
    for (const numGroups of [1, 3, 64, 256]) {
      const bound = digest.bind(buffer, count, out, 0, numGroups);
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      bound.encode(pass);
      pass.end();
      device.queue.submit([encoder.finish()]);
      const { readBuffers } = await import("../../src/buffers.js");
      const [words] = await readBuffers(device, [{ buffer: out, byteLength: 8 }], "u32");
      seen.add(digestHex({ lo: words![0]!, hi: words![1]! }));
      bound.destroy();
    }
    expect([...seen]).toEqual([digestHex(digestHost(floats))]);
    buffer.destroy();
    out.destroy();
  });

  it("digests a sub-range through a binding offset", async () => {
    const words = randomUint32(2048, 99);
    const buffer = uploadTyped(device, words);
    const out = createStorageBuffer(device, 8, GPUBufferUsage.COPY_SRC);
    const digest = new GpuDigest(device);
    const bound = digest.bind({ buffer, offset: 1024, size: 1024 }, DIGEST_WORKGROUP_SIZE, out);
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    bound.encode(pass);
    pass.end();
    device.queue.submit([encoder.finish()]);
    const { readBuffers } = await import("../../src/buffers.js");
    const [result] = await readBuffers(device, [{ buffer: out, byteLength: 8 }], "u32");
    expect(digestHex({ lo: result![0]!, hi: result![1]! })).toBe(digestHex(digestHost(words.subarray(256, 512))));
    bound.destroy();
    buffer.destroy();
    out.destroy();
  });
});
