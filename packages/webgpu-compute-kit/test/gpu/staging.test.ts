import { beforeAll, expect, it } from "vitest";
import { requestComputeDevice } from "../../src/device.js";
import { createStorageBuffer, readBuffers } from "../../src/buffers.js";
import { ReadbackPool, StagedWrites } from "../../src/staging.js";

let device: GPUDevice;
beforeAll(async () => {
  ({ device } = await requestComputeDevice({ onUncapturedError: (e) => { throw new Error(e.message); } }));
});

/** Stages `values[i]` into one buffer, then copies that buffer out to slot i -- all in one
 * encoder. Each slot must see its own value, not the last one written. */
async function stageSequence(staged: StagedWrites, values: number[]): Promise<Uint32Array> {
  const uniform = createStorageBuffer(device, 16);
  const out = createStorageBuffer(device, values.length * 16);
  const encoder = device.createCommandEncoder();
  values.forEach((v, i) => {
    staged.write(encoder, uniform, 0, new Uint32Array([v, v + 1, v + 2, v + 3]));
    encoder.copyBufferToBuffer(uniform, 0, out, i * 16, 16);
  });
  staged.flush();
  device.queue.submit([encoder.finish()]);
  const [read] = await readBuffers(device, [{ buffer: out, byteLength: values.length * 16 }], "u32");
  uniform.destroy();
  out.destroy();
  return read!;
}

it("each staged write takes effect at its own point of the command stream", async () => {
  const staged = new StagedWrites(device);
  const values = [10, 20, 30, 40, 50];
  const read = await stageSequence(staged, values);
  expect(Array.from(read)).toEqual(values.flatMap((v) => [v, v + 1, v + 2, v + 3]));
  // Reused for the next frame.
  const again = await stageSequence(staged, [7, 8]);
  expect(Array.from(again)).toEqual([7, 8, 9, 10, 8, 9, 10, 11]);
  staged.destroy();
});

it("a frame staging more than the ring holds grows it and keeps earlier writes", async () => {
  const staged = new StagedWrites(device, 256);
  const values = Array.from({ length: 40 }, (_, i) => i * 100); // 40 x 16 B > 256 B
  const read = await stageSequence(staged, values);
  expect(Array.from(read)).toEqual(values.flatMap((v) => [v, v + 1, v + 2, v + 3]));
  // And the frame after the growth (which destroys the outgrown ring).
  const again = await stageSequence(staged, [1, 2, 3]);
  expect(Array.from(again)).toEqual([1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5, 6]);
  staged.destroy();
});

it("ReadbackPool reuses its staging buffers across reads", async () => {
  const pool = new ReadbackPool(device);
  const buffer = createStorageBuffer(device, 16);
  for (let i = 0; i < 5; i++) {
    device.queue.writeBuffer(buffer, 0, new Float32Array([i, i * 2, i * 3, i * 4]));
    const [read] = await pool.read([{ buffer, byteLength: 16 }]);
    expect(Array.from(read!)).toEqual([i, i * 2, i * 3, i * 4]);
  }
  expect(pool.size).toBe(1);
  // Overlapping reads each hold their own.
  const both = await Promise.all([pool.read([{ buffer, byteLength: 16 }]), pool.read([{ buffer, byteLength: 16 }], "u32")]);
  expect(both[1]![0]).toBeInstanceOf(Uint32Array);
  expect(pool.size).toBe(2);
  pool.destroy();
  buffer.destroy();
});
