import { describe, expect, it } from "vitest";
import { createMockDevice } from "./mock-gpu.js";
import { createStorageBuffer, readBuffers, uploadFloat32 } from "../src/buffers.js";

describe("buffers", () => {
  it("pads storage buffer sizes to a 4-byte multiple, minimum 4", () => {
    const { device } = createMockDevice();
    expect((createStorageBuffer(device, 0) as unknown as { size: number }).size).toBe(4);
    expect((createStorageBuffer(device, 5) as unknown as { size: number }).size).toBe(8);
    expect((createStorageBuffer(device, 16) as unknown as { size: number }).size).toBe(16);
  });

  it("readBuffers reads back the requested byte length for each buffer", async () => {
    const { device } = createMockDevice();
    const bufferA = uploadFloat32(device, new Float32Array([1, 2, 3, 4]));
    const bufferB = uploadFloat32(device, new Float32Array([5, 6]));
    const [readA, readB] = await readBuffers(device, [
      { buffer: bufferA, byteLength: 16 },
      { buffer: bufferB, byteLength: 8 },
    ]);
    expect(readA).toHaveLength(4);
    expect(readB).toHaveLength(2);
  });
});

describe("readBuffers formats and cleanup", () => {
  it("returns the requested typed-array kind", async () => {
    const { device } = createMockDevice();
    const buffer = device.createBuffer({ size: 8, usage: 0 });
    const [asU32] = await readBuffers(device, [{ buffer, byteLength: 8 }], "u32");
    const [asI32] = await readBuffers(device, [{ buffer, byteLength: 8 }], "i32");
    expect(asU32).toBeInstanceOf(Uint32Array);
    expect(asI32).toBeInstanceOf(Int32Array);
  });

  it("destroys staging buffers even when mapAsync rejects", async () => {
    const { device, destroyedBuffers } = createMockDevice();
    const realCreate = device.createBuffer.bind(device);
    const staging: object[] = [];
    (device as unknown as { createBuffer: (d: GPUBufferDescriptor) => GPUBuffer }).createBuffer = (d) => {
      const b = realCreate(d);
      if (d.usage & GPUBufferUsage.MAP_READ) {
        (b as unknown as { mapAsync: () => Promise<void> }).mapAsync = async () => {
          throw new Error("device lost");
        };
        staging.push(b);
      }
      return b;
    };
    const source = realCreate({ size: 4, usage: 0 });
    await expect(readBuffers(device, [{ buffer: source, byteLength: 4 }])).rejects.toThrow(/device lost/);
    expect(staging.every((b) => destroyedBuffers.has(b))).toBe(true);
  });
});
