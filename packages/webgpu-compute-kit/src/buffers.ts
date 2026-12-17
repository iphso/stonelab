function paddedSize(byteLength: number): number {
  return Math.max(4, Math.ceil(byteLength / 4) * 4);
}

/** Allocates one storage buffer of `byteLength` (padded) bytes. Callers decide their own
 * reuse policy -- e.g. BufferPool (pool.ts) pools the buffers this returns across calls,
 * rather than this function tracking any lifecycle itself. STORAGE|COPY_SRC|COPY_DST
 * covers every compute use: as a kernel's input/output binding, and as the source of a
 * final readback copy. `extraUsage` ORs in anything else a caller needs on the same
 * buffer (e.g. VERTEX to draw straight from a particle buffer, INDIRECT for
 * GPU-driven dispatch sizes). */
export function createStorageBuffer(device: GPUDevice, byteLength: number, extraUsage: number = 0, label?: string): GPUBuffer {
  return device.createBuffer({
    label,
    size: paddedSize(byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST | extraUsage,
  });
}

/** Uniform buffer initialized with `data`. Size is rounded up to a 16-byte multiple:
 * a uniform binding must cover the WGSL struct's full (16-aligned) size, and a buffer
 * sized to the raw data length fails bind-group validation whenever a struct ends
 * mid-row. Pair with `uniformStruct` (uniforms.ts), whose layouts are already 16-padded. */
export function createUniformBuffer(device: GPUDevice, data: ArrayBuffer, label?: string): GPUBuffer {
  const buffer = device.createBuffer({
    label,
    size: Math.max(16, Math.ceil(data.byteLength / 16) * 16),
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(buffer, 0, data);
  return buffer;
}

/** Uploads a byte range sliced out of a larger blob (e.g. one weight's slice of a packed
 * weights file) into a fresh storage buffer. */
export function uploadBufferSlice(
  device: GPUDevice,
  blob: Uint8Array,
  byteOffset: number,
  byteLength: number,
): GPUBuffer {
  const buffer = createStorageBuffer(device, byteLength);
  device.queue.writeBuffer(buffer, 0, blob as unknown as Uint8Array<ArrayBuffer>, byteOffset, byteLength);
  return buffer;
}

// @webgpu/types' BufferSource is still pinned to ArrayBufferView<ArrayBuffer>, while TS
// 5.7+ made typed arrays generic over ArrayBufferLike by default -- hence the casts.
export function uploadFloat32(device: GPUDevice, data: Float32Array, extraUsage: number = 0, label?: string): GPUBuffer {
  const buffer = createStorageBuffer(device, data.byteLength, extraUsage, label);
  device.queue.writeBuffer(buffer, 0, data as unknown as Float32Array<ArrayBuffer>);
  return buffer;
}

/** Any 4-byte-element typed array (u32 counters, i32 fixed-point accumulators, packed
 * flags) -- the f32-only `uploadFloat32` forced callers to reinterpret through a
 * Float32Array view first. */
export function uploadTyped(
  device: GPUDevice,
  data: Float32Array | Uint32Array | Int32Array,
  extraUsage: number = 0,
  label?: string,
): GPUBuffer {
  const buffer = createStorageBuffer(device, data.byteLength, extraUsage, label);
  device.queue.writeBuffer(buffer, 0, data as unknown as Uint32Array<ArrayBuffer>);
  return buffer;
}

/** A freshly created GPUBuffer is zero-initialized per the WebGPU spec -- used for
 * bindings that need a valid zero-filled buffer (e.g. a bias-less op's bias slot). */
export function zeroBuffer(device: GPUDevice, byteLength: number): GPUBuffer {
  return createStorageBuffer(device, byteLength);
}

export type ReadFormat = "f32" | "u32" | "i32";

export interface BufferRead {
  buffer: GPUBuffer;
  byteLength: number;
  /** Byte offset into `buffer` to start reading from (must be a multiple of 4). */
  byteOffset?: number;
}

type ReadResult<F extends ReadFormat> = F extends "u32" ? Uint32Array : F extends "i32" ? Int32Array : Float32Array;

/** Copies each `buffer` into a staging buffer and reads it back. All copies are submitted
 * together in one encoder, then every mapAsync is awaited concurrently (not in sequence) --
 * matters most for many-buffer reads, where sequential awaits would add up each one's
 * latency instead of overlapping them.
 *
 * No `onSubmittedWorkDone()` before mapping: mapAsync already resolves only once the copy
 * has executed, and awaiting both just stacks that call's own ~30ms latency on top
 * (physicsDemo's readFloat32Buffer did exactly this). Staging buffers are destroyed on
 * every path, including a rejected mapAsync (device lost) -- the old version leaked them. */
export async function readBuffers<F extends ReadFormat = "f32">(
  device: GPUDevice,
  reads: readonly BufferRead[],
  format?: F,
): Promise<ReadResult<F>[]> {
  const staging = reads.map(({ byteLength }) =>
    device.createBuffer({
      size: paddedSize(byteLength),
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    }),
  );

  const encoder = device.createCommandEncoder();
  reads.forEach(({ buffer, byteLength, byteOffset = 0 }, i) => {
    encoder.copyBufferToBuffer(buffer, byteOffset, staging[i]!, 0, paddedSize(byteLength));
  });
  device.queue.submit([encoder.finish()]);

  const Ctor = format === "u32" ? Uint32Array : format === "i32" ? Int32Array : Float32Array;
  return Promise.all(
    reads.map(async ({ byteLength }, i) => {
      const stagingBuffer = staging[i]!;
      try {
        await stagingBuffer.mapAsync(GPUMapMode.READ);
        const copy = new Ctor(stagingBuffer.getMappedRange(0, byteLength).slice(0));
        stagingBuffer.unmap();
        return copy as ReadResult<F>;
      } finally {
        stagingBuffer.destroy();
      }
    }),
  );
}
