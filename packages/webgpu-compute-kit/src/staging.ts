import type { BufferRead, ReadFormat } from "./buffers.js";

function paddedSize(byteLength: number): number {
  return Math.max(4, Math.ceil(byteLength / 4) * 4);
}

type ReadResult<F extends ReadFormat> = F extends "u32" ? Uint32Array : F extends "i32" ? Int32Array : Float32Array;

/**
 * `readBuffers` for reads that repeat every frame (a max speed, a solver's residual, a
 * particle count): the mappable staging buffers are kept and reused once unmapped, instead of
 * a createBuffer + destroy per read. Allocation churn is what a per-frame readback costs on a
 * phone, where buffer creation is a trip to the GPU process and its memory is shared with
 * everything else.
 *
 * Staging buffers are pooled by padded size; a read takes one that is not mapped or pending,
 * or makes one. Reads in flight at once each hold their own, so the pool grows to the number
 * of overlapping reads and stays there.
 */
export class ReadbackPool {
  private readonly free = new Map<number, GPUBuffer[]>();
  private readonly all: GPUBuffer[] = [];

  constructor(
    private readonly device: GPUDevice,
    private readonly label = "readback",
  ) {}

  private take(size: number): GPUBuffer {
    const buffer = this.free.get(size)?.pop();
    if (buffer) return buffer;
    const made = this.device.createBuffer({ label: this.label, size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.all.push(made);
    return made;
  }

  private give(buffer: GPUBuffer): void {
    const list = this.free.get(buffer.size);
    if (list) list.push(buffer);
    else this.free.set(buffer.size, [buffer]);
  }

  /** Copies each read into a staging buffer (one encoder, one submit) and maps them all
   * concurrently -- the same contract as `readBuffers`. */
  async read<F extends ReadFormat = "f32">(reads: readonly BufferRead[], format?: F): Promise<ReadResult<F>[]> {
    const staging = reads.map(({ byteLength }) => this.take(paddedSize(byteLength)));
    const encoder = this.device.createCommandEncoder({ label: this.label });
    reads.forEach(({ buffer, byteLength, byteOffset = 0 }, i) => {
      encoder.copyBufferToBuffer(buffer, byteOffset, staging[i]!, 0, paddedSize(byteLength));
    });
    this.device.queue.submit([encoder.finish()]);

    const Ctor = format === "u32" ? Uint32Array : format === "i32" ? Int32Array : Float32Array;
    return Promise.all(
      reads.map(async ({ byteLength }, i) => {
        const buffer = staging[i]!;
        try {
          await buffer.mapAsync(GPUMapMode.READ);
        } catch (err) {
          // Device lost (or destroyed): the buffer is no use to anyone.
          buffer.destroy();
          throw err;
        }
        const copy = new Ctor(buffer.getMappedRange(0, byteLength).slice(0));
        buffer.unmap();
        this.give(buffer);
        return copy as ReadResult<F>;
      }),
    );
  }

  /** Staging buffers held (free or in flight). */
  get size(): number {
    return this.all.length;
  }

  destroy(): void {
    for (const buffer of this.all) buffer.destroy();
    this.all.length = 0;
    this.free.clear();
  }
}

/**
 * Buffer writes that take effect at a point in a command encoder's stream, rather than at the
 * next submit. `queue.writeBuffer` lands before the whole next submit, so a solver whose step
 * size lives in a uniform has to submit once per step -- every step would otherwise see the
 * last step's values. With this, each step's values go into a staging ring (CPU-side, uploaded
 * by one writeBuffer in `flush`) and a `copyBufferToBuffer` from that ring into the uniform is
 * recorded where the step begins: any number of steps, one submit.
 *
 * Safe to reuse every frame: the next frame's upload is a queue operation, ordered after the
 * previous frame's submit has executed. The ring grows (to the next power of two) if a frame
 * stages more than it holds.
 *
 * Usage: `write(encoder, target, offset, data)` as often as needed while encoding, then
 * `flush()` immediately before `queue.submit` of that encoder. Targets need COPY_DST
 * (`createUniformBuffer` and `createStorageBuffer` buffers have it).
 */
export class StagedWrites {
  private ring: GPUBuffer;
  private mirror: Uint8Array<ArrayBuffer>;
  private cursor = 0;
  /** Rings outgrown this frame: recorded copies still read them, so they get this frame's
   * upload too. */
  private retired: { ring: GPUBuffer; bytes: number }[] = [];
  /** Rings outgrown last frame, destroyed at the next flush -- after the submit that used
   * them (destroy waits for submitted work; it must not precede the submit). */
  private retiring: GPUBuffer[] = [];

  constructor(
    private readonly device: GPUDevice,
    initialBytes = 4096,
    private readonly label = "staged writes",
  ) {
    this.ring = this.makeRing(Math.max(256, initialBytes));
    this.mirror = new Uint8Array(this.ring.size);
  }

  private makeRing(size: number): GPUBuffer {
    return this.device.createBuffer({ label: this.label, size, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  }

  /** Records, at this point of `encoder`, a write of `data` into `target` at `offset` (both
   * multiples of 4). Must be called outside any pass. */
  write(encoder: GPUCommandEncoder, target: GPUBuffer, offset: number, data: ArrayBuffer | ArrayBufferView): void {
    const bytes = data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    const size = paddedSize(bytes.byteLength);
    if (offset % 4 !== 0) throw new Error(`StagedWrites: offset ${offset} is not a multiple of 4`);
    if (this.cursor + size > this.mirror.byteLength) this.grow(this.cursor + size);
    this.mirror.set(bytes, this.cursor);
    encoder.copyBufferToBuffer(this.ring, this.cursor, target, offset, size);
    this.cursor += size;
  }

  /** A bigger ring. The copies already recorded this frame read the old one, which therefore
   * gets the same upload in `flush` and is destroyed only after it. */
  private grow(needed: number): void {
    let size = this.mirror.byteLength;
    while (size < needed) size *= 2;
    const mirror = new Uint8Array(size);
    mirror.set(this.mirror.subarray(0, this.cursor));
    this.retired.push({ ring: this.ring, bytes: this.cursor });
    this.ring = this.makeRing(size);
    this.mirror = mirror;
  }

  /** Uploads everything staged since the last flush. Call right before submitting the
   * encoder(s) the writes were recorded into. */
  flush(): void {
    for (const old of this.retiring) old.destroy();
    this.retiring = this.retired.map((old) => old.ring);
    for (const old of this.retired) this.device.queue.writeBuffer(old.ring, 0, this.mirror, 0, old.bytes);
    this.retired = [];
    if (this.cursor > 0) this.device.queue.writeBuffer(this.ring, 0, this.mirror, 0, this.cursor);
    this.cursor = 0;
  }

  /** Bytes staged since the last flush. */
  get staged(): number {
    return this.cursor;
  }

  destroy(): void {
    this.ring.destroy();
    for (const old of this.retired) old.ring.destroy();
    for (const old of this.retiring) old.destroy();
    this.retired = [];
    this.retiring = [];
  }
}
