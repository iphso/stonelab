// Reading a render target back to the CPU: for video sinks in Node, stills, flipbooks and pixel
// checks. Works anywhere WebGPU does. The one place row padding (256-byte rows) and half floats
// are handled; scripts that need pixels use this rather than mapping buffers themselves.

/** An IEEE half float (as its 16 bits) to a number. */
export function halfToFloat(h: number): number {
  const e = (h >> 10) & 31;
  const m = h & 1023;
  const s = h & 0x8000 ? -1 : 1;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}

export type ReadableFormat = "rgba8unorm" | "rgba16float";
const BYTES: Record<ReadableFormat, number> = { rgba8unorm: 4, rgba16float: 8 };

/** Reads a width x height texture back, double-buffered: rgba8unorm as tightly packed bytes,
 * rgba16float as tightly packed floats. Rows come top first. */
export class TextureReader {
  private readonly rowBytes: number;
  private readonly texel: number;
  private readonly buffers: GPUBuffer[];
  private n = 0;

  constructor(
    private readonly device: GPUDevice,
    readonly width: number,
    readonly height: number,
    readonly format: ReadableFormat = "rgba8unorm",
  ) {
    this.texel = BYTES[format];
    this.rowBytes = Math.ceil((width * this.texel) / 256) * 256;
    this.buffers = [0, 1].map(() => device.createBuffer({ size: this.rowBytes * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, label: "TextureReader" }));
  }

  /** Copies `texture` out (in its own submit, after everything already submitted) and returns its
   * bytes, tightly packed. */
  async read(texture: GPUTexture): Promise<Uint8Array> {
    const { width: W, height: H, rowBytes, texel } = this;
    const buffer = this.buffers[this.n++ % 2]!;
    const encoder = this.device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: rowBytes }, [W, H]);
    this.device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const mapped = new Uint8Array(buffer.getMappedRange());
    const out = new Uint8Array(W * H * texel);
    for (let y = 0; y < H; y++) out.set(mapped.subarray(y * rowBytes, y * rowBytes + W * texel), y * W * texel);
    buffer.unmap();
    return out;
  }

  /** An rgba16float texture as RGBA floats. */
  async readFloat(texture: GPUTexture): Promise<Float32Array> {
    if (this.format !== "rgba16float") throw new Error("readFloat needs a TextureReader made for rgba16float");
    const bytes = await this.read(texture);
    const halves = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2);
    const out = new Float32Array(halves.length);
    for (let i = 0; i < halves.length; i++) out[i] = halfToFloat(halves[i]!);
    return out;
  }

  destroy(): void {
    for (const b of this.buffers) b.destroy();
  }
}
