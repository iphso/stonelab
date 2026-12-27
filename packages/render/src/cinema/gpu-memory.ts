// `--buffers` for the Node film scripts: what a film-scale run holds on the GPU, by label. For sizing
// sims and renders against a shared card (and WebGPU's largest storage binding).

const BYTES_PER_TEXEL: Record<string, number> = {
  r8unorm: 1, r8uint: 1, r16float: 2, r16uint: 2, r32float: 4, r32uint: 4, rg16float: 4, rg32float: 8,
  rgba8unorm: 4, "rgba8unorm-srgb": 4, bgra8unorm: 4, rgba16float: 8, rgba32float: 16, rg11b10ufloat: 4, depth32float: 4,
};

/** Wraps the device's createBuffer and createTexture to record every allocation (net of destroy) and,
 * at exit, lists every one of 64 MB or more by label (largest first) with the totals and the peak held,
 * flagging buffers over `maxBinding`. Textures of formats it doesn't know count 4 bytes a texel. */
export function logGpuMemory(device: GPUDevice, maxBinding: number): void {
  const made: { label: string; size: number; kind: "buffer" | "texture" }[] = [];
  let live = 0;
  let peak = 0;
  const track = <T extends { destroy(): void }>(obj: T, label: string, size: number, kind: "buffer" | "texture"): T => {
    made.push({ label, size, kind });
    live += size;
    peak = Math.max(peak, live);
    const destroy = obj.destroy.bind(obj);
    let gone = false;
    obj.destroy = () => {
      if (!gone) live -= size;
      gone = true;
      destroy();
    };
    return obj;
  };
  const createBuffer = device.createBuffer.bind(device);
  device.createBuffer = (d: GPUBufferDescriptor) => track(createBuffer(d), d.label ?? "(no label)", d.size, "buffer");
  const createTexture = device.createTexture.bind(device);
  device.createTexture = (d: GPUTextureDescriptor) => {
    const s = d.size as number[] | GPUExtent3DDict;
    const [w, h, z] = Array.isArray(s) ? [s[0] ?? 1, s[1] ?? 1, s[2] ?? 1] : [s.width, s.height ?? 1, s.depthOrArrayLayers ?? 1];
    const mips = d.mipLevelCount ?? 1;
    const size = w * h * z * (BYTES_PER_TEXEL[d.format] ?? 4) * (mips > 1 ? 4 / 3 : 1);
    return track(createTexture(d), `${d.label ?? "(no label)"} [${d.format}]`, size, "texture");
  };
  process.on("exit", () => {
    const mb = (b: number) => (b / 2 ** 20).toFixed(0).padStart(7) + " MB";
    const byLabel = new Map<string, { size: number; count: number; largest: number; kind: string }>();
    for (const { label, size, kind } of made) {
      const e = byLabel.get(label) ?? { size: 0, count: 0, largest: 0, kind };
      e.size += size; e.count++; e.largest = Math.max(e.largest, size);
      byLabel.set(label, e);
    }
    console.log(`gpu memory: ${made.length} buffers and textures made, peak held ${mb(peak)}, held at exit ${mb(live)}; largest storage binding ${mb(maxBinding)}`);
    for (const [label, e] of [...byLabel].sort((a, b) => b[1].largest - a[1].largest)) {
      if (e.largest < 64 * 2 ** 20) break;
      const over = e.kind === "buffer" && e.largest > maxBinding ? "  OVER THE BINDING LIMIT" : "";
      console.log(`${mb(e.largest)}${e.count > 1 ? ` x${e.count}` : "   "}  ${e.kind === "texture" ? "texture " : ""}${label}${over}`);
    }
  });
}
