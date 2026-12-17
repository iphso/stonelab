// Rendering inside someone else's frame: the contract between a host renderer (Loom's three.js
// WebGPURenderer, a game engine) and StoneLab's renderers.
//
// The host renders its scene first, into linear HDR colour with depth, then hands both over
// (HostFrame). A StoneLab renderer marches its volume at a fraction of the host's resolution,
// cut wherever the host's scene is nearer (the host's depth, resolved to that size), and blends
// the result -- premultiplied: light added, what is behind dimmed by the volume's opacity -- over
// the host's colour. The host then tone maps as it always does. Nothing of the host's (sky,
// ground, trees) is drawn by StoneLab; what the host shows of StoneLab's state (scorched ground,
// fire light) it reads from the solvers' fields and the surface map.
import { renderPipeline } from "@stonelab/physics/stack/pipelines";

export interface FrameView {
  /** (world - anchor) to clip, the host's own (consistent with its depth buffer). */
  viewProj: Float32Array;
  /** Where the host's render frame sits in the world (m; a floating origin), so neither it nor
   * the sims' positions have to pass through f32 at world scale: StoneLab subtracts in double
   * precision on the CPU and hands the GPU only window-local numbers. Default the world origin. */
  anchor?: readonly [number, number, number];
  /** The eye in world metres (double precision). */
  eye: readonly [number, number, number];
  /** Seconds, for animated noise (any clock). */
  time: number;
}

export interface HostFrame extends FrameView {
  /** The host's HDR colour (linear; e.g. rgba16float), blended over. */
  color: GPUTextureView;
  colorFormat: GPUTextureFormat;
  /** The host's scene depth, the same size as `color`; needs TEXTURE_BINDING. */
  depth: GPUTextureView;
  /** Its format: renderers that draw geometry into the host's frame (the fire's logs) test and
   * write the host's depth. Without it they draw volumes only. */
  depthFormat?: GPUTextureFormat;
  /** The depth as an attachment, if `depth` (a depth-aspect view for sampling) can't be one. */
  depthAttachment?: GPUTextureView;
  /** 1, or the MSAA sample count of `color`. */
  sampleCount: number;
  /** Where an MSAA `color` resolves to (the host's single-sample copy), if anywhere. */
  colorResolve?: GPUTextureView;
  /** Whether `depth` is multisampled (default: sampleCount > 1). */
  depthMultisampled?: boolean;
  /** Depth 1 at the near plane, 0 at infinity (three's reversedDepthBuffer). */
  reversedZ: boolean;
  width: number;
  height: number;
}

const FULLSCREEN = /* wgsl */ `
struct VsOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f }
@vertex fn vs(@builtin(vertex_index) i: u32) -> VsOut {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
  var o: VsOut;
  o.pos = vec4f(p, 0.0, 1.0);
  o.uv = vec2f(p.x, -p.y) * 0.5 + 0.5;
  return o;
}`;

/** `m` (column-major) followed by a translation by `t`: m x T(t), in double precision. */
export function translated(m: ArrayLike<number>, t: readonly number[]): Float64Array {
  const r = Float64Array.from(m as ArrayLike<number>);
  for (let i = 0; i < 4; i++) r[12 + i] = m[i]! * t[0]! + m[4 + i]! * t[1]! + m[8 + i]! * t[2]! + m[12 + i]!;
  return r;
}

/** The inverse of a 4x4 (column-major), in double precision; null if singular. */
export function inverted(m: ArrayLike<number>): Float64Array | null {
  const a = Float64Array.from(m as ArrayLike<number>), inv = new Float64Array(16);
  inv[0] = a[5]! * a[10]! * a[15]! - a[5]! * a[11]! * a[14]! - a[9]! * a[6]! * a[15]! + a[9]! * a[7]! * a[14]! + a[13]! * a[6]! * a[11]! - a[13]! * a[7]! * a[10]!;
  inv[4] = -a[4]! * a[10]! * a[15]! + a[4]! * a[11]! * a[14]! + a[8]! * a[6]! * a[15]! - a[8]! * a[7]! * a[14]! - a[12]! * a[6]! * a[11]! + a[12]! * a[7]! * a[10]!;
  inv[8] = a[4]! * a[9]! * a[15]! - a[4]! * a[11]! * a[13]! - a[8]! * a[5]! * a[15]! + a[8]! * a[7]! * a[13]! + a[12]! * a[5]! * a[11]! - a[12]! * a[7]! * a[9]!;
  inv[12] = -a[4]! * a[9]! * a[14]! + a[4]! * a[10]! * a[13]! + a[8]! * a[5]! * a[14]! - a[8]! * a[6]! * a[13]! - a[12]! * a[5]! * a[10]! + a[12]! * a[6]! * a[9]!;
  inv[1] = -a[1]! * a[10]! * a[15]! + a[1]! * a[11]! * a[14]! + a[9]! * a[2]! * a[15]! - a[9]! * a[3]! * a[14]! - a[13]! * a[2]! * a[11]! + a[13]! * a[3]! * a[10]!;
  inv[5] = a[0]! * a[10]! * a[15]! - a[0]! * a[11]! * a[14]! - a[8]! * a[2]! * a[15]! + a[8]! * a[3]! * a[14]! + a[12]! * a[2]! * a[11]! - a[12]! * a[3]! * a[10]!;
  inv[9] = -a[0]! * a[9]! * a[15]! + a[0]! * a[11]! * a[13]! + a[8]! * a[1]! * a[15]! - a[8]! * a[3]! * a[13]! - a[12]! * a[1]! * a[11]! + a[12]! * a[3]! * a[9]!;
  inv[13] = a[0]! * a[9]! * a[14]! - a[0]! * a[10]! * a[13]! - a[8]! * a[1]! * a[14]! + a[8]! * a[2]! * a[13]! + a[12]! * a[1]! * a[10]! - a[12]! * a[2]! * a[9]!;
  inv[2] = a[1]! * a[6]! * a[15]! - a[1]! * a[7]! * a[14]! - a[5]! * a[2]! * a[15]! + a[5]! * a[3]! * a[14]! + a[13]! * a[2]! * a[7]! - a[13]! * a[3]! * a[6]!;
  inv[6] = -a[0]! * a[6]! * a[15]! + a[0]! * a[7]! * a[14]! + a[4]! * a[2]! * a[15]! - a[4]! * a[3]! * a[14]! - a[12]! * a[2]! * a[7]! + a[12]! * a[3]! * a[6]!;
  inv[10] = a[0]! * a[5]! * a[15]! - a[0]! * a[7]! * a[13]! - a[4]! * a[1]! * a[15]! + a[4]! * a[3]! * a[13]! + a[12]! * a[1]! * a[7]! - a[12]! * a[3]! * a[5]!;
  inv[14] = -a[0]! * a[5]! * a[14]! + a[0]! * a[6]! * a[13]! + a[4]! * a[1]! * a[14]! - a[4]! * a[2]! * a[13]! - a[12]! * a[1]! * a[6]! + a[12]! * a[2]! * a[5]!;
  inv[3] = -a[1]! * a[6]! * a[11]! + a[1]! * a[7]! * a[10]! + a[5]! * a[2]! * a[11]! - a[5]! * a[3]! * a[10]! - a[9]! * a[2]! * a[7]! + a[9]! * a[3]! * a[6]!;
  inv[7] = a[0]! * a[6]! * a[11]! - a[0]! * a[7]! * a[10]! - a[4]! * a[2]! * a[11]! + a[4]! * a[3]! * a[10]! + a[8]! * a[2]! * a[7]! - a[8]! * a[3]! * a[6]!;
  inv[11] = -a[0]! * a[5]! * a[11]! + a[0]! * a[7]! * a[9]! + a[4]! * a[1]! * a[11]! - a[4]! * a[3]! * a[9]! - a[8]! * a[1]! * a[7]! + a[8]! * a[3]! * a[5]!;
  inv[15] = a[0]! * a[5]! * a[10]! - a[0]! * a[6]! * a[9]! - a[4]! * a[1]! * a[10]! + a[4]! * a[2]! * a[9]! + a[8]! * a[1]! * a[6]! - a[8]! * a[2]! * a[5]!;
  const det = a[0]! * inv[0]! + a[1]! * inv[4]! + a[2]! * inv[8]! + a[3]! * inv[12]!;
  if (det === 0) return null;
  for (let i = 0; i < 16; i++) inv[i]! /= det;
  return inv;
}

/** Per device: resolves a host's depth to a lower resolution, and composites premultiplied
 * results over a host's colour. Shared by every renderer that embeds. */
export class HostCompositor {
  private depthTex: GPUTexture | null = null;

  constructor(private readonly device: GPUDevice) {}

  private resolvePipeline(multisampled: boolean, reversedZ: boolean): GPURenderPipeline {
    // Each low-res texel keeps the nearest or the farthest depth of its footprint, alternating in
    // a checkerboard: the march behind thin near things (grass blades, twigs) still happens in
    // the far texels, and the composite's depth-matched upsample picks whichever fits each pixel.
    const code = `${FULLSCREEN}
@group(0) @binding(0) var hostDepth: ${multisampled ? "texture_depth_multisampled_2d" : "texture_depth_2d"};
const REVERSED = ${reversedZ};
@fragment fn fs(in: VsOut) -> @builtin(frag_depth) f32 {
  let size = vec2f(textureDimensions(hostDepth));
  let low = in.pos.xy - 0.5;
  let scale = size * fwidth(in.uv);   // the footprint: host pixels per low-res texel
  let base = in.uv * size - 0.5 * scale;
  var near = select(1.0, 0.0, REVERSED);
  var far = select(0.0, 1.0, REVERSED);
  for (var j = 0; j < 2; j++) {
    for (var i = 0; i < 2; i++) {
      let c = vec2i(clamp(base + (vec2f(f32(i), f32(j)) + 0.5) * scale * 0.5, vec2f(0.0), size - 1.0));
      let d = textureLoad(hostDepth, c, 0);
      if (REVERSED) { near = max(near, d); far = min(far, d); } else { near = min(near, d); far = max(far, d); }
    }
  }
  let checker = (u32(low.x) + u32(low.y)) & 1u;
  return select(far, near, checker == 0u);
}`;
    return renderPipeline(this.device, code, () => {
      const module = this.device.createShaderModule({ code, label: "host depth resolve" });
      return this.device.createRenderPipeline({
        label: "host depth resolve",
        layout: "auto",
        vertex: { module, entryPoint: "vs" },
        fragment: { module, entryPoint: "fs", targets: [] },
        depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "always" },
        primitive: { topology: "triangle-list" },
      });
    });
  }

  private compositePipeline(format: GPUTextureFormat, sampleCount: number, multisampledDepth: boolean, reversedZ: boolean): GPURenderPipeline {
    // depth-matched upsample: of the four low-res texels around a pixel, the ones whose depth
    // (the resolve's) matches the pixel's own weigh most -- so the volume's edges follow the
    // host's full-res silhouettes instead of the low-res grid
    const code = `${FULLSCREEN}
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var lowDepth: texture_depth_2d;
@group(0) @binding(2) var hostDepth: ${multisampledDepth ? "texture_depth_multisampled_2d" : "texture_depth_2d"};
const REVERSED = ${reversedZ};
// ~ near / view distance, either convention (exact for reversed-Z, close for a far plane >> near)
fn invZ(d: f32) -> f32 { return select(1.0 - d, d, REVERSED); }
@fragment fn fs(in: VsOut) -> @location(0) vec4f {
  let wf = invZ(textureLoad(hostDepth, vec2i(in.pos.xy), 0));
  let lsize = vec2i(textureDimensions(src));
  let p = in.uv * vec2f(lsize) - 0.5;
  let b = vec2i(floor(p));
  let f = p - floor(p);
  var acc = vec4f(0.0);
  var wsum = 0.0;
  for (var k = 0; k < 4; k++) {
    let o = vec2i(k & 1, k >> 1);
    let c = clamp(b + o, vec2i(0), lsize - 1);
    let wl = invZ(textureLoad(lowDepth, c, 0));
    let rel = abs(wl - wf) / max(max(wl, wf), 1e-7);
    let bw = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
    let w = (bw + 1e-4) / (rel * rel * 400.0 + 1e-3);
    acc += w * textureLoad(src, c, 0);
    wsum += w;
  }
  return acc / wsum;
}`;
    return renderPipeline(this.device, `${code}|${format}|${sampleCount}`, () => {
      const module = this.device.createShaderModule({ code, label: "host composite" });
      return this.device.createRenderPipeline({
        label: "host composite",
        layout: "auto",
        vertex: { module, entryPoint: "vs" },
        fragment: { module, entryPoint: "fs", targets: [{ format, blend: { color: { srcFactor: "one", dstFactor: "one-minus-src-alpha" }, alpha: { srcFactor: "zero", dstFactor: "one" } } }] },
        multisample: { count: sampleCount },
        primitive: { topology: "triangle-list" },
      });
    });
  }

  /** The host's depth at width x height (depth32float, same convention), for a march to cut by. */
  resolveDepth(encoder: GPUCommandEncoder, host: HostFrame, width: number, height: number): GPUTextureView {
    if (!this.depthTex || this.depthTex.width !== width || this.depthTex.height !== height) {
      this.depthTex?.destroy();
      this.depthTex = this.device.createTexture({ size: [width, height], format: "depth32float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING, label: "host depth (resolved)" });
    }
    const pipeline = this.resolvePipeline(host.depthMultisampled ?? host.sampleCount > 1, host.reversedZ);
    const group = this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: host.depth }] });
    const view = this.depthTex.createView();
    const pass = encoder.beginRenderPass({ label: "host depth resolve", colorAttachments: [], depthStencilAttachment: { view, depthLoadOp: "clear", depthClearValue: host.reversedZ ? 0 : 1, depthStoreOp: "store" } });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.draw(3);
    pass.end();
    return view;
  }

  /** Blends `src` (premultiplied rgba16float, marched against the last resolveDepth) over the
   * host's colour, upsampled to the host's depth. */
  composite(encoder: GPUCommandEncoder, src: GPUTexture, host: HostFrame): void {
    const pipeline = this.compositePipeline(host.colorFormat, host.sampleCount, host.depthMultisampled ?? host.sampleCount > 1, host.reversedZ);
    if (!this.depthTex) throw new Error("HostCompositor.composite: resolveDepth first");
    const group = this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: src.createView() }, { binding: 1, resource: this.depthTex.createView() }, { binding: 2, resource: host.depth }] });
    const pass = encoder.beginRenderPass({ label: "host composite", colorAttachments: [{ view: host.color, ...(host.colorResolve ? { resolveTarget: host.colorResolve } : {}), loadOp: "load", storeOp: "store" }] });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.draw(3);
    pass.end();
  }

  destroy(): void {
    this.depthTex?.destroy();
  }
}
