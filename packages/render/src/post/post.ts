// HDR post: a scene renders linear radiance into `hdrView` (rgba16float, possibly at a reduced
// render scale); encode() adds bloom and tonemaps to the output target.
//
// Bloom is the downsample/upsample pyramid of Jimenez, "Next Generation Post Processing in Call
// of Duty: Advanced Warfare" (SIGGRAPH 2014 course): a 13-tap filtered downsample per level,
// then a 3x3 tent upsample added back up the chain. Tonemapping is AgX (Troy Sobotka), in the
// common polynomial fit -- it desaturates toward white as radiance climbs, which is what keeps a
// white-hot core from clipping to a flat orange the way per-channel curves do.

const FULLSCREEN_VS = /* wgsl */ `
struct VsOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f }
@vertex fn vs(@builtin(vertex_index) i: u32) -> VsOut {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var o: VsOut;
  o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2f(p.x, 1.0 - p.y);
  return o;
}
`;

const DOWN_FS = /* wgsl */ `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> P: vec4f; // texel size of src in xy, first level flag in z, threshold in w
fn tap(uv: vec2f) -> vec3f { return textureSampleLevel(src, samp, uv, 0.0).rgb; }
fn karis(c: vec3f) -> f32 { return 1.0 / (1.0 + dot(c, vec3f(0.2126, 0.7152, 0.0722))); }
@fragment fn fs(in: VsOut) -> @location(0) vec4f {
  let t = P.xy;
  let a = tap(in.uv + t * vec2f(-2.0, -2.0)); let b = tap(in.uv + t * vec2f(0.0, -2.0)); let c = tap(in.uv + t * vec2f(2.0, -2.0));
  let d = tap(in.uv + t * vec2f(-2.0, 0.0)); let e = tap(in.uv); let f = tap(in.uv + t * vec2f(2.0, 0.0));
  let g = tap(in.uv + t * vec2f(-2.0, 2.0)); let h = tap(in.uv + t * vec2f(0.0, 2.0)); let i = tap(in.uv + t * vec2f(2.0, 2.0));
  let j = tap(in.uv + t * vec2f(-1.0, -1.0)); let k = tap(in.uv + t * vec2f(1.0, -1.0));
  let l = tap(in.uv + t * vec2f(-1.0, 1.0)); let m = tap(in.uv + t * vec2f(1.0, 1.0));
  if (P.z > 0.5) {
    // first level: Karis average of the five 2x2 groups kills single-pixel fireflies
    let g0 = (j + k + l + m) * 0.25; let g1 = (a + b + d + e) * 0.25; let g2 = (b + c + e + f) * 0.25;
    let g3 = (d + e + g + h) * 0.25; let g4 = (e + f + h + i) * 0.25;
    let w0 = karis(g0) * 0.5; let w1 = karis(g1) * 0.125; let w2 = karis(g2) * 0.125; let w3 = karis(g3) * 0.125; let w4 = karis(g4) * 0.125;
    let col = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / (w0 + w1 + w2 + w3 + w4);
    return vec4f(max(col - vec3f(P.w), vec3f(0.0)), 1.0);
  }
  let col = e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
  return vec4f(col, 1.0);
}
`;

const UP_FS = /* wgsl */ `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> P: vec4f; // texel size of src in xy, radius in z
fn tap(uv: vec2f) -> vec3f { return textureSampleLevel(src, samp, uv, 0.0).rgb; }
@fragment fn fs(in: VsOut) -> @location(0) vec4f {
  let t = P.xy * P.z;
  var c = tap(in.uv) * 4.0;
  c = c + (tap(in.uv + vec2f(-t.x, 0.0)) + tap(in.uv + vec2f(t.x, 0.0)) + tap(in.uv + vec2f(0.0, -t.y)) + tap(in.uv + vec2f(0.0, t.y))) * 2.0;
  c = c + tap(in.uv - t) + tap(in.uv + t) + tap(in.uv + vec2f(-t.x, t.y)) + tap(in.uv + vec2f(t.x, -t.y));
  return vec4f(c / 16.0, 1.0);
}
`;

/** Temporal accumulation: blend the new frame into the history, the history first clamped to
 * the new frame's 3x3 neighbourhood range so that what moved can't ghost. No reprojection --
 * the caller drops the history weight while the camera moves. Averages away a ray march's
 * per-frame jitter. */
const RESOLVE_FS = /* wgsl */ `
@group(0) @binding(0) var cur: texture_2d<f32>;
@group(0) @binding(1) var hist: texture_2d<f32>;
@group(0) @binding(2) var<uniform> T: vec4f; // history weight
@fragment fn fs(in: VsOut) -> @location(0) vec4f {
  let p = vec2i(in.pos.xy);
  let size = vec2i(textureDimensions(cur)) - 1;
  let c = textureLoad(cur, p, 0).rgb;
  if (T.x <= 0.0) { return vec4f(c, 1.0); }
  // clamp in a compressed space so one hot pixel doesn't open the range for its neighbours
  var lo = vec3f(1e30);
  var hi = vec3f(-1e30);
  for (var y = -1; y <= 1; y = y + 1) {
    for (var x = -1; x <= 1; x = x + 1) {
      let n = textureLoad(cur, clamp(p + vec2i(x, y), vec2i(0), size), 0).rgb;
      let m = n / (1.0 + n);
      lo = min(lo, m);
      hi = max(hi, m);
    }
  }
  let h = textureLoad(hist, p, 0).rgb;
  var hm = clamp(h / (1.0 + h), lo, hi);
  let blended = mix(c / (1.0 + c), hm, T.x);
  return vec4f(blended / max(vec3f(1e-4), 1.0 - blended), 1.0);
}
`;

const COMPOSITE_FS = /* wgsl */ `
struct Post { exposure: f32, bloom: f32, vignette: f32, grain: f32, frame: f32, dither: f32, contrast: f32, saturation: f32, tone: vec4f }
@group(0) @binding(0) var hdr: texture_2d<f32>;
@group(0) @binding(1) var bloomTex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<uniform> P: Post;
@group(0) @binding(4) var<storage, read> meter: array<f32>; // [0] = metered exposure
fn agxContrast(x: vec3f) -> vec3f {
  let x2 = x * x; let x4 = x2 * x2;
  return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}
fn agx(c: vec3f) -> vec3f {
  let m = mat3x3f(0.842479062253094, 0.0423282422610123, 0.0423756549057051,
                  0.0784335999999992, 0.878468636469772, 0.0784336,
                  0.0792237451477643, 0.0791661274605434, 0.879142973793104);
  let minEv = -12.47393; let maxEv = 4.026069;
  var v = clamp(log2(max(m * c, vec3f(1e-10))), vec3f(minEv), vec3f(maxEv));
  v = agxContrast((v - minEv) / (maxEv - minEv));
  let inv = mat3x3f(1.19687900512017, -0.0528968517574562, -0.0529716355144438,
                    -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
                    -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
  return clamp(inv * v, vec3f(0.0), vec3f(1.0)); // display-encoded (~sRGB)
}
fn hash(p: vec2f) -> f32 { return fract(sin(dot(p, vec2f(12.9898, 78.233)) + P.frame * 0.618) * 43758.5453); }
@fragment fn fs(in: VsOut) -> @location(0) vec4f {
  var c = textureSampleLevel(hdr, samp, in.uv, 0.0).rgb;
  c = c + P.bloom * textureSampleLevel(bloomTex, samp, in.uv, 0.0).rgb;
  c = c * P.exposure * meter[0];
  let d = in.uv - 0.5;
  c = c * mix(1.0, 1.0 - dot(d, d) * 1.6, P.vignette);
  // a graduated darkening of the frame's lower part (tone.w: how much at the bottom edge), like an ND grad
  c = c * (1.0 - P.tone.w * smoothstep(0.45, 1.0, in.uv.y));
  var o = agx(c);
  // grade (display space): a power pivoting on white (deeper shadows and mids, white kept), then saturation
  o = pow(o, vec3f(P.contrast));
  let luma = dot(o, vec3f(0.2126, 0.7152, 0.0722));
  o = clamp(mix(vec3f(luma), o, P.saturation), vec3f(0.0), vec3f(1.0));
  // split tone: the shadows and mids times tone.rgb, fading out by the highlights (lamps, white water kept)
  o = o * mix(P.tone.rgb, vec3f(1.0), smoothstep(0.05, 0.7, luma));
  o = o + (hash(in.pos.xy) - 0.5) * (P.grain + P.dither / 255.0);
  return vec4f(o, 1.0);
}
`;

/**
 * Auto-exposure: a 64-bin histogram of log2 luminance over the HDR image (a strided sample of
 * its pixels), then one workgroup turns it into an exposure, adapted smoothly over time,
 * all on the GPU (composite reads it from a buffer -- no readback). The meter protects
 * highlights the way metering a fire has to: it takes the brighter of
 *   the median, placed at middle grey, and
 *   the 99.5th percentile, placed at `highlight` (a bit below where AgX goes white)
 * as the exposure-limiting value, so a small bright fire in a dark frame is exposed for the
 * fire, not the night around it.
 */
const HISTOGRAM_WGSL = /* wgsl */ `
@group(0) @binding(0) var hdr: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> bins: array<atomic<u32>, 64>;
const MIN_EV = -14.0;
const MAX_EV = 10.0;
var<workgroup> local: array<atomic<u32>, 64>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li < 64u) { atomicStore(&local[li], 0u); }
  workgroupBarrier();
  let size = textureDimensions(hdr);
  let p = gid.xy * 4u;
  if (all(p < size)) {
    let c = textureLoad(hdr, p, 0).rgb;
    let lum = dot(c, vec3f(0.2126, 0.7152, 0.0722));
    let ev = clamp((log2(max(lum, 1e-8)) - MIN_EV) / (MAX_EV - MIN_EV), 0.0, 0.9999);
    atomicAdd(&local[u32(ev * 64.0)], 1u);
  }
  workgroupBarrier();
  if (li < 64u) { atomicAdd(&bins[li], atomicLoad(&local[li])); }
}
`;

const METER_WGSL = /* wgsl */ `
struct Meter { dt: f32, speed: f32, highlight: f32, enabled: f32, minEv: f32, maxEv: f32, _a: f32, _b: f32 }
@group(0) @binding(0) var<storage, read_write> bins: array<u32, 64>;
@group(0) @binding(1) var<storage, read_write> meter: array<f32>;
@group(0) @binding(2) var<uniform> M: Meter;
const MIN_EV = -14.0;
const MAX_EV = 10.0;
fn percentile(total: u32, f: f32) -> f32 {
  let want = u32(f * f32(total));
  var acc = 0u;
  for (var i = 0u; i < 64u; i = i + 1u) {
    acc = acc + bins[i];
    if (acc > want) { return MIN_EV + (f32(i) + 0.5) / 64.0 * (MAX_EV - MIN_EV); }
  }
  return MAX_EV;
}
@compute @workgroup_size(1)
fn main() {
  var total = 0u;
  for (var i = 0u; i < 64u; i = i + 1u) { total = total + bins[i]; }
  if (M.enabled < 0.5 || total == 0u) {
    meter[0] = 1.0;
  } else {
    // exposure in EV that puts each statistic where it belongs; the smaller one wins
    let fromMedian = log2(0.18) - percentile(total, 0.5);
    let fromHighlight = log2(M.highlight) - percentile(total, 0.995);
    let goal = clamp(min(fromMedian, fromHighlight), M.minEv, M.maxEv);
    let current = log2(max(meter[0], 1e-8));
    var next = goal;
    if (meter[1] > 0.5) { next = mix(current, goal, 1.0 - exp(-M.dt * M.speed)); }
    meter[0] = exp2(next);
    meter[1] = 1.0;
  }
  for (var i = 0u; i < 64u; i = i + 1u) { bins[i] = 0u; }
}
`;

export interface PostParams {
  exposure: number;
  /** Meter the image and adapt (exposure then acts as compensation). Default false. */
  autoExposure?: boolean;
  /** Seconds since the last frame, for adaptation speed. */
  dt?: number;
  /** Where the meter puts the 99.5th-percentile luminance (default 3). */
  highlight?: number;
  bloom: number;
  /** History weight of the temporal accumulation, 0..1 (0 = off). Drop it while the camera moves. */
  temporal?: number;
  /** Bloom spread (upsample tent radius in texels). */
  bloomRadius?: number;
  bloomThreshold?: number;
  vignette?: number;
  grain?: number;
  /** Display-space contrast: a power on the tonemapped values, pivoting on white (above 1 deepens
   * the shadows and mids and keeps the highlights; 1, the default, leaves AgX's curve). */
  contrast?: number;
  /** Saturation after the tonemap (1, the default: unchanged; 0: grey). */
  saturation?: number;
  /** Split tone: the shadows and mids multiplied by this colour, fading to none by the highlights (e.g.
   * [0.92, 0.97, 1.05]: cold darks, the lamps and white water as they are). Default [1, 1, 1]. */
  shadowTint?: [number, number, number];
  /** A graduated darkening of the frame's lower part, before the tonemap: the bottom edge times
   * 1 - this, from just below the middle. Default 0. */
  foreground?: number;
}

const BLOOM_LEVELS = 6;

export class HdrPost {
  hdr!: GPUTexture;
  hdrView!: GPUTextureView;
  private resolved!: GPUTexture;
  private history!: GPUTexture;
  private resolveGroup: GPUBindGroup | null = null;
  private readonly resolve: GPURenderPipeline;
  private readonly temporalUniform: GPUBuffer;
  private mips: GPUTexture[] = [];
  private readonly sampler: GPUSampler;
  private readonly down: GPURenderPipeline;
  private readonly up: GPURenderPipeline;
  private readonly composite: GPURenderPipeline;
  private readonly uniforms: GPUBuffer[] = [];
  private readonly postUniform: GPUBuffer;
  private groups: { down: GPUBindGroup[]; up: GPUBindGroup[]; composite: GPUBindGroup } | null = null;
  private frame = 0;
  private readonly bins: GPUBuffer;
  private readonly meter: GPUBuffer;
  private readonly meterUniform: GPUBuffer;
  private readonly histogram: GPUComputePipeline;
  private readonly meterPipeline: GPUComputePipeline;
  private meterGroup: GPUBindGroup | null = null;
  private histogramGroup: GPUBindGroup | null = null;
  private historyValid = false;
  width = 0;
  height = 0;

  constructor(
    private readonly device: GPUDevice,
    readonly outputFormat: GPUTextureFormat,
  ) {
    this.sampler = device.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge" });
    const mod = (code: string, label: string) => device.createShaderModule({ code: FULLSCREEN_VS + code, label });
    const pipe = (code: string, label: string, format: GPUTextureFormat, blend?: GPUBlendState) => {
      const module = mod(code, label);
      return device.createRenderPipeline({
        label,
        layout: "auto",
        vertex: { module, entryPoint: "vs" },
        fragment: { module, entryPoint: "fs", targets: [{ format, blend }] },
        primitive: { topology: "triangle-list" },
      });
    };
    this.down = pipe(DOWN_FS, "bloom down", "rgba16float");
    this.up = pipe(UP_FS, "bloom up", "rgba16float", {
      color: { srcFactor: "one", dstFactor: "one", operation: "add" },
      alpha: { srcFactor: "one", dstFactor: "one", operation: "add" },
    });
    this.composite = pipe(COMPOSITE_FS, "tonemap", outputFormat);
    this.resolve = pipe(RESOLVE_FS, "temporal resolve", "rgba16float");
    this.temporalUniform = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    for (let i = 0; i < 2 * BLOOM_LEVELS; i++) {
      this.uniforms.push(device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
    }
    this.postUniform = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.bins = device.createBuffer({ size: 256, usage: GPUBufferUsage.STORAGE, label: "exposure histogram" });
    this.meter = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "exposure" });
    device.queue.writeBuffer(this.meter, 0, new Float32Array([1, 0, 0, 0]));
    this.meterUniform = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const cp = (code: string, label: string) => device.createComputePipeline({ label, layout: "auto", compute: { module: device.createShaderModule({ code, label }), entryPoint: "main" } });
    this.histogram = cp(HISTOGRAM_WGSL, "exposure histogram");
    this.meterPipeline = cp(METER_WGSL, "exposure meter");
    this.meterGroup = device.createBindGroup({
      layout: this.meterPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.bins } }, { binding: 1, resource: { buffer: this.meter } }, { binding: 2, resource: { buffer: this.meterUniform } }],
    });
  }

  /** Forget the adapted exposure (next metered frame jumps straight to its target). */
  resetExposure(): void {
    this.device.queue.writeBuffer(this.meter, 0, new Float32Array([1, 0, 0, 0]));
  }

  /** (Re)allocates the HDR target and bloom chain for a w x h render. */
  resize(width: number, height: number): void {
    if (width === this.width && height === this.height && this.hdr) return;
    this.historyValid = false;
    this.width = width;
    this.height = height;
    this.hdr?.destroy();
    for (const m of this.mips) m.destroy();
    const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC;
    // (the scene may also be written by a compute pass: the path tracer's denoiser)
    this.hdr = this.device.createTexture({ size: [width, height], format: "rgba16float", usage: usage | GPUTextureUsage.STORAGE_BINDING, label: "hdr" });
    this.hdrView = this.hdr.createView();
    this.resolved?.destroy();
    this.history?.destroy();
    this.resolved = this.device.createTexture({ size: [width, height], format: "rgba16float", usage, label: "hdr resolved" });
    this.history = this.device.createTexture({ size: [width, height], format: "rgba16float", usage: usage | GPUTextureUsage.COPY_DST, label: "hdr history" });
    const resolvedView = this.resolved.createView();
    this.mips = [];
    let w = width, h = height;
    for (let i = 0; i < BLOOM_LEVELS; i++) {
      w = Math.max(1, w >> 1);
      h = Math.max(1, h >> 1);
      this.mips.push(this.device.createTexture({ size: [w, h], format: "rgba16float", usage, label: `bloom ${i}` }));
    }
    const views = this.mips.map((m) => m.createView());
    const group = (p: GPURenderPipeline, entries: GPUBindingResource[]) =>
      this.device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: entries.map((resource, binding) => ({ binding, resource })) });
    const down: GPUBindGroup[] = [], up: GPUBindGroup[] = [];
    for (let i = 0; i < BLOOM_LEVELS; i++) {
      down.push(group(this.down, [i === 0 ? resolvedView : views[i - 1]!, this.sampler, { buffer: this.uniforms[i]! }]));
    }
    for (let i = BLOOM_LEVELS - 1; i > 0; i--) {
      up.push(group(this.up, [views[i]!, this.sampler, { buffer: this.uniforms[BLOOM_LEVELS + i]! }]));
    }
    this.groups = { down, up, composite: group(this.composite, [resolvedView, views[0]!, this.sampler, { buffer: this.postUniform }, { buffer: this.meter }]) };
    this.histogramGroup = this.device.createBindGroup({
      layout: this.histogram.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: resolvedView }, { binding: 1, resource: { buffer: this.bins } }],
    });
    this.resolveGroup = this.device.createBindGroup({
      layout: this.resolve.getBindGroupLayout(0),
      entries: [this.hdrView, this.history.createView(), { buffer: this.temporalUniform }].map((resource, binding) => ({ binding, resource })),
    });
  }

  /** Bloom + tonemap from hdr to `target` (any size; the HDR image is filtered up to it). */
  encode(encoder: GPUCommandEncoder, target: GPUTextureView, params: PostParams): void {
    if (!this.groups) throw new Error("HdrPost.resize() first");
    const q = this.device.queue;
    const radius = params.bloomRadius ?? 1;
    let w = this.width, h = this.height;
    for (let i = 0; i < BLOOM_LEVELS; i++) {
      q.writeBuffer(this.uniforms[i]!, 0, new Float32Array([1 / w, 1 / h, i === 0 ? 1 : 0, params.bloomThreshold ?? 0]));
      w = Math.max(1, w >> 1);
      h = Math.max(1, h >> 1);
      const ms = this.mips[i]!;
      if (i > 0) q.writeBuffer(this.uniforms[BLOOM_LEVELS + i]!, 0, new Float32Array([1 / ms.width, 1 / ms.height, radius, 0]));
    }
    q.writeBuffer(this.postUniform, 0, new Float32Array([params.exposure, params.bloom, params.vignette ?? 0.25, params.grain ?? 0.01, this.frame++ % 1000, 1, params.contrast ?? 1, params.saturation ?? 1, ...(params.shadowTint ?? [1, 1, 1]), params.foreground ?? 0]));
    q.writeBuffer(this.temporalUniform, 0, new Float32Array([this.historyValid ? (params.temporal ?? 0) : 0, 0, 0, 0]));
    {
      const pass = encoder.beginRenderPass({ colorAttachments: [{ view: this.resolved.createView(), loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 1] }] });
      pass.setPipeline(this.resolve);
      pass.setBindGroup(0, this.resolveGroup!);
      pass.draw(3);
      pass.end();
    }
    const auto = params.autoExposure ?? false;
    q.writeBuffer(this.meterUniform, 0, new Float32Array([params.dt ?? 1 / 60, 2.5, params.highlight ?? 3, auto ? 1 : 0, -6, 3, 0, 0]));
    {
      const pass = encoder.beginComputePass({ label: "exposure" });
      if (auto) {
        pass.setPipeline(this.histogram);
        pass.setBindGroup(0, this.histogramGroup!);
        pass.dispatchWorkgroups(Math.ceil(this.width / 64), Math.ceil(this.height / 64));
      }
      pass.setPipeline(this.meterPipeline);
      pass.setBindGroup(0, this.meterGroup!);
      pass.dispatchWorkgroups(1);
      pass.end();
    }
    const blit = (view: GPUTextureView, pipeline: GPURenderPipeline, bind: GPUBindGroup, load: GPULoadOp) => {
      const pass = encoder.beginRenderPass({ colorAttachments: [{ view, loadOp: load, storeOp: "store", clearValue: [0, 0, 0, 1] }] });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bind);
      pass.draw(3);
      pass.end();
    };
    if (params.bloom > 0) {
      for (let i = 0; i < BLOOM_LEVELS; i++) blit(this.mips[i]!.createView(), this.down, this.groups.down[i]!, "clear");
      for (let n = 0; n < BLOOM_LEVELS - 1; n++) {
        const dst = BLOOM_LEVELS - 2 - n;
        blit(this.mips[dst]!.createView(), this.up, this.groups.up[n]!, "load");
      }
    }
    blit(target, this.composite, this.groups.composite, "clear");
    encoder.copyTextureToTexture({ texture: this.resolved }, { texture: this.history }, [this.width, this.height]);
    this.historyValid = true;
  }

  destroy(): void {
    this.hdr?.destroy();
    this.resolved?.destroy();
    this.history?.destroy();
    this.temporalUniform.destroy();
    for (const m of this.mips) m.destroy();
    for (const u of this.uniforms) u.destroy();
    this.postUniform.destroy();
    for (const b of [this.bins, this.meter, this.meterUniform]) b.destroy();
  }
}

export { FULLSCREEN_VS };
