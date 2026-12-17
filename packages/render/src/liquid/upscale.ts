/**
 * Render-resolution scaling: the renderer draws into an offscreen target at a fraction of the
 * canvas's size and this pass draws it onto the canvas. The raymarch is fill-rate bound (every
 * pixel marches the field through up to five interfaces), so 75% scale is ~0.56x its cost --
 * the lever that matters on phones, whose GPUs have a fraction of a desktop's fill rate.
 *
 * The upscale is a Catmull-Rom bicubic filter in 9 bilinear taps (the separable weights folded
 * into bilinear fetches; Sigg & Hadwiger 2005, the form TheRealMJP published): sharper than
 * bilinear, no ringing worth clamping at these ratios, and cheap at the output size.
 */
const UPSCALE_WGSL = /* wgsl */ `
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var srcSampler: sampler;

struct VsOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn vertexMain(@builtin(vertex_index) i: u32) -> VsOut {
  let xy = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var out: VsOut;
  out.pos = vec4f(xy * 2.0 - 1.0, 0.0, 1.0);
  out.uv = vec2f(xy.x, 1.0 - xy.y);
  return out;
}

@fragment
fn fragmentMain(in: VsOut) -> @location(0) vec4f {
  let size = vec2f(textureDimensions(src));
  let p = in.uv * size;
  let center = floor(p - 0.5) + 0.5;
  let f = p - center;
  // Catmull-Rom weights for the four texels along each axis.
  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  let w3 = f * f * (-0.5 + 0.5 * f);
  // The middle two folded into one bilinear fetch.
  let w12 = w1 + w2;
  let o12 = w2 / w12;
  let t0 = (center - 1.0) / size;
  let t3 = (center + 2.0) / size;
  let t12 = (center + o12) / size;
  var c = vec4f(0.0);
  c += textureSampleLevel(src, srcSampler, vec2f(t0.x, t0.y), 0.0) * w0.x * w0.y;
  c += textureSampleLevel(src, srcSampler, vec2f(t12.x, t0.y), 0.0) * w12.x * w0.y;
  c += textureSampleLevel(src, srcSampler, vec2f(t3.x, t0.y), 0.0) * w3.x * w0.y;
  c += textureSampleLevel(src, srcSampler, vec2f(t0.x, t12.y), 0.0) * w0.x * w12.y;
  c += textureSampleLevel(src, srcSampler, vec2f(t12.x, t12.y), 0.0) * w12.x * w12.y;
  c += textureSampleLevel(src, srcSampler, vec2f(t3.x, t12.y), 0.0) * w3.x * w12.y;
  c += textureSampleLevel(src, srcSampler, vec2f(t0.x, t3.y), 0.0) * w0.x * w3.y;
  c += textureSampleLevel(src, srcSampler, vec2f(t12.x, t3.y), 0.0) * w12.x * w3.y;
  c += textureSampleLevel(src, srcSampler, vec2f(t3.x, t3.y), 0.0) * w3.x * w3.y;
  return vec4f(clamp(c.rgb, vec3f(0.0), vec3f(1.0)), 1.0);
}
`;

/** Keeps an offscreen color target at `scale` of the output's size and draws it onto the
 * output with the bicubic filter above. */
export class Upscaler {
  private target: GPUTexture | null = null;
  private bindGroup: GPUBindGroup | null = null;
  private pipeline: GPURenderPipeline | null = null;
  private readonly sampler: GPUSampler;
  readonly ready: Promise<void>;

  constructor(
    private readonly device: GPUDevice,
    private readonly format: GPUTextureFormat,
  ) {
    this.sampler = device.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge" });
    const module = device.createShaderModule({ label: "upscale", code: UPSCALE_WGSL });
    this.ready = device
      .createRenderPipelineAsync({
        label: "upscale",
        layout: "auto",
        vertex: { module, entryPoint: "vertexMain" },
        fragment: { module, entryPoint: "fragmentMain", targets: [{ format }] },
        primitive: { topology: "triangle-list" },
      })
      .then((pipeline) => {
        this.pipeline = pipeline;
      });
  }

  /** The offscreen target for an output of `width` x `height` at `scale` (made on a size
   * change). */
  targetFor(width: number, height: number, scale: number): GPUTexture {
    const w = Math.max(1, Math.round(width * scale));
    const h = Math.max(1, Math.round(height * scale));
    if (!this.target || this.target.width !== w || this.target.height !== h) {
      this.target?.destroy();
      this.target = this.device.createTexture({
        label: "scaled color",
        size: [w, h],
        format: this.format,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      this.bindGroup = null;
    }
    return this.target;
  }

  /** Draws the current target onto `output`. False (nothing drawn) while still compiling. */
  encode(encoder: GPUCommandEncoder, output: GPUTexture): boolean {
    if (!this.pipeline || !this.target) return false;
    this.bindGroup ??= this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this.target.createView() },
        { binding: 1, resource: this.sampler },
      ],
    });
    const pass = encoder.beginRenderPass({
      label: "upscale",
      colorAttachments: [{ view: output.createView(), loadOp: "clear", clearValue: { r: 0, g: 0, b: 0, a: 1 }, storeOp: "store" }],
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.draw(3);
    pass.end();
    return true;
  }

  destroy(): void {
    this.target?.destroy();
  }
}
