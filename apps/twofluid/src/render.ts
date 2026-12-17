import type { TwoFluidSolver } from "../../../packages/physics/src/twofluid/index.js";

/**
 * Draws the two-fluid state: particles as shaded sphere impostors (resolved water blue,
 * dispersed spray -- phi at the particle below phi_UR -- white), an optional slice of the
 * air speed through the middle of the box (z), the floor, and the domain's edges.
 */
const UNIFORM_BYTES = 256;

const COMMON = `
struct U {
  viewProj: mat4x4f,
  right: vec4f,      // camera right (xyz), particle radius (w)
  up: vec4f,         // camera up (xyz), phiUR (w)
  light: vec4f,      // direction to the light (xyz), slice opacity (w)
  ext: vec4f,        // domain extent (xyz), h (w)
  dims: vec4u,       // nx, ny, nz, offV
  slice: vec4f,      // z of the air slice, speed for full colour, offW (bits), 0
};
@group(0) @binding(0) var<uniform> u: U;
`;

const PARTICLES = `${COMMON}
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
  @location(1) color: vec3f,
};
@vertex
fn vs(@builtin(vertex_index) vi: u32, @location(0) p: vec4f, @location(1) v: vec4f) -> VOut {
  var o: VOut;
  if (p.w == 0.0) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
  let corners = array<vec2f, 6>(vec2f(-1, -1), vec2f(1, -1), vec2f(1, 1), vec2f(-1, -1), vec2f(1, 1), vec2f(-1, 1));
  let c = corners[vi];
  let spray = v.w >= 0.0 && v.w < u.up.w;
  let r = u.right.w * select(1.0, 0.6, spray);
  let world = p.xyz + (u.right.xyz * c.x + u.up.xyz * c.y) * r;
  o.pos = u.viewProj * vec4f(world, 1.0);
  o.uv = c;
  let speed = length(v.xyz);
  let deep = vec3f(0.10, 0.36, 0.78);
  let fast = vec3f(0.35, 0.70, 1.00);
  let water = mix(deep, fast, clamp(speed / 8.0, 0.0, 1.0));
  o.color = select(water, vec3f(0.95, 0.97, 1.0), spray);
  return o;
}
@fragment
fn fs(i: VOut) -> @location(0) vec4f {
  let d2 = dot(i.uv, i.uv);
  if (d2 > 1.0) { discard; }
  let n = vec3f(i.uv.x, i.uv.y, sqrt(1.0 - d2));
  let l = normalize(vec3f(0.4, 0.8, 0.45));
  let diff = 0.35 + 0.65 * max(dot(n, l), 0.0);
  let spec = pow(max(dot(n, normalize(l + vec3f(0, 0, 1))), 0.0), 40.0) * 0.35;
  return vec4f(i.color * diff + spec, 1.0);
}`;

const SLICE = `${COMMON}
@group(0) @binding(1) var<storage, read> ua: array<f32>;
struct VOut { @builtin(position) pos: vec4f, @location(0) xy: vec2f };
@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VOut {
  let corners = array<vec2f, 6>(vec2f(0, 0), vec2f(1, 0), vec2f(1, 1), vec2f(0, 0), vec2f(1, 1), vec2f(0, 1));
  let c = corners[vi];
  var o: VOut;
  o.pos = u.viewProj * vec4f(c.x * u.ext.x, c.y * u.ext.y, u.slice.x, 1.0);
  o.xy = c;
  return o;
}
fn fidx(a: u32, i: vec3u) -> u32 {
  var d = u.dims.xyz;
  d[a] = d[a] + 1u;
  var off = 0u;
  if (a == 1u) { off = u.dims.w; } else if (a == 2u) { off = bitcast<u32>(u.slice.z); }
  return off + i.x + d.x * (i.y + d.y * i.z);
}
fn ramp(t: f32) -> vec3f {
  let a = vec3f(0.05, 0.05, 0.25);
  let b = vec3f(0.65, 0.15, 0.55);
  let c = vec3f(1.0, 0.65, 0.15);
  let d = vec3f(1.0, 0.9, 0.2);
  if (t < 0.33) { return mix(a, b, t / 0.33); }
  if (t < 0.66) { return mix(b, c, (t - 0.33) / 0.33); }
  return mix(c, d, (t - 0.66) / 0.34);
}
@fragment
fn fs(i: VOut) -> @location(0) vec4f {
  let n = u.dims.xyz;
  let c = min(vec3u(vec3f(i.xy.x * f32(n.x), i.xy.y * f32(n.y), u.slice.x / u.ext.w)), n - vec3u(1));
  let vx = 0.5 * (ua[fidx(0u, c)] + ua[fidx(0u, c + vec3u(1, 0, 0))]);
  let vy = 0.5 * (ua[fidx(1u, c)] + ua[fidx(1u, c + vec3u(0, 1, 0))]);
  let vz = 0.5 * (ua[fidx(2u, c)] + ua[fidx(2u, c + vec3u(0, 0, 1))]);
  let t = clamp(length(vec3f(vx, vy, vz)) / u.slice.y, 0.0, 1.0);
  return vec4f(ramp(t), u.light.w * (0.25 + 0.75 * sqrt(t)));
}`;

const LINES = `${COMMON}
@vertex
fn vs(@location(0) p: vec3f) -> @builtin(position) vec4f { return u.viewProj * vec4f(p * u.ext.xyz, 1.0); }
@fragment
fn fs() -> @location(0) vec4f { return vec4f(0.45, 0.5, 0.6, 1.0); }`;

const FLOOR = `${COMMON}
struct VOut { @builtin(position) pos: vec4f, @location(0) xz: vec2f };
@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VOut {
  let corners = array<vec2f, 6>(vec2f(0, 0), vec2f(1, 0), vec2f(1, 1), vec2f(0, 0), vec2f(1, 1), vec2f(0, 1));
  let c = corners[vi];
  var o: VOut;
  o.pos = u.viewProj * vec4f(c.x * u.ext.x, 0.0, c.y * u.ext.z, 1.0);
  o.xz = c * u.ext.xz;
  return o;
}
@fragment
fn fs(i: VOut) -> @location(0) vec4f {
  let g = fract(i.xz / 0.1);
  let line = select(0.0, 1.0, min(g.x, g.y) < 0.03);
  return vec4f(vec3f(0.11, 0.12, 0.14) + line * 0.05, 1.0);
}`;

export interface View {
  viewProj: Float32Array;
  right: [number, number, number];
  up: [number, number, number];
}

export class Renderer {
  private readonly uniform: GPUBuffer;
  private readonly particles: GPURenderPipeline;
  private readonly slice: GPURenderPipeline;
  private readonly lines: GPURenderPipeline;
  private readonly floor: GPURenderPipeline;
  private readonly boxLines: GPUBuffer;
  private bgParticles!: GPUBindGroup;
  private bgSlice!: GPUBindGroup;
  private depth: GPUTexture | null = null;
  private readonly layoutU: GPUBindGroupLayout;
  private readonly layoutS: GPUBindGroupLayout;
  private sim!: TwoFluidSolver;
  showAir = true;
  airScale = 8;

  constructor(
    readonly device: GPUDevice,
    readonly format: GPUTextureFormat,
  ) {
    this.uniform = device.createBuffer({ size: UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const depthStencil: GPUDepthStencilState = { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" };
    const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    this.layoutU = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: VF, buffer: { type: "uniform" } }] });
    this.layoutS = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: VF, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
      ],
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.layoutU] });
    const layoutSlice = device.createPipelineLayout({ bindGroupLayouts: [this.layoutS] });
    const mod = (code: string) => device.createShaderModule({ code });
    const pm = mod(PARTICLES);
    this.particles = device.createRenderPipeline({
      layout,
      vertex: {
        module: pm,
        entryPoint: "vs",
        buffers: [
          { arrayStride: 16, stepMode: "instance", attributes: [{ shaderLocation: 0, offset: 0, format: "float32x4" }] },
          { arrayStride: 16, stepMode: "instance", attributes: [{ shaderLocation: 1, offset: 0, format: "float32x4" }] },
        ],
      },
      fragment: { module: pm, entryPoint: "fs", targets: [{ format }] },
      primitive: { topology: "triangle-list" },
      depthStencil,
    });
    const sm = mod(SLICE);
    this.slice = device.createRenderPipeline({
      layout: layoutSlice,
      vertex: { module: sm, entryPoint: "vs" },
      fragment: {
        module: sm,
        entryPoint: "fs",
        targets: [{ format, blend: { color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha" }, alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha" } } }],
      },
      primitive: { topology: "triangle-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less" },
    });
    const lm = mod(LINES);
    this.lines = device.createRenderPipeline({
      layout,
      vertex: { module: lm, entryPoint: "vs", buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] }] },
      fragment: { module: lm, entryPoint: "fs", targets: [{ format }] },
      primitive: { topology: "line-list" },
      depthStencil,
    });
    const fm = mod(FLOOR);
    this.floor = device.createRenderPipeline({
      layout,
      vertex: { module: fm, entryPoint: "vs" },
      fragment: { module: fm, entryPoint: "fs", targets: [{ format }] },
      primitive: { topology: "triangle-list" },
      depthStencil,
    });
    const e: number[] = [];
    const corner = (i: number) => [i & 1, (i >> 1) & 1, (i >> 2) & 1];
    for (let i = 0; i < 8; i++)
      for (let b = 0; b < 3; b++) {
        const j = i | (1 << b);
        if (j !== i) e.push(...corner(i), ...corner(j));
      }
    this.boxLines = device.createBuffer({ size: e.length * 4, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.boxLines, 0, new Float32Array(e));
  }

  attach(sim: TwoFluidSolver): void {
    this.sim = sim;
    this.bgParticles = this.device.createBindGroup({ layout: this.layoutU, entries: [{ binding: 0, resource: { buffer: this.uniform } }] });
    this.bgSlice = this.device.createBindGroup({
      layout: this.layoutS,
      entries: [
        { binding: 0, resource: { buffer: this.uniform } },
        { binding: 1, resource: { buffer: sim.ua } },
      ],
    });
  }

  draw(target: GPUTextureView, width: number, height: number, view: View): void {
    const { device, sim } = this;
    if (!this.depth || this.depth.width !== width || this.depth.height !== height) {
      this.depth?.destroy();
      this.depth = device.createTexture({ size: [width, height], format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
    }
    const [nx, ny, nz] = sim.dims;
    const ext = [nx * sim.h, ny * sim.h, nz * sim.h];
    const buf = new ArrayBuffer(UNIFORM_BYTES);
    const f = new Float32Array(buf);
    const u = new Uint32Array(buf);
    f.set(view.viewProj, 0);
    f.set([...view.right, 0.55 * (sim.h / 2)], 16);
    f.set([...view.up, sim.params.phiUR], 20);
    f.set([0.4, 0.8, 0.45, 0.6], 24);
    f.set([ext[0]!, ext[1]!, ext[2]!, sim.h], 28);
    u.set([nx, ny, nz, (nx + 1) * ny * nz], 32);
    f.set([(Math.floor(nz / 2) + 0.5) * sim.h, this.airScale, 0, 0], 36);
    u[38] = (nx + 1) * ny * nz + nx * (ny + 1) * nz;
    device.queue.writeBuffer(this.uniform, 0, buf);
    const enc = device.createCommandEncoder({ label: "render" });
    const pass = enc.beginRenderPass({
      colorAttachments: [{ view: target, clearValue: { r: 0.03, g: 0.035, b: 0.05, a: 1 }, loadOp: "clear", storeOp: "store" }],
      depthStencilAttachment: { view: this.depth.createView(), depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store" },
    });
    pass.setBindGroup(0, this.bgParticles);
    pass.setPipeline(this.floor);
    pass.draw(6);
    pass.setPipeline(this.lines);
    pass.setVertexBuffer(0, this.boxLines);
    pass.draw(24);
    pass.setPipeline(this.particles);
    pass.setVertexBuffer(0, sim.positions);
    pass.setVertexBuffer(1, sim.velocities);
    pass.draw(6, sim.numParticles);
    if (this.showAir) {
      pass.setPipeline(this.slice);
      pass.setBindGroup(0, this.bgSlice);
      pass.draw(6);
    }
    pass.end();
    device.queue.submit([enc.finish()]);
  }
}
