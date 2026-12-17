import type { CanvasTarget, OrbitCamera } from "webgpu-compute-kit";
import { STRIDE } from "./protocol.js";

// Beads as instanced stadium prisms straight from the program; one viewport per part, one camera.
const WGSL = /* wgsl */ `
struct U { vp: mat4x4f, origin: vec4f, a: vec4f, b: vec4f, box: vec4f };  // a: time, deform, colour mode, view; b: colour min, max, total time, -
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage> s: array<f32>;
struct O { @builtin(position) p: vec4f, @location(0) n: vec3f, @location(1) c: vec3f };
const PI = 3.14159265;
fn ramp(t: f32) -> vec3f { // dark brown -> gold -> cream, the site's hues
  let x = clamp(t, 0.0, 1.0);
  return select(mix(vec3f(0.77,0.58,0.16), vec3f(0.98,0.95,0.86), x*2.0-1.0), mix(vec3f(0.20,0.09,0.12), vec3f(0.77,0.58,0.16), x*2.0), x < 0.5);
}
fn hue(t: f32) -> vec3f { return 0.58 + 0.34*cos(2.0*PI*(vec3f(t) + vec3f(0.08,0.40,0.72))); }
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> O {
  var o: O;
  let k = ii * ${STRIDE}u;
  var p0 = vec3f(s[k],s[k+1u],s[k+2u]); var p1 = vec3f(s[k+3u],s[k+4u],s[k+5u]);
  var w = s[k+6u]; var h = s[k+7u]; let t0 = s[k+8u]; let t1 = s[k+9u];
  let f = clamp((u.a.x - t0) / max(t1 - t0, 1e-9), 0.0, 1.0);
  if (u.a.x < t0) { o.p = vec4f(0.0,0.0,2.0,1.0); return o; }
  if (u.a.w == 1.0) { w = 0.00009; h = 0.00009; }
  let d0 = vec3f(s[k+14u],s[k+15u],s[k+16u]); let d1 = vec3f(s[k+17u],s[k+18u],s[k+19u]);
  p1 = mix(p0, p1, f);
  let t = normalize(vec3f((p1 - p0).xy, 0.0) + vec3f(1e-12,0.0,0.0)); let side = vec3f(-t.y, t.x, 0.0);
  let tri = vi / 3u; let c = vi % 3u;
  var end = 0.0; var ang: u32;
  if (tri < 16u) { let q = tri / 2u; let flip = tri % 2u; let e = array<vec2u,6>(vec2u(0,0),vec2u(0,1),vec2u(1,0),vec2u(1,0),vec2u(0,1),vec2u(1,1))[flip*3u+c]; end = f32(e.y); ang = q + e.x; }
  else { let q = tri - 16u; end = f32(q / 8u); ang = select(8u + 0u, (q % 8u) + c - 1u, c > 0u); }
  let th = (f32(ang) + 0.5) * PI / 4.0; let cs = vec2f(cos(th), sin(th));
  let core = max(0.0, (w - h) * 0.5);
  var off = vec2f(sign(cs.x)*core + cs.x*h*0.541, cs.y*h*0.541); var nn = cs;
  if (u.a.w == 2.0) { off = sign(cs)*vec2f(w,h)*0.5; nn = select(vec2f(0.0,sign(cs.y)), vec2f(sign(cs.x),0.0), abs(cs.x) > abs(cs.y)); }
  if (tri >= 16u && c == 0u) { off = vec2f(0.0); }
  var pos = mix(p0, p1, end) + side*off.x + vec3f(0.0,0.0,off.y) + u.a.y*mix(d0, d1, end*f);
  o.n = select(side*nn.x + vec3f(0.0,0.0,nn.y), t*(end*2.0-1.0), tri >= 16u);
  pos -= u.origin.xyz;
  o.p = u.vp * vec4f(pos.x, pos.z, -pos.y, 1.0);
  o.n = vec3f(o.n.x, o.n.z, -o.n.y);
  let mode = u.a.z; var v = 0.0;
  if (mode == 0.0) { v = t0 / u.b.z; o.c = ramp(0.15 + 0.85*v); }
  else if (mode == 1.0) { o.c = hue(s[k+10u] / PI); }
  else if (mode == 2.0) { o.c = hue(s[k+11u] * 0.29); }
  else { if (mode == 3.0) { v = s[k+12u]; } else if (mode == 4.0) { v = s[k+13u]; } else { v = length(mix(d0,d1,end)); }
    o.c = ramp((v - u.b.x) / max(u.b.y - u.b.x, 1e-30)); }
  if (u.a.w == 2.0) { o.c = vec3f(0.55,0.5,0.42); }
  return o;
}
@fragment fn fs(i: O) -> @location(0) vec4f {
  let n = normalize(i.n); let l = 0.45 + 0.4*max(0.0, dot(n, normalize(vec3f(0.4,0.9,0.5)))) + 0.15*max(0.0, dot(n, normalize(vec3f(-0.7,0.1,-0.4))));
  return vec4f(i.c * l * 1.15, 1.0);
}`;
export const COLOURS = ["order", "angle", "feature", "stress", "weld", "disp"] as const;

export interface View { buf: GPUBuffer; n: number; design: GPUBuffer; box: number[]; duration: number; range: [number, number] }
export class BeadRenderer {
  private pipe: GPURenderPipeline; private depth: GPUTexture | null = null; private uni: GPUBuffer[] = [];
  constructor(private device: GPUDevice, private target: CanvasTarget) {
    const module = device.createShaderModule({ code: WGSL });
    this.pipe = device.createRenderPipeline({ layout: "auto", vertex: { module, entryPoint: "vs" }, fragment: { module, entryPoint: "fs", targets: [{ format: target.format }] }, primitive: { topology: "triangle-list" }, depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" }, multisample: { count: 4 } });
  }
  private color: GPUTexture | null = null;
  upload(seg: Float32Array, old?: GPUBuffer): GPUBuffer {
    old?.destroy();
    const b = this.device.createBuffer({ size: Math.max(64, seg.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(b, 0, seg as Float32Array<ArrayBuffer>); return b;
  }
  draw(views: View[], cols: number, rows: number, cam: OrbitCamera, o: { time: number; deform: number; colour: number; view: "printed" | "program" | "design" }) {
    const { canvas } = this.target;
    this.target.resize();
    if (!this.depth || this.depth.width !== canvas.width || this.depth.height !== canvas.height) {
      this.depth?.destroy(); this.color?.destroy();
      const size = [canvas.width, canvas.height], usage = GPUTextureUsage.RENDER_ATTACHMENT;
      this.depth = this.device.createTexture({ size, format: "depth24plus", usage, sampleCount: 4 }); this.color = this.device.createTexture({ size, format: this.target.format, usage, sampleCount: 4 });
    }
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginRenderPass({ colorAttachments: [{ view: this.color!.createView(), resolveTarget: this.target.context.getCurrentTexture().createView(), clearValue: [0.055, 0.035, 0.02, 1], loadOp: "clear", storeOp: "discard" }], depthStencilAttachment: { view: this.depth.createView(), depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "discard" } });
    pass.setPipeline(this.pipe);
    const W = Math.floor(canvas.width / cols), H = Math.floor(canvas.height / rows);
    views.forEach((v, i) => {
      const u = (this.uni[i] ??= this.device.createBuffer({ size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
      const d = new Float32Array(36), b = v.box;
      d.set(cam.viewProj(W / H) as ArrayLike<number>); d.set([(b[0]! + b[3]!) / 2, (b[1]! + b[4]!) / 2, (b[2]! + b[5]!) / 2, 0], 16);
      d.set([o.view === "design" ? 1e30 : o.time * v.duration, o.deform, o.colour, o.view === "program" ? 1 : o.view === "design" ? 2 : 0], 20); d.set([v.range[0], v.range[1], v.duration, 0], 24);
      this.device.queue.writeBuffer(u, 0, d);
      const x = (i % cols) * W, y = Math.floor(i / cols) * H;
      pass.setViewport(x, y, W, H, 0, 1); pass.setScissorRect(x, y, W, H);
      pass.setBindGroup(0, this.device.createBindGroup({ layout: this.pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: o.view === "design" ? v.design : v.buf } }] }));
      pass.draw(96, o.view === "design" ? 1 : v.n);
    });
    pass.end(); this.device.queue.submit([enc.finish()]);
  }
}
