import type { CanvasTarget, OrbitCamera } from "webgpu-compute-kit";
import { MATF, type GpuFracture } from "@stonelab/physics/solid/gpuFracture";
import { SEG } from "./protocol.js";

// Each bead piece rides on its own element, so a crack opens in the picture where it opens in the model.
// A compute pass places the pieces; a piece whose element has lost a plane entirely is not drawn.
const PLACE = /* wgsl */ `
struct U { g: vec3f, n: u32 };
@group(0) @binding(0) var<uniform> p: U;
@group(0) @binding(1) var<storage> u: array<vec4f>;
@group(0) @binding(2) var<storage> conn: array<u32>;
@group(0) @binding(3) var<storage> st: array<vec4f>;
@group(0) @binding(4) var<storage> ep: array<vec4f>;
@group(0) @binding(5) var<storage> mt: array<f32>;
@group(0) @binding(6) var<storage> seg: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> o: array<vec4f>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= p.n) { return; }
  let e = u32(seg[4u*i+3u].w); var c = vec3f(); var H = mat3x3f();
  for (var a = 0u; a < 8u; a++) { let w = u[conn[8u*e+a]].xyz; let sg = vec3f(f32(a&1u), f32((a>>1u)&1u), f32(a>>2u))*2.0-1.0; c += w*0.125; let gr = sg*p.g; H[0] += w*gr.x; H[1] += w*gr.y; H[2] += w*gr.z; }
  let k = ${MATF}u*u32(ep[e].w); let rf = vec3f(mt[k+15u], mt[k+16u], mt[k+17u]); let s = st[e];
  let d = clamp(rf/(rf-1.0)*(1.0-1.0/max(s.xyz, vec3f(1.0))), vec3f(0.0), vec3f(1.0)); let m = max(d.x, max(d.y, d.z));
  var kind = 0.0; if (m <= 0.35) { kind = select(select(0.3, 0.2, s.y >= s.x && s.y >= s.z), 0.1, s.x >= s.y && s.x >= s.z); } else { kind = select(select(3.0, 2.0, d.y >= m), 1.0, d.x >= m); }
  if (s.w < 0.0 || m > 0.97) { kind = -1.0; }
  o[2u*i] = vec4f(c + H*seg[4u*i+2u].xyz, max(s.x, max(s.y, s.z))); o[2u*i+1u] = vec4f(c + H*seg[4u*i+3u].xyz, kind);
}`;
const DRAW = /* wgsl */ `
struct U { vp: mat4x4f, a: vec4f, cut: vec4f, size: vec4f, ax: vec4u }; // a: exaggeration, colour mode, flip, draw broken too; cut: normal, offset; ax: print axis of part x y z
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage> seg: array<vec4f>;
@group(0) @binding(2) var<storage> d: array<vec4f>;
struct O { @builtin(position) p: vec4f, @location(0) n: vec3f, @location(1) c: vec3f, @location(2) r: vec3f };
fn part(x: vec3f) -> vec3f { return vec3f(x[u.ax.x], x[u.ax.y], x[u.ax.z]); }
fn ramp(t: f32) -> vec3f { let x = clamp(t,0.0,1.0); return select(mix(vec3f(0.62,0.47,0.20), vec3f(0.98,0.93,0.78), x*2.0-1.0), mix(vec3f(0.30,0.32,0.37), vec3f(0.62,0.47,0.20), x*2.0), x < 0.5); }
fn hue(t: f32) -> vec3f { return 0.56 + 0.32*cos(6.2831853*(vec3f(t) + vec3f(0.08,0.40,0.72))); }
fn ring(k: u32, w: f32, h: f32) -> vec2f { let q = k % 6u; let m = w*0.5 - h*0.25; switch q { case 0u: { return vec2f(w*0.5, 0.0); } case 1u: { return vec2f(m, h*0.5); } case 2u: { return vec2f(-m, h*0.5); } case 3u: { return vec2f(-w*0.5, 0.0); } case 4u: { return vec2f(-m, -h*0.5); } default: { return vec2f(m, -h*0.5); } } }
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) i: u32) -> O {
  var o: O; let kind = d[2u*i+1u].w;
  if (kind < 0.0 && u.a.w == 0.0) { o.p = vec4f(0.0,0.0,2.0,1.0); return o; }
  let A = seg[4u*i]; let B = seg[4u*i+1u]; let w = A.w; let h = B.w; let dir = normalize(vec3f(B.xy-A.xy, 0.0) + vec3f(1e-9,0.0,0.0)); let side = vec3f(-dir.y, dir.x, 0.0);
  let tri = vi / 3u; let c = vi % 3u; var end: f32; var off: vec2f; var n: vec3f;
  if (tri < 12u) { let k = tri/2u; let e = array<vec2u,6>(vec2u(0,0),vec2u(1,0),vec2u(0,1),vec2u(0,1),vec2u(1,0),vec2u(1,1))[(tri%2u)*3u+c]; end = f32(e.y); off = ring(k+e.x, w, h); let r = normalize(vec2f(off.x - clamp(off.x, -(w-h)*0.5, (w-h)*0.5), off.y)); n = side*r.x + vec3f(0.0,0.0,r.y); }
  else { let q = tri - 12u; end = f32(q/4u); let f = q%4u; var k = array<u32,3>(0u, f+1u, f+2u)[c]; off = ring(k, w, h); n = dir*(end*2.0-1.0); if ((end > 0.5)) { } }
  let ref0 = mix(A.xyz, B.xyz, end) + side*off.x + vec3f(0.0,0.0,off.y);
  let cur = ref0 + u.a.x*mix(d[2u*i].xyz, d[2u*i+1u].xyz, end);
  let P = part(cur) - vec3f(u.size.xyz); o.r = part(ref0);
  o.p = u.vp*vec4f(P.x, P.z, -P.y, 1.0); let N = part(n); o.n = vec3f(N.x, N.z, -N.y);
  let load = d[2u*i].w; let mode = u.a.y;
  if (mode == 0.0) { o.c = ramp(load); if (kind >= 1.0) { o.c = vec3f(0.96,0.26,0.20); } }
  else if (mode == 1.0) { o.c = vec3f(0.42,0.41,0.39); if (kind == 1.0) { o.c = vec3f(0.98,0.93,0.78); } else if (kind == 2.0) { o.c = vec3f(0.85,0.35,0.15); } else if (kind == 3.0) { o.c = vec3f(0.22,0.53,0.90); } }
  else if (mode == 3.0) { // the bond working hardest: across the bead, between beads, between layers
    let q = select(u32(round(kind*10.0)), u32(kind), kind >= 1.0); o.c = vec3f(0.98,0.93,0.78); if (q == 2u) { o.c = vec3f(0.85,0.35,0.15); } else if (q == 3u) { o.c = vec3f(0.22,0.53,0.90); }
    o.c = mix(vec3f(0.24,0.25,0.27), o.c, select(smoothstep(0.1, 0.9, load), 1.0, kind >= 1.0));
  }
  else { o.c = hue(seg[4u*i+2u].w/3.14159265); }
  return o;
}
@fragment fn fs(i: O, @builtin(front_facing) front: bool) -> @location(0) vec4f {
  if (dot(u.cut.xyz, i.r) > u.cut.w) { discard; }
  var n = normalize(i.n); if (front == (u.a.z > 0.0)) { return vec4f(i.c*0.62, 1.0); } // inside of a bead: the cut face
  let l = 0.42 + 0.42*max(0.0, dot(n, normalize(vec3f(0.35,0.8,0.6)))) + 0.16*max(0.0, dot(n, normalize(vec3f(-0.7,0.1,0.3))));
  return vec4f(i.c*l*1.15, 1.0);
}`;
export interface Shown { sim: GpuFracture; seg: GPUBuffer; n: number; placed: GPUBuffer; place: GPUBindGroup; draw: GPUBindGroup; uni: GPUBuffer; puni: GPUBuffer; axes: readonly number[] }
export class BreakRenderer {
  private placeP: GPUComputePipeline; private drawP: GPURenderPipeline; private depth: GPUTexture | null = null; private color: GPUTexture | null = null;
  constructor(private device: GPUDevice, private target: CanvasTarget) {
    const pm = device.createShaderModule({ code: PLACE }), dm = device.createShaderModule({ code: DRAW });
    this.placeP = device.createComputePipeline({ layout: "auto", compute: { module: pm, entryPoint: "main" } });
    this.drawP = device.createRenderPipeline({ layout: "auto", vertex: { module: dm, entryPoint: "vs" }, fragment: { module: dm, entryPoint: "fs", targets: [{ format: target.format }] }, primitive: { topology: "triangle-list" }, depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" }, multisample: { count: 4 } });
  }
  upload(seg: Float32Array): GPUBuffer { const b = this.device.createBuffer({ size: Math.max(64, seg.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }); this.device.queue.writeBuffer(b, 0, seg as Float32Array<ArrayBuffer>); return b; }
  show(sim: GpuFracture, seg: GPUBuffer, n: number, axes: readonly number[]): Shown {
    const D = this.device, placed = D.createBuffer({ size: 32 * n, usage: GPUBufferUsage.STORAGE }), uni = D.createBuffer({ size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }), puni = D.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const h = sim.model.h, b = new ArrayBuffer(16); new Float32Array(b).set(h.map((x) => 1 / (4 * x))); new Uint32Array(b)[3] = n; D.queue.writeBuffer(puni, 0, b);
    const e = (bufs: GPUBuffer[]) => bufs.map((buffer, binding) => ({ binding, resource: { buffer } }));
    return { sim, seg, n, placed, uni, puni, axes, place: D.createBindGroup({ layout: this.placeP.getBindGroupLayout(0), entries: e([puni, sim.u, sim.conn, sim.st, sim.ep, sim.mt, seg, placed]) }), draw: D.createBindGroup({ layout: this.drawP.getBindGroupLayout(0), entries: e([uni, seg, placed]) }) };
  }
  drop(s: Shown, keepSeg: boolean) { s.placed.destroy(); s.uni.destroy(); s.puni.destroy(); if (!keepSeg) s.seg.destroy(); s.sim.destroy(); }
  /** cut: part axis, position mm, side kept (+1 keeps below). */
  draw(views: (Shown | null)[], cols: number, rows: number, cam: OrbitCamera, o: { size: readonly number[]; exaggerate: number; colour: number; cut: { axis: number; at: number; keep: 1 | -1 } | null; /** what view i changes; `part`: share of the beads, in the order they were laid */ each?(i: number): { exaggerate?: number; colour?: number; part?: number; whole?: boolean; uncut?: boolean }; /** also drawn in view i, in the same pass */ over?(pass: GPURenderPassEncoder, i: number, vp: Float32Array): void }) {
    const { canvas } = this.target; this.target.resize();
    if (!this.depth || this.depth.width !== canvas.width || this.depth.height !== canvas.height) {
      this.depth?.destroy(); this.color?.destroy(); const size = [canvas.width, canvas.height], usage = GPUTextureUsage.RENDER_ATTACHMENT;
      this.depth = this.device.createTexture({ size, format: "depth24plus", usage, sampleCount: 4 }); this.color = this.device.createTexture({ size, format: this.target.format, usage, sampleCount: 4 });
    }
    const enc = this.device.createCommandEncoder(), cp = enc.beginComputePass(); cp.setPipeline(this.placeP);
    for (const v of views) if (v) { cp.setBindGroup(0, v.place); cp.dispatchWorkgroups(Math.ceil(v.n / 64)); }
    cp.end();
    const pass = enc.beginRenderPass({ colorAttachments: [{ view: this.color!.createView(), resolveTarget: this.target.context.getCurrentTexture().createView(), clearValue: [0.055, 0.035, 0.02, 1], loadOp: "clear", storeOp: "discard" }], depthStencilAttachment: { view: this.depth.createView(), depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "discard" } });
    pass.setPipeline(this.drawP); const W = Math.floor(canvas.width / cols), H = Math.floor(canvas.height / rows);
    views.forEach((v, i) => {
      const vx = (i % cols) * W, vy = Math.floor(i / cols) * H; pass.setViewport(vx, vy, W, H, 0, 1); pass.setScissorRect(vx, vy, W, H);
      o.over?.(pass, i, Float32Array.from(cam.viewProj(W / H) as ArrayLike<number>)); pass.setPipeline(this.drawP);
      if (!v) return;
      const buf = new ArrayBuffer(144), f = new Float32Array(buf), ui = new Uint32Array(buf), e = o.each?.(i) ?? {}, cutNow = e.uncut ? null : o.cut, flat = v.axes[1] !== 1, inv = [0, 1, 2].map((k) => v.axes.indexOf(k));
      f.set(cam.viewProj(W / H) as ArrayLike<number>); f.set([e.exaggerate ?? o.exaggerate, e.colour ?? o.colour, flat ? 1 : 0, e.whole ? 1 : 0], 16);
      // Part x y z sit at these bed offsets.
      const off = inv.map((k) => (k < 2 ? 60 : 0));
      if (cutNow) { const n = [0, 0, 0]; n[cutNow.axis] = cutNow.keep; f.set([...n, cutNow.keep * (cutNow.at + off[cutNow.axis]!)], 20); } else f.set([0, 0, 0, 1], 20);
      f.set([o.size[0]! / 2 + off[0]!, o.size[1]! / 2 + off[1]!, o.size[2]! / 2 + off[2]!, 0], 24); ui.set([...inv, 0], 28); this.device.queue.writeBuffer(v.uni, 0, buf);
      pass.setBindGroup(0, v.draw); pass.draw(60, Math.round(v.n * (e.part ?? 1)));
    });
    pass.end(); this.device.queue.submit([enc.finish()]);
  }
}
