// Brick majorants for the path tracer: per 8^3 block of cells, an upper bound on the extinction the
// tracer can see there and whether anything there can emit. Rays walk these bricks (a DDA) and skip
// the empty ones: in a fireball's box most of the air is empty, and the march used to step through
// all of it at a fixed stride. The bounds also make delta and ratio tracking possible (sample free
// paths against the brick's majorant instead of marching).
//
// Same block size and order as the sim's activity blocks and the P-2 cache bricks
// (bx + bxN * (by + byN * bz)).
//
// The bounds hold for what pathtrace/fire.ts medium() and emitAt() compute:
//   smoke   max smoke x density x (1 + 2.4 x detail amplitude): smokeDetail()'s largest multiplier
//   mist    mistAt() at the brick's most steam and least temperature (it rises with steam, falls with T)
//   emit    any cell at ambient + 300 K or more, or reacting (emitAt()'s own early-out, on the raw sample)
// wallFade() is at most 1. The bounds are taken over 4^3 sub-blocks, then each brick gathers the
// sub-blocks within its reach: two cells (trilinear and tricubic lookups), plus as far as shutter blur
// carries a lookup (it reads the fields at p - v(p) t, |t| up to half the shutter: the brick's fastest
// gas, times that, capped at MAX_REACH cells), plus the detail warp's largest shift (fire.ts warpAt()).
import { MIST_WGSL, VIEW_WGSL } from "../fire/renderer.js";

export const BRICK = 8;
const SUB = 4;
const MAX_REACH = 16;

function reduceSource(): string {
  return `${VIEW_WGSL}${MIST_WGSL}
@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var vol: texture_3d<f32>;
@group(0) @binding(2) var vel: texture_3d<f32>;
@group(0) @binding(3) var<storage, read_write> raw: array<vec4f>;
var<workgroup> red: array<vec4f, 64>;
var<workgroup> spd: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32, @builtin(num_workgroups) nw: vec3u) {
  let dims = vec3u(textureDimensions(vol));
  let c = wid * ${SUB}u + vec3u(li % ${SUB}u, (li / ${SUB}u) % ${SUB}u, li / ${SUB * SUB}u);
  // most smoke, most steam, least T, emits; fastest gas
  var a = vec4f(0.0, 0.0, 1e9, 0.0);
  var v = 0.0;
  if (all(c < dims)) {
    let s = textureLoad(vol, vec3i(c), 0);
    a = vec4f(s.z, s.y, s.x, select(0.0, 1.0, s.x >= V.smoke.w + 300.0 || s.w >= 0.01));
    v = length(textureLoad(vel, vec3i(c), 0).xyz);
  }
  red[li] = a;
  spd[li] = v;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (li < s) {
      let b = red[li + s];
      red[li] = vec4f(max(red[li].x, b.x), max(red[li].y, b.y), min(red[li].z, b.z), max(red[li].w, b.w));
      spd[li] = max(spd[li], spd[li + s]);
    }
    workgroupBarrier();
  }
  if (li != 0u) { return; }
  let r = red[0];
  let smoke = max(r.x, 0.0) * V.smoke.x * (1.0 + 2.4 * max(V.detail.w, 0.0));
  // (a cell below ~150 K is not air: keep the Magnus formula on its sane side)
  let mist = mistAt(max(r.y, 0.0), max(r.z, 150.0)) * V.res.w;
  raw[wid.x + nw.x * (wid.y + nw.y * wid.z)] = vec4f(smoke + mist, r.w, spd[0], 0.0);
}`;
}

function gatherSource(n: readonly number[], ns: readonly number[], dims: readonly number[]): string {
  return `
@group(0) @binding(0) var<storage, read> raw: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> bricks: array<vec2f>;
@group(0) @binding(2) var<uniform> U: vec4f; // half the shutter (s), cell size (m), detail warp reach (m)
fn sub(q: vec3i) -> vec4f { return raw[q.x + ${ns[0]} * (q.y + ${ns[1]} * q.z)]; }
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let n = vec3i(${n[0]}, ${n[1]}, ${n[2]});
  let ns = vec3i(${ns[0]}, ${ns[1]}, ${ns[2]});
  let last = vec3i(${dims[0]! - 1}, ${dims[1]! - 1}, ${dims[2]! - 1});
  let c = vec3i(g);
  if (any(c >= n)) { return; }
  let c0 = c * ${BRICK};
  // the fastest gas a lookup from this brick can read its velocity from (one cell around)
  let v0 = max(c0 - 1, vec3i(0)) / ${SUB};
  let v1 = min(c0 + ${BRICK}, last) / ${SUB};
  var vmax = 0.0;
  for (var z = v0.z; z <= v1.z; z = z + 1) { for (var y = v0.y; y <= v1.y; y = y + 1) { for (var x = v0.x; x <= v1.x; x = x + 1) {
    vmax = max(vmax, sub(vec3i(x, y, z)).z);
  } } }
  let r = 2 + i32(min(ceil((vmax * U.x + U.z) / U.y), ${MAX_REACH - 2}.0));
  let q0 = max(c0 - r, vec3i(0)) / ${SUB};
  let q1 = min(c0 + ${BRICK - 1} + r, last) / ${SUB};
  var m = vec2f(0.0);
  for (var z = q0.z; z <= q1.z; z = z + 1) { for (var y = q0.y; y <= q1.y; y = y + 1) { for (var x = q0.x; x <= q1.x; x = x + 1) {
    m = max(m, sub(vec3i(x, y, z)).xy);
  } } }
  bricks[c.x + n.x * (c.y + n.y * c.z)] = m;
}`;
}

/** Per-brick majorants of a FireRenderer's packed volume, rebuilt each frame on the GPU. */
export class BrickMajorants {
  /** Bricks along x, y, z. */
  readonly count: [number, number, number];
  /** vec2f per brick: extinction bound (1/m), may-emit flag; P-2 order. */
  readonly buffer: GPUBuffer;
  private readonly subs: [number, number, number];
  private readonly raw: GPUBuffer;
  private readonly uniform: GPUBuffer;
  private readonly reduce: GPUComputePipeline;
  private readonly gather: GPUComputePipeline;
  private reduceGroup: GPUBindGroup | null = null;
  private readonly gatherGroup: GPUBindGroup;
  private bound: readonly unknown[] = [];

  /** `dims`: the volume's cells; `dx`: its cell size (m). */
  constructor(private readonly device: GPUDevice, dims: readonly number[], private readonly dx: number) {
    this.count = [0, 1, 2].map((i) => Math.ceil(dims[i]! / BRICK)) as [number, number, number];
    this.subs = [0, 1, 2].map((i) => Math.ceil(dims[i]! / SUB)) as [number, number, number];
    this.raw = device.createBuffer({ size: this.subs[0] * this.subs[1] * this.subs[2] * 16, usage: GPUBufferUsage.STORAGE, label: "brick majorants (sub-blocks)" });
    this.buffer = device.createBuffer({ size: this.count[0] * this.count[1] * this.count[2] * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, label: "brick majorants" });
    this.uniform = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "brick majorants" });
    this.reduce = device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code: reduceSource(), label: "brick majorants" }), entryPoint: "main" }, label: "brick majorants" });
    this.gather = device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code: gatherSource(this.count, this.subs, dims), label: "brick gather" }), entryPoint: "main" }, label: "brick gather" });
    this.gatherGroup = device.createBindGroup({ layout: this.gather.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.raw } }, { binding: 1, resource: { buffer: this.buffer } }, { binding: 2, resource: { buffer: this.uniform } }] });
  }

  static async checkShader(device: GPUDevice): Promise<string[]> {
    const out: string[] = [];
    for (const [name, code] of [["brick majorants", reduceSource()], ["brick gather", gatherSource([4, 4, 4], [8, 8, 8], [32, 32, 32])]] as const) {
      const info = await device.createShaderModule({ code }).getCompilationInfo();
      out.push(...info.messages.filter((m) => m.type === "error").map((m) => `${name}:${m.lineNum}:${m.linePos} ${m.message}`));
    }
    return out;
  }

  /** Encodes the rebuild from `vol` (the packed volume) under the view uniforms `view` (the frame's),
   * with the gas velocity `vel` (m/s at cell centres) and `halfShutter` (s; 0 = no motion blur); `warp` (m)
   * is the farthest the detail warp moves a lookup. */
  encode(encoder: GPUCommandEncoder, view: GPUBuffer, vol: GPUTexture, vel: GPUTexture, halfShutter: number, warp = 0): void {
    if (!this.reduceGroup || this.bound[0] !== view || this.bound[1] !== vol || this.bound[2] !== vel) {
      this.reduceGroup = this.device.createBindGroup({ layout: this.reduce.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: view } }, { binding: 1, resource: vol.createView() }, { binding: 2, resource: vel.createView() }, { binding: 3, resource: { buffer: this.raw } }] });
      this.bound = [view, vol, vel];
    }
    this.device.queue.writeBuffer(this.uniform, 0, new Float32Array([halfShutter, this.dx, warp, 0]));
    const pass = encoder.beginComputePass({ label: "brick majorants" });
    pass.setPipeline(this.reduce);
    pass.setBindGroup(0, this.reduceGroup);
    pass.dispatchWorkgroups(...this.subs);
    pass.setPipeline(this.gather);
    pass.setBindGroup(0, this.gatherGroup);
    pass.dispatchWorkgroups(...this.count.map((n) => Math.ceil(n / 4)) as [number, number, number]);
    pass.end();
  }

  destroy(): void {
    this.raw.destroy();
    this.buffer.destroy();
    this.uniform.destroy();
  }
}
