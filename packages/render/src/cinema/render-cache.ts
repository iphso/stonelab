// Render caches: what a path-traced replay reads, and nothing more. A sim cache (cache.ts) keeps the
// solver's fields (~74 bytes a cell at full precision) so any renderer can replay them; the path
// tracer only reads the packed volume (FireRenderer's rgba16float: T, steam, smoke, reaction) and the
// gas velocity at cell centres. A render cache keeps those two as fp16, 16 bytes a cell, and only in
// the 8^3 bricks where something is visible (plus a brick of margin, so motion blur's look-back along
// the velocity never reaches a dropped brick). Everything is packed and culled on the GPU, so a
// frame's readback is its kept bricks alone.
//
// Not lossless: a dropped brick replays as ambient air (T within `RenderCacheThresholds.T` of
// ambient, smoke, steam and reaction below theirs), and values round to fp16 as the renderer's own
// volume does. The full sim cache stays for march replays, resuming and OpenVDB export.
//
// Frame layout: "SLR1" | u32 header bytes | header JSON | pad to 4 | brick ids (u32) | volume bricks |
// velocity bricks. A brick is 512 cells, x fastest, 8 bytes a cell (4 x f16; velocity's 4th is 0),
// cells past the grid's edge undefined.
import { BRICK, type Dims } from "./cache.js";

export const RENDER_CACHE_VERSION = 1;
const MAGIC = 0x31524c53; // "SLR1" little-endian
const CELLS = BRICK ** 3;
/** Bytes a kept brick takes in each of the volume and velocity sections. */
export const RENDER_BRICK_BYTES = CELLS * 8;

/** A cell is visible (keeps its brick) when any of these is exceeded. */
export interface RenderCacheThresholds {
  /** |T - ambient|, K. */
  T: number;
  smoke: number;
  /** kg/m^3. */
  steam: number;
  /** Burn rate, fuel/s. */
  reaction: number;
}
export const DEFAULT_RENDER_THRESHOLDS: RenderCacheThresholds = { T: 2, smoke: 1e-6, steam: 1e-6, reaction: 1e-5 };

export interface RenderFrame {
  index: number;
  /** Film time, seconds. */
  t: number;
  /** Simulated time this frame shows, seconds. */
  simTime: number;
  /** The solver's CPU state (JSON), for the caller to restore. */
  state: unknown;
  /** Kept bricks, by index bx + bxN * (by + byN * bz) (cache.ts's order). */
  ids: Uint32Array;
  /** ids.length bricks of packed f16 (RENDER_BRICK_BYTES each). */
  vol: Uint8Array;
  vel: Uint8Array;
}

export const brickGrid = (d: Dims): [number, number, number] => [Math.ceil(d[0] / BRICK), Math.ceil(d[1] / BRICK), Math.ceil(d[2] / BRICK)];

interface Header { index: number; t: number; simTime: number; state: unknown; dims: Dims; bricks: number }

/** One frame to bytes (uncompressed). */
export function encodeRenderFrame(f: RenderFrame, dims: Dims): Uint8Array {
  const n = f.ids.length;
  if (f.vol.byteLength !== n * RENDER_BRICK_BYTES || f.vel.byteLength !== n * RENDER_BRICK_BYTES) throw new Error(`render frame ${f.index}: ${n} bricks need ${n * RENDER_BRICK_BYTES} bytes per section`);
  const header: Header = { index: f.index, t: f.t, simTime: f.simTime, state: f.state, dims, bricks: n };
  const json = new TextEncoder().encode(JSON.stringify(header));
  const pre = 8 + Math.ceil(json.length / 4) * 4;
  const out = new Uint8Array(pre + n * 4 + 2 * n * RENDER_BRICK_BYTES);
  const view = new DataView(out.buffer);
  view.setUint32(0, MAGIC, true);
  view.setUint32(4, json.length, true);
  out.set(json, 8);
  out.set(new Uint8Array(f.ids.buffer, f.ids.byteOffset, n * 4), pre);
  out.set(f.vol, pre + n * 4);
  out.set(f.vel, pre + n * 4 + n * RENDER_BRICK_BYTES);
  return out;
}

export function decodeRenderFrame(bytes: Uint8Array): RenderFrame & { dims: Dims } {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (view.getUint32(0, true) !== MAGIC) throw new Error("not a StoneLab render cache frame");
  const len = view.getUint32(4, true);
  const h = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + len))) as Header;
  const pre = 8 + Math.ceil(len / 4) * 4, n = h.bricks;
  // (copied: a Node Buffer's byteOffset need not be 4-aligned for the ids)
  const ids = new Uint32Array(new Uint8Array(bytes.subarray(pre, pre + n * 4)).buffer);
  const vol = bytes.subarray(pre + n * 4, pre + n * 4 + n * RENDER_BRICK_BYTES);
  const vel = bytes.subarray(pre + n * 4 + n * RENDER_BRICK_BYTES, pre + n * 4 + 2 * n * RENDER_BRICK_BYTES);
  return { index: h.index, t: h.t, simTime: h.simTime, state: h.state, dims: h.dims, ids, vol, vel };
}

/** Grows a brick mask by one brick on every side (26-neighbourhood); returns the kept ids in order. */
export function dilateBricks(mask: Uint32Array, dims: Dims): Uint32Array<ArrayBuffer> {
  const [bx, by, bz] = brickGrid(dims);
  const out = new Uint8Array(mask.length);
  for (let k = 0; k < bz; k++) for (let j = 0; j < by; j++) for (let i = 0; i < bx; i++) {
    if (!mask[i + bx * (j + by * k)]) continue;
    for (let c = Math.max(k - 1, 0); c <= Math.min(k + 1, bz - 1); c++)
      for (let b = Math.max(j - 1, 0); b <= Math.min(j + 1, by - 1); b++)
        for (let a = Math.max(i - 1, 0); a <= Math.min(i + 1, bx - 1); a++) out[a + bx * (b + by * c)] = 1;
  }
  const ids: number[] = [];
  out.forEach((v, b) => { if (v) ids.push(b); });
  return Uint32Array.from(ids);
}

const dimsWgsl = (d: Dims) => {
  const [bx, by] = brickGrid(d);
  return `const DIMS = vec3u(${d[0]}u, ${d[1]}u, ${d[2]}u);
const BX = ${bx}u;
const BY = ${by}u;
fn brickOrigin(b: u32) -> vec3u { return vec3u(b % BX, (b / BX) % BY, b / (BX * BY)) * ${BRICK}u; }
fn inBrick(t: u32) -> vec3u { return vec3u(t % ${BRICK}u, (t / ${BRICK}u) % ${BRICK}u, t / ${BRICK * BRICK}u); }
`;
};

// one workgroup per brick: is any cell visible?
function maskSource(d: Dims): string {
  return `${dimsWgsl(d)}
struct U { thr: vec4f, ambient: vec4f }
@group(0) @binding(0) var vol: texture_3d<f32>;
@group(0) @binding(1) var<uniform> u: U;
@group(0) @binding(2) var<storage, read_write> mask: array<u32>;
var<workgroup> hit: atomic<u32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let b = wid.x + BX * (wid.y + BY * wid.z);
  if (li == 0u) { atomicStore(&hit, 0u); }
  workgroupBarrier();
  var seen = false;
  for (var t = li; t < ${CELLS}u; t = t + 64u) {
    let c = wid * ${BRICK}u + inBrick(t);
    if (any(c >= DIMS)) { continue; }
    let s = textureLoad(vol, c, 0);
    // (T, steam, smoke, reaction)
    if (abs(s.x - u.ambient.x) > u.thr.x || abs(s.z) > u.thr.y || abs(s.y) > u.thr.z || abs(s.w) > u.thr.w) { seen = true; }
  }
  if (seen) { atomicStore(&hit, 1u); }
  workgroupBarrier();
  if (li == 0u) { mask[b] = atomicLoad(&hit); }
}`;
}

// one workgroup per kept brick (2D dispatch past 65535): its volume and cell-centred velocity, as f16
function gatherSource(d: Dims): string {
  const [nx, ny, nz] = d;
  const fv = (nx + 1) * ny * nz, fw = fv + nx * (ny + 1) * nz;
  return `${dimsWgsl(d)}
@group(0) @binding(0) var vol: texture_3d<f32>;
@group(0) @binding(1) var<storage, read> faces: array<f32>;
@group(0) @binding(2) var<storage, read> ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> volOut: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> velOut: array<vec2u>;
@group(0) @binding(5) var<uniform> count: vec4u;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let slot = wid.x + 65535u * wid.y;
  if (slot >= count.x) { return; }
  let o = brickOrigin(ids[slot]);
  for (var t = li; t < ${CELLS}u; t = t + 64u) {
    let c = o + inBrick(t);
    let at = slot * ${CELLS}u + t;
    if (any(c >= DIMS)) { volOut[at] = vec2u(0u); velOut[at] = vec2u(0u); continue; }
    let s = textureLoad(vol, c, 0);
    volOut[at] = vec2u(pack2x16float(s.xy), pack2x16float(s.zw));
    let u = c.x + ${nx + 1}u * (c.y + ${ny}u * c.z);
    let v = ${fv}u + c.x + ${nx}u * (c.y + ${ny + 1}u * c.z);
    let w = ${fw}u + c.x + ${nx}u * (c.y + ${ny}u * c.z);
    let vel = 0.5 * vec3f(faces[u] + faces[u + 1u], faces[v] + faces[v + ${nx}u], faces[w] + faces[w + ${nx * ny}u]);
    velOut[at] = vec2u(pack2x16float(vel.xy), pack2x16float(vec2f(vel.z, 0.0)));
  }
}`;
}

// every cell: its brick's data, or ambient air (no velocity) where the brick was dropped
function restoreSource(d: Dims): string {
  return `${dimsWgsl(d)}
@group(0) @binding(0) var<storage, read> slots: array<u32>;
@group(0) @binding(1) var<storage, read> volIn: array<vec2u>;
@group(0) @binding(2) var<storage, read> velIn: array<vec2u>;
@group(0) @binding(3) var vol: texture_storage_3d<rgba16float, write>;
@group(0) @binding(4) var vel: texture_storage_3d<rgba16float, write>;
@group(0) @binding(5) var<uniform> ambient: vec4f;
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) c: vec3u) {
  if (any(c >= DIMS)) { return; }
  let bc = c / ${BRICK}u;
  let slot = slots[bc.x + BX * (bc.y + BY * bc.z)];
  if (slot == 0xffffffffu) {
    textureStore(vol, c, vec4f(ambient.x, 0.0, 0.0, 0.0));
    textureStore(vel, c, vec4f(0.0));
    return;
  }
  let l = c % ${BRICK}u;
  let at = slot * ${CELLS}u + l.x + ${BRICK}u * (l.y + ${BRICK}u * l.z);
  let a = volIn[at];
  let b = velIn[at];
  textureStore(vol, c, vec4f(unpack2x16float(a.x), unpack2x16float(a.y)));
  textureStore(vel, c, vec4f(unpack2x16float(b.x), unpack2x16float(b.y)));
}`;
}

const pipe = (device: GPUDevice, code: string, label: string) =>
  device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code, label }), entryPoint: "main" }, label });

/** Reads a frame's render cache off the GPU: the packed volume (FireRenderer's, after its pack pass)
 * and the MAC face velocity, culled to visible bricks. Buffers are kept and grow with the kept count. */
export class RenderCapture {
  readonly thresholds: RenderCacheThresholds;
  private readonly mask: GPUComputePipeline;
  private readonly gather: GPUComputePipeline;
  private readonly maskBuf: GPUBuffer;
  private readonly maskRead: GPUBuffer;
  private readonly uniform: GPUBuffer;
  private readonly countBuf: GPUBuffer;
  private readonly bricks: number;
  private cap = 0;
  private idsBuf: GPUBuffer | null = null;
  private volOut: GPUBuffer | null = null;
  private velOut: GPUBuffer | null = null;
  private volRead: GPUBuffer | null = null;
  private velRead: GPUBuffer | null = null;

  constructor(private readonly device: GPUDevice, private readonly dims: Dims, private readonly vol: GPUTexture, private readonly faces: GPUBuffer, thresholds: Partial<RenderCacheThresholds> = {}) {
    this.thresholds = { ...DEFAULT_RENDER_THRESHOLDS, ...thresholds };
    const [bx, by, bz] = brickGrid(dims);
    this.bricks = bx * by * bz;
    this.mask = pipe(device, maskSource(dims), "render cache mask");
    this.gather = pipe(device, gatherSource(dims), "render cache gather");
    this.maskBuf = device.createBuffer({ size: this.bricks * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, label: "render cache mask" });
    this.maskRead = device.createBuffer({ size: this.bricks * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, label: "render cache mask read" });
    this.uniform = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.countBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  /** The kept bricks of the volume as it is now (after everything submitted), and the velocity. */
  async capture(ambient: number): Promise<{ ids: Uint32Array; vol: Uint8Array; vel: Uint8Array }> {
    const d = this.device, th = this.thresholds;
    d.queue.writeBuffer(this.uniform, 0, new Float32Array([th.T, th.smoke, th.steam, th.reaction, ambient, 0, 0, 0]));
    let enc = d.createCommandEncoder();
    let pass = enc.beginComputePass({ label: "render cache mask" });
    pass.setPipeline(this.mask);
    pass.setBindGroup(0, d.createBindGroup({ layout: this.mask.getBindGroupLayout(0), entries: [this.vol.createView(), { buffer: this.uniform }, { buffer: this.maskBuf }].map((resource, binding) => ({ binding, resource })) }));
    pass.dispatchWorkgroups(...brickGrid(this.dims));
    pass.end();
    enc.copyBufferToBuffer(this.maskBuf, 0, this.maskRead, 0, this.bricks * 4);
    d.queue.submit([enc.finish()]);
    await this.maskRead.mapAsync(GPUMapMode.READ);
    const ids = dilateBricks(new Uint32Array(this.maskRead.getMappedRange()), this.dims);
    this.maskRead.unmap();
    const n = ids.length;
    if (n === 0) return { ids, vol: new Uint8Array(0), vel: new Uint8Array(0) };

    if (n > this.cap) this.grow(Math.min(this.bricks, Math.max(n, Math.ceil(this.cap * 1.5))));
    d.queue.writeBuffer(this.idsBuf!, 0, ids);
    d.queue.writeBuffer(this.countBuf, 0, new Uint32Array([n, 0, 0, 0]));
    const bytes = n * RENDER_BRICK_BYTES;
    enc = d.createCommandEncoder();
    pass = enc.beginComputePass({ label: "render cache gather" });
    pass.setPipeline(this.gather);
    pass.setBindGroup(0, d.createBindGroup({
      layout: this.gather.getBindGroupLayout(0),
      entries: [this.vol.createView(), { buffer: this.faces }, { buffer: this.idsBuf! }, { buffer: this.volOut! }, { buffer: this.velOut! }, { buffer: this.countBuf }].map((resource, binding) => ({ binding, resource })),
    }));
    pass.dispatchWorkgroups(Math.min(n, 65535), Math.ceil(n / 65535));
    pass.end();
    enc.copyBufferToBuffer(this.volOut!, 0, this.volRead!, 0, bytes);
    enc.copyBufferToBuffer(this.velOut!, 0, this.velRead!, 0, bytes);
    d.queue.submit([enc.finish()]);
    await Promise.all([this.volRead!.mapAsync(GPUMapMode.READ, 0, bytes), this.velRead!.mapAsync(GPUMapMode.READ, 0, bytes)]);
    const vol = new Uint8Array(this.volRead!.getMappedRange(0, bytes).slice(0));
    const vel = new Uint8Array(this.velRead!.getMappedRange(0, bytes).slice(0));
    this.volRead!.unmap();
    this.velRead!.unmap();
    return { ids, vol, vel };
  }

  private grow(cap: number): void {
    for (const b of [this.idsBuf, this.volOut, this.velOut, this.volRead, this.velRead]) b?.destroy();
    const d = this.device, bytes = cap * RENDER_BRICK_BYTES;
    this.cap = cap;
    this.idsBuf = d.createBuffer({ size: cap * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "render cache ids" });
    this.volOut = d.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, label: "render cache volume" });
    this.velOut = d.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, label: "render cache velocity" });
    this.volRead = d.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, label: "render cache volume read" });
    this.velRead = d.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, label: "render cache velocity read" });
  }
}

/** Writes a cached frame into the renderer's volume and the path tracer's velocity texture (both
 * rgba16float, STORAGE_BINDING): kept bricks as stored, the rest as still ambient air. */
export class RenderRestore {
  private readonly restore: GPUComputePipeline;
  private readonly slots: GPUBuffer;
  private readonly ambientBuf: GPUBuffer;
  private readonly slotData: Uint32Array<ArrayBuffer>;
  private cap = 0;
  private volIn: GPUBuffer | null = null;
  private velIn: GPUBuffer | null = null;
  private group: GPUBindGroup | null = null;

  constructor(private readonly device: GPUDevice, private readonly dims: Dims, private readonly vol: GPUTexture, private readonly vel: GPUTexture) {
    const [bx, by, bz] = brickGrid(dims);
    this.slotData = new Uint32Array(bx * by * bz);
    this.restore = pipe(device, restoreSource(dims), "render cache restore");
    this.slots = device.createBuffer({ size: this.slotData.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "render cache slots" });
    this.ambientBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  write(frame: Pick<RenderFrame, "ids" | "vol" | "vel">, ambient: number): void {
    const d = this.device, n = frame.ids.length;
    if (Math.max(n, 1) > this.cap) {
      this.volIn?.destroy();
      this.velIn?.destroy();
      this.cap = Math.min(this.slotData.length, Math.max(n, 1, Math.ceil(this.cap * 1.5)));
      this.volIn = d.createBuffer({ size: this.cap * RENDER_BRICK_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "render cache volume in" });
      this.velIn = d.createBuffer({ size: this.cap * RENDER_BRICK_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "render cache velocity in" });
      this.group = null;
    }
    this.slotData.fill(0xffffffff);
    frame.ids.forEach((b, slot) => { this.slotData[b] = slot; });
    d.queue.writeBuffer(this.slots, 0, this.slotData);
    if (n) {
      d.queue.writeBuffer(this.volIn!, 0, frame.vol.buffer, frame.vol.byteOffset, frame.vol.byteLength);
      d.queue.writeBuffer(this.velIn!, 0, frame.vel.buffer, frame.vel.byteOffset, frame.vel.byteLength);
    }
    d.queue.writeBuffer(this.ambientBuf, 0, new Float32Array([ambient, 0, 0, 0]));
    this.group ??= d.createBindGroup({
      layout: this.restore.getBindGroupLayout(0),
      entries: [{ buffer: this.slots }, { buffer: this.volIn! }, { buffer: this.velIn! }, this.vol.createView(), this.vel.createView(), { buffer: this.ambientBuf }].map((resource, binding) => ({ binding, resource })),
    });
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass({ label: "render cache restore" });
    pass.setPipeline(this.restore);
    pass.setBindGroup(0, this.group);
    pass.dispatchWorkgroups(Math.ceil(this.dims[0] / 4), Math.ceil(this.dims[1] / 4), Math.ceil(this.dims[2] / 4));
    pass.end();
    d.queue.submit([enc.finish()]);
  }
}

let HALF: Float32Array | null = null;
/** fp16 bits -> float, by table. */
function halfTable(): Float32Array {
  if (HALF) return HALF;
  HALF = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
    HALF[h] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return HALF;
}
const u16 = (b: Uint8Array): Uint16Array => (b.byteOffset % 2 === 0 ? new Uint16Array(b.buffer, b.byteOffset, b.byteLength >> 1) : new Uint16Array(new Uint8Array(b).buffer));

/**
 * A render cache frame's gas on the CPU, for what flies through it (debris): velocity (m/s) and density
 * (kg/m^3, from the temperature at sea-level pressure) at any world point, trilinear between cell centres.
 * A dropped brick is still air at ambient, as the replay draws it.
 */
export class BrickGas {
  private readonly slot: Int32Array;
  private readonly vel: Uint16Array;
  private readonly vol: Uint16Array;
  private readonly bx: number;
  private readonly by: number;
  private readonly h = halfTable();
  constructor(frame: Pick<RenderFrame, "ids" | "vol" | "vel">, private readonly dims: Dims, private readonly dx: number, private readonly origin: readonly [number, number, number], private readonly ambient: number) {
    const [bx, by, bz] = brickGrid(dims);
    this.bx = bx; this.by = by;
    this.slot = new Int32Array(bx * by * bz).fill(-1);
    frame.ids.forEach((id, i) => { this.slot[id] = i; });
    this.vel = u16(frame.vel);
    this.vol = u16(frame.vol);
  }
  /** Adds w x cell (i, j, k)'s (vx, vy, vz, T) into acc. */
  private cell(i: number, j: number, k: number, w: number, acc: Float64Array): void {
    const s = this.slot[(i >> 3) + this.bx * ((j >> 3) + this.by * (k >> 3))]!;
    if (s < 0) { acc[3]! += w * this.ambient; return; }
    const o = (s * CELLS + (i & 7) + 8 * ((j & 7) + 8 * (k & 7))) * 4, h = this.h;
    acc[0]! += w * h[this.vel[o]!]!; acc[1]! += w * h[this.vel[o + 1]!]!; acc[2]! += w * h[this.vel[o + 2]!]!;
    acc[3]! += w * h[this.vol[o]!]!;
  }
  /** The gas at world (x, y, z): velocity into out[0..2], density into out[3]. */
  sample(x: number, y: number, z: number, out: Float64Array): void {
    const d = this.dims;
    const gx = Math.min(Math.max((x - this.origin[0]) / this.dx - 0.5, 0), d[0] - 1.001);
    const gy = Math.min(Math.max((y - this.origin[1]) / this.dx - 0.5, 0), d[1] - 1.001);
    const gz = Math.min(Math.max((z - this.origin[2]) / this.dx - 0.5, 0), d[2] - 1.001);
    const i = Math.floor(gx), j = Math.floor(gy), k = Math.floor(gz), fx = gx - i, fy = gy - j, fz = gz - k;
    out.fill(0, 0, 4);
    for (let c = 0; c < 8; c++) {
      const a = c & 1, b = (c >> 1) & 1, e = c >> 2;
      this.cell(i + a, j + b, k + e, (a ? fx : 1 - fx) * (b ? fy : 1 - fy) * (e ? fz : 1 - fz), out);
    }
    // ideal gas at constant pressure: rho = 1.2 kg/m^3 at 293 K
    out[3] = (1.2 * 293) / Math.max(out[3]!, 150);
  }
}
