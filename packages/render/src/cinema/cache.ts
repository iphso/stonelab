// Sim caches: a hero simulation runs once and every film frame's fields go to disk, so a shot can
// be re-lit, re-cut and re-rendered without simulating again. This file is the format and the GPU
// side (no Node): cache-node.ts writes and streams the files.
//
// A frame is the named fields (stack/sim.ts Field) a renderer reads, plus the solver's CPU state as
// JSON. "cell" fields are brick-sparse: 8^3 bricks, keeping only those with a cell that differs
// from the field's background (its most common value, found per frame). Everything else is stored
// as its raw records. Lossless (f32, bitwise equal), so a replayed frame renders exactly as the
// simulated one did.
//
// The bricks are the P-2/P-4 layout agreement: 8^3 cells, numbered bx + bxN * (by + byN * bz), the
// same blocks and order as the solvers' activity (physics grid/activity.ts, ACTIVITY_BLOCK), so a
// sparse sim's bricks go to disk as they are. cache.test.ts holds the two to the same size.
//
// Frame layout: "SLC1" | u32 header bytes | header JSON | pad to 4 | each field's sections.
// A brick-sparse field's sections are its brick ids (u32) and then the bricks: 512 cells each,
// x fastest, `stride` floats per cell, with cells past the grid's edge holding the background.
import type { Field } from "@stonelab/physics/stack/sim";

export const CACHE_VERSION = 1;
export const BRICK = 8;
const MAGIC = 0x31434c53; // "SLC1" little-endian

export type Dims = readonly [number, number, number];

export interface BrickField {
  /** The background cell, as f32 bit patterns (so NaNs and -0 round-trip exactly). */
  background: Uint32Array;
  /** Kept bricks, by index bx + bxN * (by + byN * bz). */
  ids: Uint32Array;
  /** ids.length * 512 cells * stride floats. */
  bricks: Float32Array;
}

const brickDims = (d: Dims) => [Math.ceil(d[0] / BRICK), Math.ceil(d[1] / BRICK), Math.ceil(d[2] / BRICK)] as const;

/** The most common cell value, sampled at every brick's first cell. */
function backgroundOf(bits: Uint32Array, dims: Dims, stride: number): Uint32Array {
  const [nx, ny] = dims, [bx, by, bz] = brickDims(dims);
  const counts = new Map<string, number>();
  let best = "", bestN = 0;
  for (let k = 0; k < bz; k++) for (let j = 0; j < by; j++) for (let i = 0; i < bx; i++) {
    const c = (i * BRICK + nx * (j * BRICK + ny * k * BRICK)) * stride;
    const key = bits.subarray(c, c + stride).join(",");
    const n = (counts.get(key) ?? 0) + 1;
    counts.set(key, n);
    if (n > bestN) [best, bestN] = [key, n];
  }
  return Uint32Array.from(best.split(",").map(Number));
}

/** `background`: the cell value bricks are dropped for (f32 bits per channel); default the most common. */
export function encodeBricks(data: Float32Array, dims: Dims, stride: number, background?: Uint32Array): BrickField {
  const [nx, ny, nz] = dims;
  if (data.length < nx * ny * nz * stride) throw new Error(`cell field holds ${data.length} floats, needs ${nx * ny * nz * stride}`);
  const bits = new Uint32Array(data.buffer, data.byteOffset, data.length);
  background ??= backgroundOf(bits, dims, stride);
  const [bx, by, bz] = brickDims(dims);
  const per = BRICK ** 3 * stride;
  const ids: number[] = [];
  const kept: Uint32Array[] = [];
  const brick = new Uint32Array(per);
  for (let b = 0; b < bx * by * bz; b++) {
    const i0 = (b % bx) * BRICK, j0 = (Math.floor(b / bx) % by) * BRICK, k0 = Math.floor(b / (bx * by)) * BRICK;
    let differs = false;
    for (let z = 0, o = 0; z < BRICK; z++) for (let y = 0; y < BRICK; y++) for (let x = 0; x < BRICK; x++, o += stride) {
      const i = i0 + x, j = j0 + y, k = k0 + z;
      if (i < nx && j < ny && k < nz) {
        const c = (i + nx * (j + ny * k)) * stride;
        for (let s = 0; s < stride; s++) {
          brick[o + s] = bits[c + s]!;
          if (bits[c + s] !== background[s]) differs = true;
        }
      } else brick.set(background, o);
    }
    if (differs) {
      ids.push(b);
      kept.push(brick.slice());
    }
  }
  const out = new Uint32Array(kept.length * per);
  kept.forEach((k, n) => out.set(k, n * per));
  return { background, ids: Uint32Array.from(ids), bricks: new Float32Array(out.buffer) };
}

export function decodeBricks(f: BrickField, dims: Dims, stride: number): Float32Array {
  const [nx, ny, nz] = dims, [bx, by] = brickDims(dims);
  const bits = new Uint32Array(nx * ny * nz * stride);
  for (let c = 0; c < bits.length; c += stride) bits.set(f.background, c);
  const src = new Uint32Array(f.bricks.buffer, f.bricks.byteOffset, f.bricks.length);
  const per = BRICK ** 3 * stride;
  f.ids.forEach((b, n) => {
    const i0 = (b % bx) * BRICK, j0 = (Math.floor(b / bx) % by) * BRICK, k0 = Math.floor(b / (bx * by)) * BRICK;
    for (let z = 0, o = n * per; z < BRICK; z++) for (let y = 0; y < BRICK; y++) for (let x = 0; x < BRICK; x++, o += stride) {
      const i = i0 + x, j = j0 + y, k = k0 + z;
      if (i < nx && j < ny && k < nz) bits.set(src.subarray(o, o + stride), (i + nx * (j + ny * k)) * stride);
    }
  });
  return new Float32Array(bits.buffer);
}

/** What a cache records per field (the Field without its buffer). */
export interface FieldInfo {
  layout: Field["layout"];
  stride: number;
  channels: readonly string[];
  count?: number;
}

export interface CacheFrame {
  index: number;
  /** Film time, seconds. */
  t: number;
  /** Simulated time this frame shows, seconds. */
  simTime: number;
  /** The solver's CPU state (JSON), for the caller to restore. */
  state: unknown;
  /** Each field's floats, decoded to its full dense layout. */
  data: Record<string, Float32Array>;
}

interface Section { offset: number; bytes: number }
interface FieldHeader { layout: Field["layout"]; stride: number; background?: number[]; ids?: Section; bricks?: Section; raw?: Section }
interface FrameHeader { index: number; t: number; simTime: number; state: unknown; dims: Dims; fields: Record<string, FieldHeader> }

/** One frame to bytes (uncompressed). `dims`: the grid's cells, for "cell" fields. */
export function encodeFrame(frame: CacheFrame, fields: Record<string, FieldInfo>, dims: Dims): Uint8Array {
  const parts: Uint8Array[] = [];
  let at = 0;
  const section = (a: ArrayBufferView): Section => {
    const s = { offset: at, bytes: a.byteLength };
    parts.push(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
    at += a.byteLength;
    return s;
  };
  const headers: Record<string, FieldHeader> = {};
  for (const [name, info] of Object.entries(fields)) {
    const data = frame.data[name];
    if (!data) throw new Error(`cache frame ${frame.index} has no data for field ${name}`);
    if (info.layout === "cell") {
      const b = encodeBricks(data, dims, info.stride);
      headers[name] = { layout: info.layout, stride: info.stride, background: [...b.background], ids: section(b.ids), bricks: section(b.bricks) };
    // shortcut: particles are stored as their whole buffer (capacity, dead ones too) in one section;
    // chunk them by live count when particle counts reach the tens of millions (P-4)
    } else headers[name] = { layout: info.layout, stride: info.stride, raw: section(data) };
  }
  const header: FrameHeader = { index: frame.index, t: frame.t, simTime: frame.simTime, state: frame.state, dims, fields: headers };
  const json = new TextEncoder().encode(JSON.stringify(header));
  const pre = 8 + Math.ceil(json.length / 4) * 4;
  const out = new Uint8Array(pre + at);
  const view = new DataView(out.buffer);
  view.setUint32(0, MAGIC, true);
  view.setUint32(4, json.length, true);
  out.set(json, 8);
  let o = pre;
  for (const p of parts) {
    out.set(p, o);
    o += p.byteLength;
  }
  return out;
}

export function decodeFrame(bytes: Uint8Array): CacheFrame {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (view.getUint32(0, true) !== MAGIC) throw new Error("not a StoneLab sim cache frame");
  const n = view.getUint32(4, true);
  const h = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + n))) as FrameHeader;
  const base = 8 + Math.ceil(n / 4) * 4;
  // (copied out: sections sit at 4-byte offsets in the file, not necessarily in this buffer; and a
  // Node Buffer's slice is a view of its whole pool, so copy with the Uint8Array constructor)
  const take = (s: Section) => new Uint8Array(bytes.subarray(base + s.offset, base + s.offset + s.bytes)).buffer;
  const data: Record<string, Float32Array> = {};
  for (const [name, f] of Object.entries(h.fields)) {
    data[name] = f.layout === "cell"
      ? decodeBricks({ background: Uint32Array.from(f.background!), ids: new Uint32Array(take(f.ids!)), bricks: new Float32Array(take(f.bricks!)) }, h.dims, f.stride)
      : new Float32Array(take(f.raw!));
  }
  return { index: h.index, t: h.t, simTime: h.simTime, state: h.state, data };
}

/** Bytes a field's records take: `count` records of `stride` floats, else the whole buffer. */
export const fieldBytes = (f: Field): number => (f.count !== undefined ? f.count * f.stride * 4 : f.buffer.size);

export const fieldInfo = (fields: Record<string, Field>): Record<string, FieldInfo> =>
  Object.fromEntries(Object.entries(fields).map(([k, f]) => [k, { layout: f.layout, stride: f.stride, channels: f.channels, count: f.count }]));

/** Reads every field back in one submit (after everything already submitted), a staging buffer
 * per field (no frame-sized buffer to outgrow maxBufferSize). Buffers need COPY_SRC. */
export async function readFields(device: GPUDevice, fields: Record<string, Field>): Promise<Record<string, Float32Array>> {
  const entries = Object.entries(fields);
  const enc = device.createCommandEncoder();
  const staging = entries.map(([k, f]) => {
    const s = device.createBuffer({ size: Math.max(4, Math.ceil(fieldBytes(f) / 4) * 4), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, label: `sim cache readback ${k}` });
    enc.copyBufferToBuffer(f.buffer, 0, s, 0, fieldBytes(f));
    return s;
  });
  device.queue.submit([enc.finish()]);
  await Promise.all(staging.map((s) => s.mapAsync(GPUMapMode.READ)));
  const out = Object.fromEntries(entries.map(([k, f], i) => [k, new Float32Array(staging[i]!.getMappedRange().slice(0, fieldBytes(f)))]));
  for (const s of staging) s.destroy();
  return out;
}

/** Writes a cached frame's data back into the fields' buffers (they need COPY_DST). Throws on a
 * field the frame lacks or a size that differs: a replay with missing state renders wrongly. */
export function writeFields(device: GPUDevice, fields: Record<string, Field>, data: Record<string, Float32Array>): void {
  for (const [k, f] of Object.entries(fields)) {
    const d = data[k];
    if (!d) throw new Error(`sim cache has no field ${k}`);
    if (d.byteLength !== fieldBytes(f)) throw new Error(`sim cache field ${k}: ${d.byteLength} bytes, the buffer takes ${fieldBytes(f)}`);
    device.queue.writeBuffer(f.buffer, 0, d as Float32Array<ArrayBuffer>);
  }
}

/** Cell-centred velocity (vx, vy, vz per cell) from packed MAC faces (physics grid.ts: u, then v,
 * then w, each with one extra layer along its axis): the average of each cell's two faces per axis,
 * as the solvers' WGSL cellVelocity. What motion blur reads (cache it as a stride-3 cell field). */
export function cellVelocity(faces: Float32Array, dims: Dims): Float32Array {
  const [nx, ny, nz] = dims;
  const fu = 0, fv = (nx + 1) * ny * nz, fw = fv + nx * (ny + 1) * nz;
  if (faces.length < fw + nx * ny * (nz + 1)) throw new Error(`face field holds ${faces.length} floats, needs ${fw + nx * ny * (nz + 1)}`);
  const out = new Float32Array(nx * ny * nz * 3);
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = 3 * (i + nx * (j + ny * k));
    const u = fu + i + (nx + 1) * (j + ny * k), v = fv + i + nx * (j + (ny + 1) * k), w = fw + i + nx * (j + ny * k);
    out[c] = 0.5 * (faces[u]! + faces[u + 1]!);
    out[c + 1] = 0.5 * (faces[v]! + faces[v + nx]!);
    out[c + 2] = 0.5 * (faces[w]! + faces[w + nx * ny]!);
  }
  return out;
}
