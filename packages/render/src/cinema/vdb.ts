// OpenVDB export (no Node, no dependency): a sim cache frame's cell fields as .vdb float grids, so a
// frame can be checked in Houdini or Blender. A cache brick is 8^3 like a VDB leaf, so each kept
// brick becomes one leaf; the tree above is the standard Tree_float_5_4_3 (root -> 32^3 -> 16^3 ->
// 8^3). Written uncompressed (file format 224), every in-grid voxel of a leaf active.
//
// Layout follows openvdb/io (Archive::writeHeader/writeGrid, RootNode/InternalNode/LeafNode
// writeTopology and writeBuffers, io::writeCompressedValues with COMPRESS_NONE). Checked against
// the OpenVDB library itself: packages/render/test/cinema/vdb-check.cpp.
import { BRICK, type BrickField, type Dims } from "./cache.js";

export interface VdbGrid {
  name: string;
  /** The field's bricks (cache.ts encodeBricks), `stride` floats per cell, and the channels this
   * grid holds: one (a float grid) or three (a vec3s grid, e.g. velocity). */
  bricks: BrickField;
  stride: number;
  channels: readonly number[];
  dims: Dims;
  /** Cell size and the grid's corner, world metres (voxel (i, j, k) is centred at origin + (i + 1/2) dx). */
  dx: number;
  origin: readonly [number, number, number];
  /** Grid class metadata: "fog volume" (density-like), "level set" (signed distance; its bricks
   * must use the +halfWidth background so the inside is stored), or "unknown". */
  gridClass?: "fog volume" | "level set" | "unknown";
  /** Only voxels with |value| under this are active (a narrow-band level set: its half-width, so the
   * padding at +-background is inactive, as OpenVDB's own level sets). Default: every in-grid voxel. */
  activeBelow?: number;
}

const FILE_VERSION = 224;
const LIB = [11, 0];
const MAGIC = 0x56444220;
const NO_MASK_AND_ALL_VALS = 6;
const L5 = 5, L4 = 4, L3 = 3; // log2 node sizes; leaf = 8^3
const LEAF = 1 << (3 * L3);

/** Little-endian byte writer that grows as needed. */
class Out {
  buf = new Uint8Array(1 << 20);
  view = new DataView(this.buf.buffer);
  at = 0;
  private room(n: number): void {
    if (this.at + n <= this.buf.length) return;
    let size = this.buf.length;
    while (size < this.at + n) size *= 2;
    const b = new Uint8Array(size);
    b.set(this.buf.subarray(0, this.at));
    this.buf = b;
    this.view = new DataView(b.buffer);
  }
  u8(v: number) { this.room(1); this.view.setUint8(this.at, v); this.at += 1; }
  u32(v: number) { this.room(4); this.view.setUint32(this.at, v, true); this.at += 4; }
  i32(v: number) { this.room(4); this.view.setInt32(this.at, v, true); this.at += 4; }
  i64(v: number) { this.room(8); this.view.setBigInt64(this.at, BigInt(v), true); this.at += 8; }
  f32(v: number) { this.room(4); this.view.setFloat32(this.at, v, true); this.at += 4; }
  f64(v: number) { this.room(8); this.view.setFloat64(this.at, v, true); this.at += 8; }
  bytes(b: Uint8Array) { this.room(b.length); this.buf.set(b, this.at); this.at += b.length; }
  str(s: string) { const b = new TextEncoder().encode(s); this.u32(b.length); this.bytes(b); }
  /** A node mask: `bits` bits as u64 words. */
  mask(on: (n: number) => boolean, bits: number) {
    const words = new Uint32Array((bits / 64) * 2);
    for (let n = 0; n < bits; n++) if (on(n)) words[n >> 5]! |= 1 << (n & 31);
    this.bytes(new Uint8Array(words.buffer));
  }
  /** io::writeCompressedValues without mask compression: the metadata byte, then every value. */
  values(v: Float32Array) { this.u8(NO_MASK_AND_ALL_VALS); this.bytes(new Uint8Array(v.buffer, v.byteOffset, v.byteLength)); }
  done(): Uint8Array { return this.buf.slice(0, this.at); }
}

interface Leaf { origin: [number, number, number]; values: Float32Array; active: (n: number) => boolean }
interface Node4 { origin: [number, number, number]; leaves: Map<number, Leaf> }
interface Node5 { origin: [number, number, number]; children: Map<number, Node4> }

const sorted = <T>(m: Map<number, T>) => [...m.entries()].sort((a, b) => a[0] - b[0]).map((e) => e[1]);
// child offset in an internal node: x slowest, z fastest (InternalNode::coordToOffset)
const offset = (c: readonly number[], log2: number, childTotal: number) => {
  const m = (1 << (log2 + childTotal)) - 1;
  return (((c[0]! & m) >> childTotal) << (2 * log2)) + (((c[1]! & m) >> childTotal) << log2) + ((c[2]! & m) >> childTotal);
};

/** The grid's leaves: one per kept brick that holds its channels off their background. Values run
 * per voxel, `channels.length` floats each. */
function leavesOf(g: VdbGrid): Leaf[] {
  const [nx, ny, nz] = g.dims, bx = Math.ceil(nx / BRICK), by = Math.ceil(ny / BRICK);
  const nc = g.channels.length;
  const bgBits = Uint32Array.from(g.channels, (c) => g.bricks.background[c]!);
  const src = new Uint32Array(g.bricks.bricks.buffer, g.bricks.bricks.byteOffset, g.bricks.bricks.length);
  const per = LEAF * g.stride;
  const out: Leaf[] = [];
  g.bricks.ids.forEach((b, n) => {
    const o: [number, number, number] = [(b % bx) * BRICK, (Math.floor(b / bx) % by) * BRICK, Math.floor(b / (bx * by)) * BRICK];
    const bits = new Uint32Array(LEAF * nc);
    let differs = false;
    // brick cells run x fastest; a leaf's run z fastest (LeafNode::coordToOffset)
    for (let z = 0; z < BRICK; z++) for (let y = 0; y < BRICK; y++) for (let x = 0; x < BRICK; x++) {
      const cell = n * per + (x + BRICK * (y + BRICK * z)) * g.stride, voxel = ((x << 6) + (y << 3) + z) * nc;
      for (let c = 0; c < nc; c++) {
        const v = src[cell + g.channels[c]!]!;
        bits[voxel + c] = v;
        if (v !== bgBits[c]) differs = true;
      }
    }
    if (!differs) return;
    const inGrid = (i: number) => o[0] + (i >> 6) < nx && o[1] + ((i >> 3) & 7) < ny && o[2] + (i & 7) < nz;
    for (let i = 0; i < LEAF; i++) if (!inGrid(i)) bits.set(bgBits, i * nc);
    const values = new Float32Array(bits.buffer), below = g.activeBelow === undefined ? undefined : Math.fround(g.activeBelow); // (the padding is stored as f32)
    out.push({ origin: o, values, active: below === undefined ? inGrid : (i) => inGrid(i) && Math.abs(values[i * nc]!) < below });
  });
  return out;
}

function writeGrid(out: Out, g: VdbGrid): void {
  const nc = g.channels.length;
  if (nc !== 1 && nc !== 3) throw new Error(`VDB grid ${g.name}: ${nc} channels (1 or 3)`);
  const background = new Float32Array(Uint32Array.from(g.channels, (c) => g.bricks.background[c]!).buffer);
  // build the tree
  const roots = new Map<string, Node5>();
  for (const leaf of leavesOf(g)) {
    const o5 = leaf.origin.map((v) => v & ~((1 << (L5 + L4 + L3)) - 1)) as [number, number, number];
    const o4 = leaf.origin.map((v) => v & ~((1 << (L4 + L3)) - 1)) as [number, number, number];
    const key = o5.join(",");
    const n5 = roots.get(key) ?? { origin: o5, children: new Map() };
    roots.set(key, n5);
    const i4 = offset(leaf.origin, L5, L4 + L3);
    const n4 = n5.children.get(i4) ?? { origin: o4, leaves: new Map() };
    n5.children.set(i4, n4);
    n4.leaves.set(offset(leaf.origin, L4, L3), leaf);
  }
  // (Coord order: x, then y, then z)
  const top = [...roots.values()].sort((a, b) => a.origin[0] - b.origin[0] || a.origin[1] - b.origin[1] || a.origin[2] - b.origin[2]);

  // descriptor, then the stream positions (patched once known)
  out.str(g.name);
  out.str(nc === 3 ? "Tree_vec3s_5_4_3" : "Tree_float_5_4_3");
  out.str("");
  const posAt = out.at;
  out.i64(0); out.i64(0); out.i64(0);
  const gridPos = out.at;
  out.u32(0); // grid compression: none
  // grid metadata
  // (the library takes a grid's name from its "name" metadata, not the descriptor)
  out.i32(2);
  out.str("class"); out.str("string"); out.str(g.gridClass ?? "unknown");
  out.str("name"); out.str("string"); out.str(g.name);
  // transform: index (i, j, k) -> world i dx + translation, voxel centres at the cells'
  out.str("UniformScaleTranslateMap");
  const d = g.dx;
  for (const v of [...g.origin.map((o) => o + d / 2), d, d, d, d, d, d, 1 / d, 1 / d, 1 / d, 1 / (d * d), 1 / (d * d), 1 / (d * d), 1 / (2 * d), 1 / (2 * d), 1 / (2 * d)]) out.f64(v);
  // topology
  out.i32(1); // buffer count
  for (const b of background) out.f32(b);
  out.u32(0); // tiles
  out.u32(top.length);
  const tileValues = (n: number, children: Set<number>) => {
    const v = new Float32Array(n * nc);
    for (let i = 0; i < n; i++) if (!children.has(i)) v.set(background, i * nc);
    return v;
  };
  for (const n5 of top) {
    for (const c of n5.origin) out.i32(c);
    const kids5 = new Set(n5.children.keys());
    out.mask((n) => kids5.has(n), 1 << (3 * L5));
    out.mask(() => false, 1 << (3 * L5));
    out.values(tileValues(1 << (3 * L5), kids5));
    for (const n4 of sorted(n5.children)) {
      const kids4 = new Set(n4.leaves.keys());
      out.mask((n) => kids4.has(n), 1 << (3 * L4));
      out.mask(() => false, 1 << (3 * L4));
      out.values(tileValues(1 << (3 * L4), kids4));
      for (const leaf of sorted(n4.leaves)) out.mask(leaf.active, LEAF);
    }
  }
  const blockPos = out.at;
  for (const n5 of top) for (const n4 of sorted(n5.children)) for (const leaf of sorted(n4.leaves)) {
    out.mask(leaf.active, LEAF);
    out.values(leaf.values);
  }
  const endPos = out.at;
  out.view.setBigInt64(posAt, BigInt(gridPos), true);
  out.view.setBigInt64(posAt + 8, BigInt(blockPos), true);
  out.view.setBigInt64(posAt + 16, BigInt(endPos), true);
}

/** A .vdb file holding `grids` (names must be unique). */
export function encodeVdb(grids: VdbGrid[]): Uint8Array {
  const names = new Set(grids.map((g) => g.name));
  if (names.size !== grids.length) throw new Error("VDB grid names must be unique");
  const out = new Out();
  out.i64(MAGIC);
  out.u32(FILE_VERSION);
  out.u32(LIB[0]!); out.u32(LIB[1]!);
  out.u8(1); // has grid offsets
  out.bytes(new TextEncoder().encode(crypto.randomUUID()));
  out.i32(0); // file metadata
  out.i32(grids.length);
  for (const g of grids) writeGrid(out, g);
  return out.done();
}

/** A grid name from a channel's label: its first word, lower case ("temperature K" -> "temperature"). */
export const gridName = (channel: string) => channel.split(" ")[0]!.toLowerCase().replace(/[^a-z0-9_]/g, "_");
