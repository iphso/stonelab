import { Buckets, bucketListWgsl, type BoundKernel, type PipelineCache } from "webgpu-compute-kit";
import { prelude, type ShaderConfig } from "./shaders.js";

/**
 * Particles bucketed by the tile of grid cells they sit in (webgpu-compute-kit's Buckets),
 * for kernels run as one workgroup per tile that stage what the tile's particles touch in
 * workgroup memory: P2G (p2g.ts), the render splat (render-shaders.ts) and G2P.
 */

/** Cells per tile; one workgroup's worth of a tile's faces must fit in workgroup memory. */
export const PARTICLE_TILE = [8, 4, 4] as const;

/** WGSL: TILE, tileCounts() and particleTile(p) (needs the solver prelude). */
export const TILE_WGSL = /* wgsl */ `
const TILE = vec3i(${PARTICLE_TILE.join(", ")});
fn tileCounts() -> vec3i { return (vec3i(params.dims) + TILE - vec3i(1)) / TILE; }
fn particleTile(p: vec3f) -> u32 {
  let cell = clamp(vec3i(floor(p * params.invDx)), vec3i(0), vec3i(params.dims) - vec3i(1));
  let t = cell / TILE;
  let n = tileCounts();
  return u32(t.x + n.x * (t.y + n.y * t.z));
}`;

/** A tile's face region for component `axis`: from origin - 1 (origin along `axis`), sized
 * tile + 2 cells (tile + 1 along `axis`). Every face a particle in the tile deposits to or
 * samples from lies inside: its 2x2x2 stencil starts at its cell along `axis` and at its
 * cell - 1 or its cell across. */
function regionSize(axis: number): [number, number, number] {
  return PARTICLE_TILE.map((t, a) => (a === axis ? t + 1 : t + 2)) as [number, number, number];
}
const REGIONS = [0, 1, 2].map(regionSize);
const REGION_COUNTS = REGIONS.map(([x, y, z]) => x * y * z);
const REGION_OFFSET = [0, REGION_COUNTS[0]!, REGION_COUNTS[0]! + REGION_COUNTS[1]!];
/** Faces in a tile's region, all three components. */
export const TILE_FACES = REGION_COUNTS.reduce((a, b) => a + b);

/** WGSL over a tile's face region (needs tileListWgsl's `tileOrigin`), slots
 * [0, REGION_FACES) packing all three components:
 * - `regionSlot(axis, c) -> i32`: face (axis, c)'s slot, or -1 outside the region;
 * - `regionFace(slot) -> vec4i`: the face at a slot, as (cell coords, axis). */
export const TILE_FACES_WGSL = /* wgsl */ `
const REGION_FACES = ${TILE_FACES}u;
fn regionSize(axis: u32) -> vec3i {
  if (axis == 0u) { return vec3i(${REGIONS[0]!.join(", ")}); }
  if (axis == 1u) { return vec3i(${REGIONS[1]!.join(", ")}); }
  return vec3i(${REGIONS[2]!.join(", ")});
}
fn regionOffset(axis: u32) -> u32 { return select(select(${REGION_OFFSET[2]}u, ${REGION_OFFSET[1]}u, axis == 1u), 0u, axis == 0u); }
fn regionLow(axis: u32) -> vec3i {
  var lo = tileOrigin - vec3i(1);
  lo[axis] = tileOrigin[axis];
  return lo;
}
fn regionSlot(axis: u32, c: vec3i) -> i32 {
  let l = c - regionLow(axis);
  let size = regionSize(axis);
  if (any(l < vec3i(0)) || any(l >= size)) { return -1; }
  return i32(regionOffset(axis)) + l.x + size.x * (l.y + size.y * l.z);
}
fn regionFace(slot: u32) -> vec4i {
  var axis = 0u;
  if (slot >= ${REGION_OFFSET[2]}u) { axis = 2u; } else if (slot >= ${REGION_OFFSET[1]}u) { axis = 1u; }
  let j = i32(slot - regionOffset(axis));
  let size = regionSize(axis);
  return vec4i(regionLow(axis) + vec3i(j % size.x, (j / size.x) % size.y, j / (size.x * size.y)), i32(axis));
}`;

/**
 * WGSL for a kernel run as one workgroup per tile over ParticleTiles (bound at `first` ..
 * `first + 3`; needs TILE_WGSL): `tileWorkgroupBegin(t, li)` -- called by every invocation,
 * in uniform control flow -- returns the tile's particle count (workgroup-uniform) and sets
 * `tileOrigin` (its first cell); particle k of the tile is `tileParticle(k)`.
 */
export function tileListWgsl(first: number, numTiles: number): string {
  return `${bucketListWgsl(first, numTiles)}
var<private> tileOrigin: vec3i;
fn tileWorkgroupBegin(t: u32, li: u32) -> u32 {
  let tc = vec3u(tileCounts());
  tileOrigin = vec3i(i32(t % tc.x), i32((t / tc.x) % tc.y), i32(t / (tc.x * tc.y))) * TILE;
  return bucketWorkgroupBegin(t, li);
}
fn tileParticle(k: u32) -> u32 { return bucketItems[bucketBase + k]; }`;
}

/** Rebuilt from the current positions by `encode`. Kernels bind `lists` and use
 * tileListWgsl; dispatch them with `dispatchTiles`. Dead particles (position.x < 0, narrow
 * band) go to one extra bucket past the tiles, which no tile workgroup visits. */
export class ParticleTiles {
  readonly numTiles: number;
  private readonly buckets: Buckets;
  /** Narrow band: the particle count is only known on the GPU (see useIndirect). */
  private indirect: { args: GPUBuffer; offset: number } | null = null;

  constructor(
    pipelines: PipelineCache,
    device: GPUDevice,
    cfg: ShaderConfig,
    dims: readonly [number, number, number],
    capacity: number,
    io: { params: GPUBuffer; positions: GPUBuffer },
  ) {
    this.numTiles = dims.map((d, a) => Math.ceil(d / PARTICLE_TILE[a]!)).reduce((a, b) => a * b);
    this.buckets = new Buckets(device, pipelines, {
      label: "particle tiles",
      numBuckets: this.numTiles + 1,
      capacity,
      key: {
        id: "particle tile",
        wgsl: `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> positions: array<vec4f>;
${TILE_WGSL}
fn itemCount() -> u32 { return params.numParticles; }
fn bucketOf(i: u32) -> u32 {
  let p = positions[i].xyz;
  if (p.x < 0.0) { return ${this.numTiles}u; }
  return particleTile(p);
}`,
        buffers: [io.params, io.positions],
      },
    });
  }

  /** The bindings tileListWgsl declares, in order. */
  get lists(): readonly GPUBuffer[] {
    return this.buckets.lists;
  }

  /** Before the pass that encodes: counts start from zero. */
  clear(encoder: GPUCommandEncoder): void {
    this.buckets.clear(encoder);
  }

  /** Size the bucketing from a GPU-side count: `args` at `offset`, an indirect record for
   * workgroups of BUCKETS_ITEM_WORKGROUP over the particles. */
  useIndirect(args: GPUBuffer, offset: number): void {
    this.indirect = { args, offset };
  }

  /** `numParticles`: the dispatch size, unless useIndirect was called. */
  encode(pass: GPUComputePassEncoder, numParticles: number): void {
    if (this.indirect) this.buckets.encodeIndirect(pass, this.indirect.args, this.indirect.offset);
    else this.buckets.encode(pass, numParticles);
  }

  dispatchTiles(pass: GPUComputePassEncoder, kernel: BoundKernel): void {
    this.buckets.dispatchBuckets(pass, kernel);
  }

  destroy(): void {
    this.buckets.destroy();
  }
}

/**
 * WGSL for the tiled G2P (shaders.ts g2pAdvectSource): `stageTileFaces(li)` copies the
 * tile's face region of gridVel -- new and old velocities -- and, two-phase, facePhi into
 * workgroup memory (every invocation calls it, then a barrier), and `fetchVel8`/`fetchPhi8`
 * read samples from there, or from global memory for faces outside the region (a particle
 * that advected out of its tile mid-substep). Same values either way, so the result is
 * bit-identical to the per-particle G2P's -- only the memory traffic changes. Needs
 * TILE_FACES_WGSL and the `gridVel` (and `facePhi`) bindings.
 */
export function stagedFacesWgsl(twoPhase: boolean, workgroupSize: number): string {
  return /* wgsl */ `
var<workgroup> stagedVel: array<f32, ${2 * TILE_FACES}>;
${twoPhase ? `var<workgroup> stagedPhi: array<f32, ${TILE_FACES}>;` : ""}
fn stageTileFaces(li: u32) {
  for (var i = li; i < REGION_FACES; i = i + ${workgroupSize}u) {
    let face = regionFace(i);
    let axis = u32(face.w);
    if (!faceInRange(axis, face.xyz)) { continue; }
    let f = faceIndex(axis, face.xyz);
    stagedVel[i] = gridVel[f];
    stagedVel[REGION_FACES + i] = gridVel[params.numFaces + f];
    ${twoPhase ? "stagedPhi[i] = facePhi[f];" : ""}
  }
}
// The whole 2x2x2 stencil from c0 in the region (the common case): strided slots from c0's.
// Otherwise every corner from global memory -- the same values.
fn stencilSlot(axis: u32, c0: vec3i) -> i32 {
  let l = c0 - regionLow(axis);
  let size = regionSize(axis);
  if (any(l < vec3i(0)) || any(l + vec3i(1) >= size)) { return -1; }
  return i32(regionOffset(axis)) + l.x + size.x * (l.y + size.y * l.z);
}
fn stencilStrides(axis: u32) -> vec2u {
  let size = vec2u(regionSize(axis).xy);
  return vec2u(size.x, size.x * size.y);
}
fn fetchVel8(axis: u32, c0: vec3i, base: u32) -> array<f32, 8> {
  var v: array<f32, 8>;
  let s0 = stencilSlot(axis, c0);
  if (s0 >= 0) {
    let st = stencilStrides(axis);
    let first = u32(s0) + select(0u, REGION_FACES, base != 0u);
    for (var n = 0u; n < 8u; n = n + 1u) { v[n] = stagedVel[first + (n & 1u) + st.x * ((n >> 1u) & 1u) + st.y * (n >> 2u)]; }
  } else {
    for (var n = 0u; n < 8u; n = n + 1u) {
      let o = vec3i(i32(n & 1u), i32((n >> 1u) & 1u), i32((n >> 2u) & 1u));
      v[n] = gridVel[base + faceIndex(axis, c0 + o)];
    }
  }
  return v;
}
${
  twoPhase
    ? `fn fetchPhi8(axis: u32, c0: vec3i) -> array<f32, 8> {
  var v: array<f32, 8>;
  let s0 = stencilSlot(axis, c0);
  if (s0 >= 0) {
    let st = stencilStrides(axis);
    for (var n = 0u; n < 8u; n = n + 1u) { v[n] = stagedPhi[u32(s0) + (n & 1u) + st.x * ((n >> 1u) & 1u) + st.y * (n >> 2u)]; }
  } else {
    for (var n = 0u; n < 8u; n = n + 1u) {
      let o = vec3i(i32(n & 1u), i32((n >> 1u) & 1u), i32((n >> 2u) & 1u));
      v[n] = facePhi[faceIndex(axis, c0 + o)];
    }
  }
  return v;
}`
    : ""
}`;
}
