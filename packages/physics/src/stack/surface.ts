// The world's surface beyond any simulation window: a memory of what has happened to every patch
// of ground, kept across window moves and readable by a host world (ground shading, grass,
// flora) and by renderers.
//
// A toroidal 2D map, SURFACE_TEXELS^2 texels of SURFACE_CELL m (256 m before it wraps), one
// vec4f per texel:
//   x burnt   0..1  share of the fuel laid there that has burnt
//   y charred 0..1  blackened by heat
//   z wet     0..1  ground water (1 = 0.3 kg/m^2 or more)
//   w visited 0/1   a simulation has written this texel (else: as the world laid it)
// Solvers write the columns of their window into it each step; outside a window it remembers.
//
// Beside it, the front (same texels, vec4f): the ground fire beyond any window (fire/front.ts) --
//   x fuel load kg/m^2 (-1: none; 0: not known yet)  y the ground's height (m)
//   z ignition time (s, the front's clock; 0: not yet)  w burning for (s): 0 unlit, > 0 burning, < 0 burnt out
// A window marks its burning columns (w a little over 0) and its burnt-out ones (< 0); beyond the
// windows the front spreads from them.
import { computePipeline } from "./pipelines.js";

export const SURFACE_TEXELS = 512;
export const SURFACE_CELL = 0.5;

/** The front's burning time (s) a texel glows for at most (fire/front.ts residence). */
export const FRONT_GLOW_S = 8;
/** Most boxes SurfaceMap.encodeTexture fades the front's glow out of. */
const MAX_COVERED = 8;

export class SurfaceMap {
  readonly buffer: GPUBuffer;
  /** The ground fire beyond the windows (see the file comment). */
  readonly front: GPUBuffer;
  readonly texels = SURFACE_TEXELS;
  readonly cell = SURFACE_CELL;

  constructor(private readonly device: GPUDevice) {
    this.buffer = device.createBuffer({ size: SURFACE_TEXELS * SURFACE_TEXELS * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, label: "surface map" });
    this.front = device.createBuffer({ size: SURFACE_TEXELS * SURFACE_TEXELS * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, label: "surface front" });
  }

  private texturePipeline: GPUComputePipeline | null = null;
  private textureGroup: { view: GPUTextureView; group: GPUBindGroup } | null = null;
  private coverUniform: GPUBuffer | null = null;
  private readonly coverData = new Float32Array(4 + 4 * MAX_COVERED);

  /** Copies the map into `target` (SURFACE_TEXELS^2, rgba8unorm, STORAGE_BINDING): the same texel
   * layout (texel = floor(world xz / SURFACE_CELL) mod SURFACE_TEXELS, so sample it with repeat
   * wrapping) for a host's shaders to filter -- its ground, its grass. rgb: burnt, charred, wet;
   * a: the front's glow -- ground burning beyond a window (1 just lit, fading as it burns out).
   * `covered`: world boxes (x, z) where something draws the fire itself (a window's volume): the glow fades out
   * over `feather` m inside them -- the map's half-metre texels, filtered, drew a smooth glowing slab under the
   * window's flames. */
  encodeTexture(encoder: GPUCommandEncoder, target: GPUTextureView, covered: { lo: readonly number[]; hi: readonly number[] }[] = [], feather = 1): void {
    this.texturePipeline ??= computePipeline(this.device, `
@group(0) @binding(0) var<storage, read> world: array<vec4f>;
@group(0) @binding(1) var out: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<storage, read> front: array<vec4f>;
// boxes in texels: corner (wrapped) and size; count and feather (texels) in head
struct Covered { head: vec4f, box: array<vec4f, ${MAX_COVERED}> }
@group(0) @binding(3) var<uniform> C: Covered;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= ${SURFACE_TEXELS}u || g.y >= ${SURFACE_TEXELS}u) { return; }
  let i = g.x + ${SURFACE_TEXELS}u * g.y;
  let f = front[i];
  // (a window's own burning columns, w just over 0, glow too: they are the front's edge)
  var glow = select(0.0, clamp(1.0 - f.w / ${FRONT_GLOW_S}.0, 0.0, 1.0) * clamp(f.x / 0.2, 0.3, 1.0), f.w > 0.0);
  let N = f32(${SURFACE_TEXELS});
  for (var k = 0u; k < u32(C.head.x); k++) {
    let b = C.box[k];
    // (wrapped: the texel's offset from the corner, 0..N)
    let d = (vec2f(g.xy) + 0.5 - b.xy + N) % N;
    let inside = min(min(d.x, b.z - d.x), min(d.y, b.w - d.y));
    glow = glow * (1.0 - smoothstep(0.0, C.head.y, inside));
  }
  textureStore(out, g.xy, vec4f(clamp(world[i].xyz, vec3f(0.0), vec3f(1.0)), glow));
}`, "surface texture");
    this.coverUniform ??= this.device.createBuffer({ size: this.coverData.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "surface covered" });
    const c = this.coverData, n = Math.min(covered.length, MAX_COVERED);
    c.fill(0);
    c.set([n, feather / SURFACE_CELL], 0);
    // (texels in doubles, wrapped: world coordinates run far past f32)
    covered.slice(0, n).forEach((b, k) => {
      const t0 = [b.lo[0]! / SURFACE_CELL, b.lo[1]! / SURFACE_CELL];
      c.set([((t0[0]! % SURFACE_TEXELS) + SURFACE_TEXELS) % SURFACE_TEXELS, ((t0[1]! % SURFACE_TEXELS) + SURFACE_TEXELS) % SURFACE_TEXELS, (b.hi[0]! - b.lo[0]!) / SURFACE_CELL, (b.hi[1]! - b.lo[1]!) / SURFACE_CELL], 4 + 4 * k);
    });
    this.device.queue.writeBuffer(this.coverUniform, 0, c);
    if (this.textureGroup?.view !== target) {
      this.textureGroup = { view: target, group: this.device.createBindGroup({ layout: this.texturePipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.buffer } }, { binding: 1, resource: target }, { binding: 2, resource: { buffer: this.front } }, { binding: 3, resource: { buffer: this.coverUniform } }] }) };
    }
    const pass = encoder.beginComputePass({ label: "surface texture" });
    pass.setPipeline(this.texturePipeline);
    pass.setBindGroup(0, this.textureGroup.group);
    pass.dispatchWorkgroups(SURFACE_TEXELS / 8, SURFACE_TEXELS / 8);
    pass.end();
  }

  /** Forgets everything (a new scene). */
  clear(): void {
    const enc = this.device.createCommandEncoder();
    enc.clearBuffer(this.buffer);
    enc.clearBuffer(this.front);
    this.device.queue.submit([enc.finish()]);
  }

  destroy(): void {
    this.buffer.destroy();
    this.front.destroy();
    this.coverUniform?.destroy();
  }
}

/** WGSL lookups (the caller binds `world: array<vec4f>` to SurfaceMap.buffer):
 *   surfaceIndex(xz) -> u32   surfaceTexel(xz) -> vec4f   surfaceAt(xz) -> vec4f (bilinear) */
export const SURFACE_WGSL = /* wgsl */ `
const SURFACE_TEXELS = ${SURFACE_TEXELS};
const SURFACE_CELL = ${SURFACE_CELL};
fn surfaceIndex(xz: vec2f) -> u32 {
  let t = vec2i(floor(xz / SURFACE_CELL));
  let w = ((t % SURFACE_TEXELS) + SURFACE_TEXELS) % SURFACE_TEXELS;
  return u32(w.x + SURFACE_TEXELS * w.y);
}
fn surfaceTexel(xz: vec2f) -> vec4f { return world[surfaceIndex(xz)]; }
// bilinear between texel centres: burnt edges beyond a window read as curves, not 0.5 m steps
fn surfaceAt(xz: vec2f) -> vec4f {
  let u = xz / SURFACE_CELL - 0.5;
  let f = fract(u);
  let b = (floor(u) + 0.5) * SURFACE_CELL;
  let w00 = surfaceTexel(b); let w10 = surfaceTexel(b + vec2f(SURFACE_CELL, 0.0));
  let w01 = surfaceTexel(b + vec2f(0.0, SURFACE_CELL)); let w11 = surfaceTexel(b + vec2f(SURFACE_CELL));
  return mix(mix(w00, w10, f.x), mix(w01, w11, f.x), f.y);
}
`;
