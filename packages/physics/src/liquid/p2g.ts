import type { BoundKernel, PipelineCache } from "webgpu-compute-kit";
import { TILE_FACES, TILE_FACES_WGSL, TILE_WGSL, tileListWgsl, type ParticleTiles } from "./particle-tiles.js";
import { DEPOSIT_PARTICLE_WGSL, prelude, type ShaderConfig } from "./shaders.js";

/**
 * Tiled particle-to-grid: the same deposits as p2gSource, summed in workgroup memory first.
 *
 * p2gSource sends every particle's 48 deposits (mass + momentum on 24 faces) straight to
 * global atomics -- at 80 cells/m, 2.8M particles, 130M atomics per step, a fifth of the
 * step. Here particles are bucketed by the tile of cells they sit in (particle-tiles.ts),
 * and one workgroup per tile deposits its particles into workgroup memory
 * covering the tile's faces plus the one-cell halo its stencils reach, then adds each
 * nonzero face to the global accumulator once.
 *
 * Particle data never moves (only an index list is sorted), and deposits are quantized
 * before summing (DEPOSIT_PARTICLE_WGSL), so the sums don't depend on the order. The grids
 * match p2gSource's to a few units of 2^-20 (the shader compiler fuses the weight math
 * differently in the two kernels); physics checks agree.
 *
 * Measured with npm run bench:ab (dam break 80 cells/m, 2.8M particles): P2G 3.3 -> 1.2 ms,
 * step -13%; 48/m P2G -55%, glug -65%. The workgroup-memory atomics bound the tile pass
 * (~130M per step at 80/m): tile shape (8x4x4, 8x8x4, 16x4x4) and workgroup size barely
 * matter, and giving each invocation a contiguous run of particles was 2x slower.
 */

const TILE_WG = 256;

/** One workgroup per tile: deposit its particles into workgroup memory, then flush. */
export function p2gTileSource(cfg: ShaderConfig, numTiles: number): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> positions: array<vec4f>;
@group(0) @binding(2) var<storage, read> velocities: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> accum: array<atomic<i32>>;
${TILE_WGSL}
${tileListWgsl(4, numTiles)}
${TILE_FACES_WGSL}
// Mass at [0, REGION_FACES), momentum at [REGION_FACES, 2 REGION_FACES).
var<workgroup> faceSums: array<atomic<i32>, ${2 * TILE_FACES}>;

fn deposit(axis: u32, c: vec3i, f: u32, mass: i32, momentum: i32) {
  let slot = regionSlot(axis, c);
  if (slot >= 0) {
    atomicAdd(&faceSums[slot], mass);
    atomicAdd(&faceSums[REGION_FACES + u32(slot)], momentum);
  } else {
    // A particle whose cell was clamped (outside the box), or an ulp off its tile.
    atomicAdd(&accum[f], mass);
    atomicAdd(&accum[params.numFaces + f], momentum);
  }
}
${DEPOSIT_PARTICLE_WGSL}

@compute @workgroup_size(${TILE_WG})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let count = tileWorkgroupBegin(wid.x + wid.y * nwg.x, li);
  if (count == 0u) { return; }
  for (var i = li; i < 2u * REGION_FACES; i = i + ${TILE_WG}u) { atomicStore(&faceSums[i], 0); }
  workgroupBarrier();
  for (var k = li; k < count; k = k + ${TILE_WG}u) { depositParticle(tileParticle(k)); }
  workgroupBarrier();
  for (var i = li; i < REGION_FACES; i = i + ${TILE_WG}u) {
    let mass = atomicLoad(&faceSums[i]);
    let momentum = atomicLoad(&faceSums[REGION_FACES + i]);
    if (mass == 0 && momentum == 0) { continue; }
    let face = regionFace(i);
    let f = faceIndex(u32(face.w), face.xyz);
    if (mass != 0) { atomicAdd(&accum[f], mass); }
    if (momentum != 0) { atomicAdd(&accum[params.numFaces + f], momentum); }
  }
}`;
}

/** Tiled P2G's deposit kernel over a solver's ParticleTiles (see the top of this file). */
export class TiledP2G {
  private readonly kernel: BoundKernel;

  constructor(
    pipelines: PipelineCache,
    cfg: ShaderConfig,
    private readonly tiles: ParticleTiles,
    io: { params: GPUBuffer; positions: GPUBuffer; velocities: GPUBuffer; accum: GPUBuffer },
  ) {
    const key = `p2g tile ${tiles.numTiles}`;
    this.kernel = pipelines.bind(pipelines.getPipeline(key, p2gTileSource(cfg, tiles.numTiles)), [io.params, io.positions, io.velocities, io.accum, ...tiles.lists], key);
  }

  /** Buckets the particles and deposits them. */
  encode(pass: GPUComputePassEncoder, numParticles: number): void {
    this.tiles.encode(pass, numParticles);
    this.tiles.dispatchTiles(pass, this.kernel);
  }
}
