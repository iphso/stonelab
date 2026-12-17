import {
  computeDispatchGrid,
  createStorageBuffer,
  createUniformBuffer,
  forEachListedTileWgsl,
  SPARSE_GROUPS,
  SPARSE_TILE,
  TileList,
  tileDims,
  tileWgsl,
  type BoundKernel,
  type PipelineCache,
  type StagedWrites,
} from "webgpu-compute-kit";
import { extrapolateFaceWgsl, prelude, type ShaderConfig } from "./shaders.js";

/**
 * The liquid's neighbourhood as a list of grid tiles, so face passes that only matter near
 * the liquid -- velocity extrapolation, up to 2 x 12 passes over every face of the grid per
 * step -- can skip the rest of the box (in a dam break mid-splash, ~60% of it).
 *
 * Each step, after P2G: mark the tiles holding a face with deposited mass, dilate that mask
 * by the step's extrapolation reach (+1 cell), and compact it to an ordered list with
 * webgpu-compute-kit's TileList -- the same tiles and persistent-workgroup scheme as the
 * kit's sparse pressure solve (no indirect dispatch, no CPU readback). Kernels then run as
 * SPARSE_GROUPS workgroups over the list.
 */

/** Dilation radius in tiles per axis for a reach of `cells` cells. */
export function regionRadius(cells: number): [number, number, number] {
  return SPARSE_TILE.map((t) => Math.ceil(cells / t)) as unknown as [number, number, number];
}

const TILE_CELLS = SPARSE_TILE[0] * SPARSE_TILE[1] * SPARSE_TILE[2];

/** WGSL statements calling `call(axis, fc)` for each face a cell `c` (vec3u) owns: its three
 * lower faces, plus the face on the grid's far wall where it borders one. */
function cellFacesWgsl(c: string, call: (axis: string, fc: string) => string): string {
  return `for (var axis = 0u; axis < 3u; axis = axis + 1u) {
      ${call("axis", `vec3i(${c})`)}
      if (${c}[axis] == params.dims[axis] - 1u) {
        var up = vec3i(${c});
        up[axis] = up[axis] + 1;
        ${call("axis", "up")}
      }
    }`;
}

/** mask[t] = 1 if tile t holds a face with deposited mass. One workgroup per tile. */
export function regionMarkSource(cfg: ShaderConfig, numTiles: number): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read> accum: array<i32>;
@group(0) @binding(2) var<storage, read_write> mask: array<u32>;
${tileWgsl("params.dims")}
var<workgroup> hasMass: atomic<u32>;
@compute @workgroup_size(${TILE_CELLS})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let t = wid.x + wid.y * nwg.x;
  if (t >= ${numTiles}u) { return; }
  let c = tileCellCoords(t, li);
  if (all(c < params.dims)) {
    var found = false;
    ${cellFacesWgsl("c", (axis, fc) => `found = found || fromAccum(accum[faceIndex(${axis}, ${fc})]) > params.massEps;`)}
    if (found) { atomicOr(&hasMass, 1u); }
  }
  workgroupBarrier();
  if (li == 0u) { mask[t] = atomicLoad(&hasMass); }
}`;
}

/** dst[t] = OR of src over tiles within radius[axis] along `axis`. */
export function regionDilateSource(cfg: ShaderConfig, axis: 0 | 1 | 2, numTiles: number): string {
  return `${prelude(cfg)}
struct Radius { r: vec3u, pad: u32 }
@group(0) @binding(1) var<uniform> radius: Radius;
@group(0) @binding(2) var<storage, read> src: array<u32>;
@group(0) @binding(3) var<storage, read_write> dst: array<u32>;
${tileWgsl("params.dims")}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let t = linearId(gid, nwg);
  if (t >= ${numTiles}u) { return; }
  let td = tileDims();
  let tc = vec3i(i32(t % td.x), i32((t / td.x) % td.y), i32(t / (td.x * td.y)));
  let r = i32(radius.r[${axis}]);
  let lo = max(tc[${axis}] - r, 0);
  let hi = min(tc[${axis}] + r, i32(td[${axis}]) - 1);
  var on = 0u;
  for (var k = lo; k <= hi; k = k + 1) {
    var n = tc;
    n[${axis}] = k;
    on = on | src[u32(n.x) + td.x * (u32(n.y) + td.y * u32(n.z))];
  }
  dst[t] = on;
}`;
}

/**
 * extrapolateSource's layer, over the region's faces only. A neighbour outside the region
 * counts as valid exactly when P2G (or the projection) left it valid -- its validity is
 * frozen there, since the ping-pong half this layer reads was never written for it.
 * Unlike the full-grid passes this is not bit-identical: validity doesn't spread in from
 * outside the region. The region reaches a cell past every face a particle can sample
 * this step, so what the particles see comes from the same propagation.
 */
export function regionExtrapolateSource(cfg: ShaderConfig, velBase: "new" | "old", src: 0 | 1): string {
  return `${prelude(cfg)}
@group(0) @binding(1) var<storage, read_write> gridVel: array<f32>;
@group(0) @binding(2) var<storage, read_write> valid: array<u32>;
@group(0) @binding(3) var<storage, read> list: array<u32>;
@group(0) @binding(4) var<storage, read> mask: array<u32>;
${tileWgsl("params.dims")}
fn listAt(i: u32) -> u32 { return list[i]; }
fn inRegion(fc: vec3i) -> bool {
  return mask[tileOf(min(vec3u(fc), params.dims - vec3u(1u)))] != 0u;
}
${extrapolateFaceWgsl(velBase, src, "valid[select(f, SRC + f, inRegion(c))] != 0u")}
@compute @workgroup_size(${TILE_CELLS})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  ${forEachListedTileWgsl(
    "listAt",
    `    let c = tileCellCoords(tile, li);
    if (any(c >= params.dims)) { continue; }
    ${cellFacesWgsl("c", (axis, fc) => `extrapolateFace(${axis}, ${fc}, faceIndex(${axis}, ${fc}));`)}`,
  )}
}`;
}

/** The region's buffers and kernels for one solver (see the top of this file). */
export class LiquidRegion {
  readonly numTiles: number;
  private readonly radius: GPUBuffer;
  /** The radius uniform's next value (vec3u + pad). */
  private readonly reach = new Uint32Array(4);
  private readonly mark: BoundKernel;
  private readonly dilate: [BoundKernel, BoundKernel, BoundKernel];
  private readonly tiles: TileList;
  private readonly extrapolateKernels: Record<"old" | "new", [BoundKernel, BoundKernel]>;
  private readonly buffers: GPUBuffer[];

  constructor(
    device: GPUDevice,
    private readonly pipelines: PipelineCache,
    cfg: ShaderConfig,
    dims: readonly [number, number, number],
    io: { params: GPUBuffer; accum: GPUBuffer; gridVel: GPUBuffer; valid: GPUBuffer },
  ) {
    const numTiles = (this.numTiles = tileDims(dims).reduce((a, b) => a * b));
    const tileBuf = (n: number, label: string) => createStorageBuffer(device, n * 4, 0, label);
    const [maskA, maskB, list] = [tileBuf(numTiles, "region mask"), tileBuf(numTiles, "region mask (dilated)"), tileBuf(1 + numTiles, "region list")];
    this.radius = createUniformBuffer(device, new Uint32Array(4).buffer, "region radius");
    this.buffers = [maskA, maskB, list, this.radius];
    const k = (key: string, source: string, buffers: GPUBuffer[]) => pipelines.bind(pipelines.getPipeline(key, source), [io.params, ...buffers], key);
    // Mark into A; dilate A -> B (x), B -> A (y), A -> B (z): the region is B.
    this.mark = k("region mark", regionMarkSource(cfg, numTiles), [io.accum, maskA]);
    this.dilate = [
      k("region dilate x", regionDilateSource(cfg, 0, numTiles), [this.radius, maskA, maskB]),
      k("region dilate y", regionDilateSource(cfg, 1, numTiles), [this.radius, maskB, maskA]),
      k("region dilate z", regionDilateSource(cfg, 2, numTiles), [this.radius, maskA, maskB]),
    ];
    this.tiles = new TileList(device, pipelines, { label: "region", numTiles, list, mask: maskB });
    const extrapolate = (velBase: "old" | "new") =>
      [0, 1].map((p) => k(`region extrapolate ${velBase} ${p}`, regionExtrapolateSource(cfg, velBase, p as 0 | 1), [io.gridVel, io.valid, list, maskB])) as [BoundKernel, BoundKernel];
    this.extrapolateKernels = { old: extrapolate("old"), new: extrapolate("new") };
  }

  /** Sets how far past the deposited mass the next `encode` reaches (cells): staged at this
   * point of `encoder`, before the step's passes. */
  stageReach(encoder: GPUCommandEncoder, staged: StagedWrites, reach: number): void {
    this.reach.set(regionRadius(reach));
    staged.write(encoder, this.radius, 0, this.reach);
  }

  /** Rebuilds the region from this step's deposited mass (see stageReach). */
  encode(pass: GPUComputePassEncoder): void {
    const grid = computeDispatchGrid(this.numTiles)!;
    this.pipelines.run(pass, this.mark, grid.x, grid.y);
    for (const d of this.dilate) this.pipelines.runLinear(pass, d, this.numTiles, 64);
    this.tiles.encode(pass);
  }

  /** One extrapolation layer (layer parity picks the validity ping-pong half). */
  extrapolate(pass: GPUComputePassEncoder, velBase: "old" | "new", layer: number): void {
    this.pipelines.run(pass, this.extrapolateKernels[velBase][layer % 2]!, SPARSE_GROUPS);
  }

  destroy(): void {
    for (const b of this.buffers) b.destroy();
    this.tiles.destroy();
  }
}
