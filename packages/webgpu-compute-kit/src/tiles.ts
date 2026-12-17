import { createStorageBuffer } from "./buffers.js";
import type { BindingResource, BoundKernel, PipelineCache } from "./pipeline.js";
import { blockScanSource, workgroupScanWgsl } from "./scan.js";

/**
 * Sparse grids as a list of active tiles. A 3D grid is cut into fixed-shape tiles of 64
 * cells (one workgroup's worth); a TileList compacts a per-tile mask into an ordered list --
 * `list[0]` is the count, the tile indices follow in ascending order -- and kernels then run
 * as SPARSE_GROUPS persistent workgroups looping over it, workgroup g taking tiles
 * g, g + SPARSE_GROUPS, ... (see `forEachListedTileWgsl`).
 *
 * A fixed workgroup count means no indirect dispatch (Dawn validates each one with a hidden
 * extra pass: +2.6 us per dispatch, measured) and no CPU readback of the count. Measured on a
 * 7-point stencil with 40% of tiles active (RTX 5000 Ada): 1.66M cells 14.3 -> 9.0 us per
 * pass, 2.88M cells 24.0 -> 15.2 us; 1600+ persistent workgroups match a direct dispatch of
 * exactly the active tiles.
 *
 * Tiles are 16x2x2 cells: a warp then reads whole 64-byte row segments. 4x4x4 tiles read
 * half-used 32-byte sectors and gave about half the speedup in GridPoissonSolver's sparse
 * solve.
 */
export type TileShape = readonly [number, number, number];
export const SPARSE_TILE: TileShape = [16, 2, 2];
export const SPARSE_GROUPS = 2048;
/** `tileCell`'s result for an invocation past the grid's edge. */
export const NO_CELL = 0xffffffff;

const SCAN_WG = 256;

/** Tile counts per axis for a grid of `dims` cells. */
export function tileDims(dims: readonly [number, number, number], shape: TileShape = SPARSE_TILE): [number, number, number] {
  return [0, 1, 2].map((a) => Math.ceil(dims[a]! / shape[a]!)) as [number, number, number];
}

/** WGSL tile geometry for a grid whose size is the vec3u expression `dims` (e.g. a uniform's
 * field):
 * - `tileDims() -> vec3u`
 * - `tileCellCoords(t, li) -> vec3u`: cell coords of invocation li of tile t (may lie past
 *   the grid's edge)
 * - `tileCell(t, li) -> u32`: that cell's linear index, or NO_CELL past the edge
 * - `tileOf(c: vec3u) -> u32`: the tile holding cell c */
export function tileWgsl(dims: string, [tx, ty, tz]: TileShape = SPARSE_TILE): string {
  return /* wgsl */ `
const TILE_SHAPE = vec3u(${tx}u, ${ty}u, ${tz}u);
fn tileDims() -> vec3u { return (${dims} + TILE_SHAPE - vec3u(1u)) / TILE_SHAPE; }
fn tileCellCoords(t: u32, li: u32) -> vec3u {
  let td = tileDims();
  return vec3u(t % td.x, (t / td.x) % td.y, t / (td.x * td.y)) * TILE_SHAPE + vec3u(li % ${tx}u, (li / ${tx}u) % ${ty}u, li / ${tx * ty}u);
}
fn tileCell(t: u32, li: u32) -> u32 {
  let d = ${dims};
  let c = tileCellCoords(t, li);
  if (any(c >= d)) { return ${NO_CELL}u; }
  return c.x + d.x * (c.y + d.y * c.z);
}
fn tileOf(c: vec3u) -> u32 {
  let td = tileDims();
  let t = c / TILE_SHAPE;
  return t.x + td.x * (t.y + td.y * t.z);
}`;
}

/** WGSL statements for a persistent workgroup's loop over a tile list, read through
 * `listAt(i: u32) -> u32` (a function the kernel defines). `body` runs once per listed tile
 * with `tile` (its index) in scope, plus the entry point's `wid` and `li` builtins, which the
 * kernel must declare. Dispatch the kernel as SPARSE_GROUPS workgroups. */
export function forEachListedTileWgsl(listAt: string, body: string): string {
  return `let tileCount = ${listAt}(0u);
  for (var w = wid.x; w < tileCount; w = w + ${SPARSE_GROUPS}u) {
    let tile = ${listAt}(1u + w);
${body}
  }`;
}

export interface TileListOptions {
  label: string;
  numTiles: number;
  /** Where the list goes: 1 + numTiles u32s. */
  list: BindingResource;
  /** The per-tile mask (numTiles u32s, nonzero = active) the list is built from. Omit to
   * have the TileList allocate it -- then `mark` must compute it. */
  mask?: BindingResource;
  /** Computes the mask inside the list's first pass (saving a dispatch): `wgsl` declares
   * bindings from 2 on, matched in order by `buffers`, and defines
   * `fn tileActive(t: u32) -> bool`. */
  mark?: { key: string; wgsl: string; buffers: BindingResource[] };
}

/** Builds an ordered tile list from a per-tile mask, all on the GPU: a count pass (with the
 * workgroup scan of scan.ts), a block scan, and a scatter -- three dispatches. */
export class TileList {
  readonly numTiles: number;
  private readonly owned: GPUBuffer[] = [];
  private readonly list: BindingResource;
  private readonly count: BoundKernel;
  private readonly blockScan: BoundKernel;
  private readonly scatter: BoundKernel;

  constructor(
    private readonly device: GPUDevice,
    private readonly pipelines: PipelineCache,
    options: TileListOptions,
  ) {
    const { label, numTiles, mark } = options;
    if (!options.mask && !mark) throw new Error(`${label}: TileList needs a mask or a mark.`);
    this.numTiles = numTiles;
    this.list = options.list;
    const own = (b: GPUBuffer) => (this.owned.push(b), b);
    const mask = options.mask ?? own(createStorageBuffer(device, numTiles * 4, 0, `${label}/mask`));
    const blockSums = own(createStorageBuffer(device, Math.ceil(numTiles / SCAN_WG) * 4, 0, `${label}/blockSums`));
    const bind = (key: string, src: string, buffers: BindingResource[]) => pipelines.bind(pipelines.getPipeline(`${label}/${key}`, src), buffers, `${label}/${key}`);

    const countSrc = `@group(0) @binding(0) var<storage, ${mark ? "read_write" : "read"}> mask: array<u32>;
@group(0) @binding(1) var<storage, read_write> blockSums: array<u32>;
${mark?.wgsl ?? ""}
${workgroupScanWgsl(SCAN_WG)}
@compute @workgroup_size(${SCAN_WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3u) {
  let t = gid.x;
  var on = 0u;
  if (t < ${numTiles}u) {
    ${mark ? "on = select(0u, 1u, tileActive(t));\n    mask[t] = on;" : "on = select(0u, 1u, mask[t] != 0u);"}
  }
  let s = workgroupExclusiveScan(li, on);
  if (li == 0u) { blockSums[wid.x] = s.y; }
}`;
    this.count = bind(`count${numTiles}/${mark?.key ?? "mask"}`, countSrc, [mask, blockSums, ...(mark?.buffers ?? [])]);
    this.blockScan = bind(`blockScan${numTiles}`, blockScanSource({ blockSize: SCAN_WG, totalIndex: 0, fixedCount: numTiles }), [blockSums, this.list]);
    this.scatter = bind(
      `scatter${numTiles}`,
      `@group(0) @binding(0) var<storage, read> mask: array<u32>;
@group(0) @binding(1) var<storage, read> blockSums: array<u32>;
@group(0) @binding(2) var<storage, read_write> list: array<u32>;
${workgroupScanWgsl(SCAN_WG)}
@compute @workgroup_size(${SCAN_WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3u) {
  let t = gid.x;
  var on = 0u;
  if (t < ${numTiles}u) { on = select(0u, 1u, mask[t] != 0u); }
  let s = workgroupExclusiveScan(li, on);
  if (on != 0u) { list[1u + blockSums[wid.x] + s.x] = t; }
}`,
      [mask, blockSums, this.list],
    );
  }

  /** Encodes the rebuild of the list from the mask (and `mark`, if given). */
  encode(pass: GPUComputePassEncoder): void {
    const blocks = Math.ceil(this.numTiles / SCAN_WG);
    this.pipelines.run(pass, this.count, blocks);
    this.pipelines.run(pass, this.blockScan, 1);
    this.pipelines.run(pass, this.scatter, blocks);
  }

  /** Writes a list of every tile (from the CPU, through the queue). */
  listAll(): void {
    const all = new Uint32Array(1 + this.numTiles);
    all[0] = this.numTiles;
    for (let t = 0; t < this.numTiles; t++) all[1 + t] = t;
    const { buffer, offset } = "buffer" in this.list ? { buffer: this.list.buffer, offset: this.list.offset ?? 0 } : { buffer: this.list, offset: 0 };
    this.device.queue.writeBuffer(buffer, offset, all);
  }

  destroy(): void {
    for (const b of this.owned.splice(0)) b.destroy();
  }
}
