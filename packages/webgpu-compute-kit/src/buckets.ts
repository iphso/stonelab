import { createStorageBuffer } from "./buffers.js";
import { computeDispatchGrid } from "./dispatch.js";
import type { BindingResource, BoundKernel, PipelineCache } from "./pipeline.js";
import { runIndirect } from "./indirect.js";
import { blockScanSource, workgroupScanWgsl } from "./scan.js";
import { kernelModule } from "./kernel.js";

/**
 * Items (particles, say) grouped by an integer key (the grid tile each sits in), all on the
 * GPU: a counting sort of item indices. After `encode`, bucket b's items are
 * `items[bucketFirst(b) .. bucketFirst(b) + count[b])`, in no particular order within the
 * bucket. Item data never moves -- only an index list is built -- so anything indexed by item
 * stays put.
 *
 * The point is scatter -> gather. A kernel run as one workgroup per bucket (see
 * `bucketListWgsl`, `dispatchBuckets`) can stage everything its bucket's items touch in
 * workgroup memory: in Tide, particle-to-grid deposits into a tile's faces summed there and
 * flushed once (48 global atomics per particle -> one per touched face: P2G 2.2-2.9x
 * faster), and the render splat the same way.
 *
 * Three passes (four dispatches):
 *   - count: each item's rank within its bucket. Neighbouring items mostly share a bucket
 *     (particles seeded cell by cell), so a global atomic per item would serialize on one
 *     counter; a workgroup first counts in a small table in workgroup memory (slot = key mod
 *     COUNT_SLOTS, claimed by the first key to get there) and adds each slot's total to the
 *     bucket's count once -- the count pass went 0.39 -> 0.10 ms for 2.8M particles. Items
 *     whose slot another key claimed count globally.
 *   - scan: bucket starts (a workgroup scan per block of buckets, then the block sums).
 *   - scatter: items[start of its bucket + rank] = item.
 *   - sort (option `sorted`): each bucket's item list put in ascending item order, so the
 *     result is deterministic. See `sortedPass` for the cost and why the count pass can't
 *     give a stable order itself.
 */

/** Items per count (and scatter) workgroup: the workgroup size `encodeIndirect`'s argument
 * record must be built for. */
export const BUCKETS_ITEM_WORKGROUP = 256;
const COUNT_WG = BUCKETS_ITEM_WORKGROUP;
const COUNT_SLOTS = 16;
const SCAN_WG = 256;
const SCATTER_WG = BUCKETS_ITEM_WORKGROUP;
const SORT_WG = 256;
/** Items of one bucket the sort pass stages in workgroup memory (8 KB; the guaranteed
 * minimum is 16 KB). Bigger buckets are sorted from global memory, correctly but slower. */
export const BUCKETS_SORT_STAGED = 2048;

export interface BucketsOptions {
  label: string;
  numBuckets: number;
  /** The most items `encode` will ever be given (sizes the per-item buffers). */
  capacity: number;
  /**
   * How items map to buckets: WGSL declaring its own bindings (from 0 up, in `buffers`
   * order) and defining `fn bucketOf(i: u32) -> u32` (< numBuckets) and
   * `fn itemCount() -> u32` (items with i >= itemCount() are skipped -- read a live count
   * from a uniform, or return a constant). `id` keys the compiled pipelines.
   */
  key: { id: string; wgsl: string; buffers: readonly BindingResource[] };
  /**
   * Put every bucket's items in ascending item order (one more dispatch, one workgroup per
   * bucket), so the lists are the same whatever order the atomics of the count pass landed
   * in -- a kernel consuming them in list order then has a deterministic input. Without it a
   * bucket's order differs run to run.
   *
   * Cost: a bitonic sort in workgroup memory for buckets of up to `BUCKETS_SORT_STAGED`
   * items, a rank-by-counting sort from global memory (n^2 / 256 reads per thread) beyond.
   * Measured on 2.8M items (RTX 5000 Ada, shared with other jobs): the four
   * bucketing dispatches take 0.045 ms; the sort adds 0.19 ms at 1000 items per bucket and
   * 0.30 ms at 100 (28k workgroups). Buckets beyond the staged size are much slower (n^2). The count pass itself
   * can't give a stable order cheaply: ranks come from a global atomicAdd per (workgroup,
   * bucket), and making those stable needs either a buckets x workgroups offset table or a
   * scan per distinct key per workgroup.
   */
  sorted?: boolean;
}

/** The next free binding number after those `wgsl` declares. */
function nextBinding(wgsl: string): number {
  return Math.max(-1, ...[...wgsl.matchAll(/@binding\((\d+)\)/g)].map((m) => Number(m[1]))) + 1;
}

/**
 * WGSL for a kernel reading Buckets' lists, bound at `first` .. `first + 3` (`lists`, in
 * order):
 * - `bucketCount[b]`, and `bucketFirst(b) -> u32`: where bucket b's items start in
 *   `bucketItems`;
 * - `bucketWorkgroupBegin(b, li) -> u32`: for a kernel run as one workgroup per bucket.
 *   Every invocation calls it, in uniform control flow; it returns the bucket's item count
 *   (workgroup-uniform, so `if (n == 0u) { return; }` may precede barriers) and leaves
 *   bucketFirst(b) in the workgroup variable `bucketBase`. b >= numBuckets counts as empty.
 */
export function bucketListWgsl(first: number, numBuckets: number): string {
  return /* wgsl */ `
@group(0) @binding(${first}) var<storage, read> bucketCount: array<u32>;
@group(0) @binding(${first + 1}) var<storage, read> bucketStart: array<u32>;
@group(0) @binding(${first + 2}) var<storage, read> bucketBlockSums: array<u32>;
@group(0) @binding(${first + 3}) var<storage, read> bucketItems: array<u32>;
${bucketListFunctions(numBuckets)}`;
}

function bucketListFunctions(numBuckets: number): string {
  return /* wgsl */ `fn bucketFirst(b: u32) -> u32 { return bucketBlockSums[b / ${SCAN_WG}u] + bucketStart[b]; }
var<workgroup> bucketBase: u32;
var<workgroup> bucketSize: u32;
fn bucketWorkgroupBegin(b: u32, li: u32) -> u32 {
  if (li == 0u) {
    var n = 0u;
    if (b < ${numBuckets}u) {
      n = bucketCount[b];
      bucketBase = bucketFirst(b);
    }
    bucketSize = n;
  }
  return workgroupUniformLoad(&bucketSize);
}`;
}

/** bucketListWgsl as a kernel module (for `defineKernel`'s `uses`): the same functions, with
 * the four lists as named bindings -- bind them with `Buckets.listResources`. */
export function bucketListModule(numBuckets: number) {
  return kernelModule({
    label: `bucket list (${numBuckets} buckets)`,
    bindings: {
      bucketCount: { storage: "array<u32>" },
      bucketStart: { storage: "array<u32>" },
      bucketBlockSums: { storage: "array<u32>" },
      bucketItems: { storage: "array<u32>" },
    },
    wgsl: bucketListFunctions(numBuckets),
  });
}

/** WGSL of the sort pass: one workgroup per bucket. A bucket of up to `BUCKETS_SORT_STAGED`
 * items is bitonic-sorted in workgroup memory (padded with 0xffffffff to a power of two);
 * a larger one is ranked by counting from global memory (n^2 / 256 reads per thread) through
 * the scratch buffer. Items are unique indices, so either way the result is the ascending
 * item list. Bindings: 0 count, 1 start, 2 blockSums, 3 items (read_write), 4 scratch
 * (read_write, `capacity` entries). */
export function sortedPass(numBuckets: number): string {
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> bucketCount: array<u32>;
@group(0) @binding(1) var<storage, read> bucketStart: array<u32>;
@group(0) @binding(2) var<storage, read> bucketBlockSums: array<u32>;
@group(0) @binding(3) var<storage, read_write> bucketItems: array<u32>;
@group(0) @binding(4) var<storage, read_write> sortScratch: array<u32>;
${bucketListFunctions(numBuckets)}
var<workgroup> staged: array<u32, ${BUCKETS_SORT_STAGED}>;
@compute @workgroup_size(${SORT_WG})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let b = wid.x + wid.y * nwg.x;
  let n = bucketWorkgroupBegin(b, li);
  if (n <= 1u) { return; }
  let base = bucketBase;
  if (n <= ${BUCKETS_SORT_STAGED}u) {
    var m = 1u;
    while (m < n) { m = m << 1u; }
    for (var k = li; k < m; k = k + ${SORT_WG}u) { staged[k] = select(0xffffffffu, bucketItems[base + k], k < n); }
    workgroupBarrier();
    for (var size = 2u; size <= m; size = size << 1u) {
      for (var stride = size >> 1u; stride > 0u; stride = stride >> 1u) {
        for (var t = li; t < m / 2u; t = t + ${SORT_WG}u) {
          let i = ((t & ~(stride - 1u)) << 1u) | (t & (stride - 1u));
          let j = i + stride;
          let ascending = (i & size) == 0u;
          let lo = staged[i];
          let hi = staged[j];
          if ((lo > hi) == ascending) {
            staged[i] = hi;
            staged[j] = lo;
          }
        }
        workgroupBarrier();
      }
    }
    for (var k = li; k < n; k = k + ${SORT_WG}u) { bucketItems[base + k] = staged[k]; }
    return;
  }
  for (var p = li; p < n; p = p + ${SORT_WG}u) {
    let item = bucketItems[base + p];
    var rank = 0u;
    for (var q = 0u; q < n; q = q + 1u) { rank = rank + select(0u, 1u, bucketItems[base + q] < item); }
    sortScratch[base + rank] = item;
  }
  storageBarrier();
  workgroupBarrier();
  for (var p = li; p < n; p = p + ${SORT_WG}u) { bucketItems[base + p] = sortScratch[base + p]; }
}`;
}

export class Buckets {
  readonly numBuckets: number;
  readonly capacity: number;
  /** count, start, blockSums, items: the bindings bucketListWgsl declares, in order. */
  readonly lists: readonly GPUBuffer[];
  /** The same lists by bucketListModule's binding names, to spread into a kernel's `bind`. */
  readonly listResources: { bucketCount: GPUBuffer; bucketStart: GPUBuffer; bucketBlockSums: GPUBuffer; bucketItems: GPUBuffer };
  private readonly countBuffer: GPUBuffer;
  private readonly owned: GPUBuffer[];
  private readonly count: BoundKernel;
  private readonly scan: BoundKernel;
  private readonly blockScan: BoundKernel;
  private readonly scatter: BoundKernel;
  private readonly sort: BoundKernel | null;
  readonly sorted: boolean;

  constructor(
    device: GPUDevice,
    private readonly pipelines: PipelineCache,
    options: BucketsOptions,
  ) {
    const { label, numBuckets, capacity, key } = options;
    this.numBuckets = numBuckets;
    this.capacity = capacity;
    this.sorted = options.sorted ?? false;
    const buf = (n: number, name: string) => createStorageBuffer(device, Math.max(n, 4) * 4, 0, `${label}/${name}`);
    const count = (this.countBuffer = buf(numBuckets, "count"));
    const start = buf(numBuckets, "start");
    const blockSums = buf(Math.ceil(numBuckets / SCAN_WG), "blockSums");
    const total = buf(4, "total");
    const rank = buf(capacity, "rank");
    const items = buf(capacity, "items");
    this.owned = [count, start, blockSums, total, rank, items];
    this.lists = [count, start, blockSums, items];
    this.listResources = { bucketCount: count, bucketStart: start, bucketBlockSums: blockSums, bucketItems: items };

    const k = nextBinding(key.wgsl);
    const bind = (name: string, src: string, buffers: readonly BindingResource[]) =>
      pipelines.bind(pipelines.getPipeline(`${label}/${name}`, src), buffers, `${label}/${name}`);
    this.count = bind(
      `count/${key.id}`,
      `${key.wgsl}
@group(0) @binding(${k}) var<storage, read_write> bucketCountAtomic: array<atomic<u32>>;
@group(0) @binding(${k + 1}) var<storage, read_write> bucketRank: array<u32>;
const EMPTY = 0xffffffffu;
var<workgroup> slotKey: array<atomic<u32>, ${COUNT_SLOTS}>;
var<workgroup> slotCount: array<atomic<u32>, ${COUNT_SLOTS}>;
var<workgroup> slotBase: array<u32, ${COUNT_SLOTS}>;
@compute @workgroup_size(${COUNT_WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let i = gid.x + gid.y * nwg.x * ${COUNT_WG}u;
  if (li < ${COUNT_SLOTS}u) {
    atomicStore(&slotKey[li], EMPTY);
    atomicStore(&slotCount[li], 0u);
  }
  workgroupBarrier();
  let live = i < itemCount();
  var b = 0u;
  var slot = EMPTY;
  var inSlot = 0u;
  if (live) {
    b = bucketOf(i);
    let s = b % ${COUNT_SLOTS}u;
    let claimed = atomicCompareExchangeWeak(&slotKey[s], EMPTY, b);
    // A weak exchange may fail spuriously; the old value still tells whether the slot is b's.
    if (claimed.exchanged || claimed.old_value == b) {
      slot = s;
      inSlot = atomicAdd(&slotCount[s], 1u);
    }
  }
  workgroupBarrier();
  if (li < ${COUNT_SLOTS}u) {
    let owner = atomicLoad(&slotKey[li]);
    let n = atomicLoad(&slotCount[li]);
    if (owner != EMPTY && n > 0u) { slotBase[li] = atomicAdd(&bucketCountAtomic[owner], n); }
  }
  workgroupBarrier();
  if (!live) { return; }
  if (slot != EMPTY) {
    bucketRank[i] = slotBase[slot] + inSlot;
  } else {
    bucketRank[i] = atomicAdd(&bucketCountAtomic[b], 1u);
  }
}`,
      [...key.buffers, count, rank],
    );
    this.scan = bind(
      `scan${numBuckets}`,
      `@group(0) @binding(0) var<storage, read> bucketCount: array<u32>;
@group(0) @binding(1) var<storage, read_write> bucketStart: array<u32>;
@group(0) @binding(2) var<storage, read_write> bucketBlockSums: array<u32>;
${workgroupScanWgsl(SCAN_WG)}
@compute @workgroup_size(${SCAN_WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3u) {
  let b = gid.x;
  var n = 0u;
  if (b < ${numBuckets}u) { n = bucketCount[b]; }
  let s = workgroupExclusiveScan(li, n);
  if (b < ${numBuckets}u) { bucketStart[b] = s.x; }
  if (li == 0u) { bucketBlockSums[wid.x] = s.y; }
}`,
      [count, start, blockSums],
    );
    this.blockScan = bind(`blockScan${numBuckets}`, blockScanSource({ blockSize: SCAN_WG, totalIndex: 0, fixedCount: numBuckets }), [blockSums, total]);
    this.scatter = bind(
      `scatter${numBuckets}/${key.id}`,
      `${key.wgsl}
@group(0) @binding(${k}) var<storage, read> bucketRank: array<u32>;
@group(0) @binding(${k + 1}) var<storage, read> bucketStart: array<u32>;
@group(0) @binding(${k + 2}) var<storage, read> bucketBlockSums: array<u32>;
@group(0) @binding(${k + 3}) var<storage, read_write> bucketItems: array<u32>;
@compute @workgroup_size(${SCATTER_WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let i = gid.x + gid.y * nwg.x * ${SCATTER_WG}u;
  if (i >= itemCount()) { return; }
  let b = bucketOf(i);
  bucketItems[bucketBlockSums[b / ${SCAN_WG}u] + bucketStart[b] + bucketRank[i]] = i;
}`,
      [...key.buffers, rank, start, blockSums, items],
    );
    // The rank list is free after scatter: the sort uses it as its scratch copy.
    this.sort = this.sorted ? bind(`sort${numBuckets}`, sortedPass(numBuckets), [count, start, blockSums, items, rank]) : null;
  }

  private encodeSort(pass: GPUComputePassEncoder): void {
    if (this.sort) this.dispatchBuckets(pass, this.sort);
  }

  /** Encode before the pass that runs `encode`: counts start from zero. */
  clear(encoder: GPUCommandEncoder): void {
    encoder.clearBuffer(this.countBuffer);
  }

  /** Rebuilds the buckets. `items`: an upper bound on itemCount() (sizes the dispatches). */
  encode(pass: GPUComputePassEncoder, items: number): void {
    if (items > this.capacity) throw new Error(`Buckets: ${items} items exceed the capacity of ${this.capacity}.`);
    const pc = this.pipelines;
    pc.runLinear(pass, this.count, items, COUNT_WG);
    pc.run(pass, this.scan, Math.ceil(this.numBuckets / SCAN_WG));
    pc.run(pass, this.blockScan, 1);
    pc.runLinear(pass, this.scatter, items, SCATTER_WG);
    this.encodeSort(pass);
  }

  /** `encode` with the item count only known on the GPU: `args` at `offset` holds an
   * indirect-dispatch record for BUCKETS_ITEM_WORKGROUP-sized workgroups over the items (see
   * linearIndirectArgsSource); itemCount() must not exceed the capacity. */
  encodeIndirect(pass: GPUComputePassEncoder, args: GPUBuffer, offset = 0): void {
    runIndirect(pass, this.count, args, offset);
    this.pipelines.run(pass, this.scan, Math.ceil(this.numBuckets / SCAN_WG));
    this.pipelines.run(pass, this.blockScan, 1);
    runIndirect(pass, this.scatter, args, offset);
    this.encodeSort(pass);
  }

  /** Dispatches a bucketListWgsl kernel as one workgroup per bucket (workgroup b = wid.x +
   * wid.y * num_workgroups.x). */
  dispatchBuckets(pass: GPUComputePassEncoder, kernel: BoundKernel): void {
    const grid = computeDispatchGrid(this.numBuckets)!;
    this.pipelines.run(pass, kernel, grid.x, grid.y);
  }

  destroy(): void {
    for (const b of this.owned.splice(0)) b.destroy();
  }
}
