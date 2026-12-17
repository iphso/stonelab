/**
 * Building blocks for stable (order-preserving) stream compaction and appends on the GPU:
 *
 *   1. A per-element kernel computes each element's output count (0/1 for a filter, or k for
 *      an expansion), takes its workgroup's total with `workgroupExclusiveScan`, and has
 *      invocation 0 write it to `blockSums[workgroup]`.
 *   2. `blockScanSource` turns blockSums into exclusive offsets (one workgroup) and writes the
 *      grand total.
 *   3. A second per-element kernel recomputes its count, scans again within the workgroup,
 *      and writes its outputs at `blockSums[workgroup] + its exclusive prefix`.
 *
 * Unlike appending with atomicAdd, outputs keep the inputs' order -- which matters when that
 * order carries memory locality (particles seeded cell by cell: scrambling them made a
 * particle-to-grid gather 3-4x slower in Tide), and it makes the result deterministic.
 */

/** WGSL: `fn workgroupExclusiveScan(li: u32, value: u32) -> vec2u` returning (exclusive
 * prefix within the workgroup, workgroup total). Every invocation of the workgroup must call
 * it (it has barriers), in uniform control flow. `workgroupSize` must match the kernel's. */
export function workgroupScanWgsl(workgroupSize: number): string {
  return /* wgsl */ `
var<workgroup> scanTmp: array<u32, ${workgroupSize}>;
fn workgroupExclusiveScan(li: u32, value: u32) -> vec2u {
  scanTmp[li] = value;
  workgroupBarrier();
  for (var offset = 1u; offset < ${workgroupSize}u; offset = offset << 1u) {
    var t = 0u;
    if (li >= offset) { t = scanTmp[li - offset]; }
    workgroupBarrier();
    scanTmp[li] = scanTmp[li] + t;
    workgroupBarrier();
  }
  let inclusive = scanTmp[li];
  let total = scanTmp[${workgroupSize - 1}u];
  workgroupBarrier();
  return vec2u(inclusive - value, total);
}
`;
}

/**
 * WGSL for one 256-invocation workgroup that exclusive-scans `blockSums` in place and writes
 * the grand total to `counts[totalIndex]`. The number of blocks is either fixed or derived on
 * the GPU from an element count, `ceil(counts[countIndex] / blockSize)`.
 *
 * Bindings: 0 = `blockSums: array<u32>` (read_write), 1 = `counts: array<u32>` (read_write).
 * Each invocation scans a contiguous chunk serially, so this suits up to ~10^5 blocks.
 */
export function blockScanSource(options: { blockSize: number; totalIndex: number; countIndex?: number; fixedCount?: number }): string {
  const blocks =
    options.fixedCount !== undefined
      ? `${Math.ceil(options.fixedCount / options.blockSize)}u`
      : `(counts[${options.countIndex ?? 0}u] + ${options.blockSize - 1}u) / ${options.blockSize}u`;
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> blockSums: array<u32>;
@group(0) @binding(1) var<storage, read_write> counts: array<u32>;
${workgroupScanWgsl(256)}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  let n = ${blocks};
  let chunk = (n + 255u) / 256u;
  let start = min(li * chunk, n);
  let end = min(start + chunk, n);
  var sum = 0u;
  for (var i = start; i < end; i = i + 1u) { sum = sum + blockSums[i]; }
  let scanned = workgroupExclusiveScan(li, sum);
  var running = scanned.x;
  for (var i = start; i < end; i = i + 1u) {
    let v = blockSums[i];
    blockSums[i] = running;
    running = running + v;
  }
  if (li == 0u) { counts[${options.totalIndex}u] = scanned.y; }
}
`;
}
