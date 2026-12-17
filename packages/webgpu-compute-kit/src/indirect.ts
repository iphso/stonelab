import { MAX_WORKGROUPS_PER_DIMENSION } from "./dispatch.js";
import type { BoundKernel } from "./pipeline.js";

/** Bytes of one `dispatchWorkgroupsIndirect` argument record (x, y, z workgroup counts). */
export const INDIRECT_ARGS_BYTES = 12;

/**
 * WGSL for a one-invocation kernel that turns a GPU-side element count into indirect-dispatch
 * arguments for linear kernels (one invocation per element, folded as
 * `gid.x + gid.y * (num_workgroups.x * workgroupSize)`, the layout `runLinear` uses): one
 * argument record per entry of `workgroupSizes`, record i at byte offset
 * `i * INDIRECT_ARGS_BYTES`, each spread over x then y exactly as `computeDispatchGrid` does
 * on the CPU. A count of 0 still dispatches one workgroup (kernels bounds-check anyway).
 *
 * Bindings: 0 = `counts: array<u32>` (read_write), 1 = `args: array<u32>` (read_write,
 * 3 per record). The count is `counts[countIndex]`; with `maxCount` it is first clamped to
 * that and written back, so an append that overshot a buffer's capacity can't make later
 * kernels index past it. With `offsetIndex`, the count is `counts[countIndex] -
 * counts[offsetIndex]` (a range appended past an earlier count).
 */
export function linearIndirectArgsSource(options: { workgroupSizes: readonly number[]; countIndex?: number; offsetIndex?: number; maxCount?: number }): string {
  const slot = options.countIndex ?? 0;
  const read =
    options.maxCount !== undefined
      ? `  let total = min(counts[${slot}u], ${options.maxCount}u);
  counts[${slot}u] = total;`
      : `  let total = counts[${slot}u];`;
  const count = options.offsetIndex !== undefined ? `total - min(counts[${options.offsetIndex}u], total)` : "total";
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> counts: array<u32>;
@group(0) @binding(1) var<storage, read_write> args: array<u32>;
fn record(i: u32, count: u32, size: u32) {
  let groups = max((count + size - 1u) / size, 1u);
  let x = min(groups, ${MAX_WORKGROUPS_PER_DIMENSION}u);
  args[3u * i] = x;
  args[3u * i + 1u] = (groups + x - 1u) / x;
  args[3u * i + 2u] = 1u;
}
@compute @workgroup_size(1)
fn main() {
${read}
  let count = ${count};
${options.workgroupSizes.map((size, i) => `  record(${i}u, count, ${size}u);`).join("\n")}
}
`;
}

/** Records an indirect dispatch of a pre-bound kernel, its workgroup counts read from
 * `args` at `offset` (e.g. written by a `linearIndirectArgsSource` kernel). The buffer needs
 * INDIRECT usage. Dawn validates indirect arguments with an extra hidden pass per dispatch
 * (+2.6 us each, measured), so this pays off for dispatches whose size is only known on the
 * GPU, not as a general early exit. */
export function runIndirect(pass: GPUComputePassEncoder, kernel: BoundKernel, args: GPUBuffer, offset: number = 0): void {
  pass.setPipeline(kernel.pipeline);
  pass.setBindGroup(0, kernel.bindGroup);
  pass.dispatchWorkgroupsIndirect(args, offset);
}
