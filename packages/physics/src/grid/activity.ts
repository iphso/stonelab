// Sparse simulation on a dense allocation: the grid is cut into ACTIVITY_BLOCK^3 blocks, each
// with an activity count in a u32 buffer (one per block). A solver keeps it up to date:
//   >= 2  active: simulate normally
//   == 1  settling: this step writes the quiet state (ambient scalars, still air) into every
//         field and scratch buffer of the block, so that when it is inactive it reads as
//         ambient to anything tracing into it
//   == 0  inactive: kernels return at once -- no reads, no writes
// A block goes active when anything interesting is in or near it, and counts down to 0 over
// a few steps once it is quiet, so blocks don't flicker.
import type { Grid } from "./grid.js";

export const ACTIVITY_BLOCK = 8;

/** Blocks per axis. */
export function activityDims(grid: Grid): [number, number, number] {
  return grid.dims.map((n) => Math.ceil(n / ACTIVITY_BLOCK)) as [number, number, number];
}

export function activityBlocks(grid: Grid): number {
  const [a, b, c] = activityDims(grid);
  return a * b * c;
}

/**
 * WGSL over a `var<storage> actv: array<u32>` (`active` is reserved in WGSL) the kernel binds itself (needs gridWgsl):
 *   ACT_DIMS (vec3i), blockIndex(c: vec3i) -> u32 (c clamped into the grid),
 *   cellActivity(c) -> u32, faceActivity(axis, f) -> u32 (the more active of the face's two cells)
 */
export function activityWgsl(grid: Grid): string {
  const [bx, by, bz] = activityDims(grid);
  return /* wgsl */ `
const ACT_BLOCK = ${ACTIVITY_BLOCK};
const ACT_DIMS = vec3i(${bx}, ${by}, ${bz});
fn blockIndex(c: vec3i) -> u32 {
  let b = clamp(c, vec3i(0), DIMS - 1) / ACT_BLOCK;
  return u32(b.x + ACT_DIMS.x * (b.y + ACT_DIMS.y * b.z));
}
fn cellActivity(c: vec3i) -> u32 { return actv[blockIndex(c)]; }
fn faceActivity(axis: u32, f: vec3i) -> u32 {
  var lo = f;
  lo[axis] = lo[axis] - 1;
  return max(actv[blockIndex(lo)], actv[blockIndex(f)]);
}
`;
}
