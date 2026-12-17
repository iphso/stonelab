export const MAX_WORKGROUPS_PER_DIMENSION = 65535;

/**
 * Picks (x, y) workgroup-dispatch counts for `totalWorkgroups`, maxing out x first.
 * Correct for any shader that folds its linear element index as
 * `gid.x + gid.y * (num_workgroups.x * workgroupSize)` and bounds-checks against the real
 * element count -- so invocations beyond it are safe no-ops. Returns null if even a full
 * 65535x65535 grid isn't enough (needed only for genuinely enormous dispatches).
 */
export function computeDispatchGrid(totalWorkgroups: number): { x: number; y: number } | null {
  if (totalWorkgroups <= MAX_WORKGROUPS_PER_DIMENSION) {
    return { x: totalWorkgroups, y: 1 };
  }
  const x = MAX_WORKGROUPS_PER_DIMENSION;
  const y = Math.ceil(totalWorkgroups / x);
  return y <= MAX_WORKGROUPS_PER_DIMENSION ? { x, y } : null;
}
