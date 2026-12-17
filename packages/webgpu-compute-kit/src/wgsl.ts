/** Reusable WGSL snippets. Each is a generator (not a fixed string) because WGSL has no
 * way to pass a pointer to a storage-buffer element into a function without the
 * `unrestricted_pointer_parameters` language extension -- so a helper that does an
 * atomic read-modify-write has to name its module-scope buffer directly. */

/** Float atomic add, which WGSL lacks natively: a compare-exchange loop over the f32's bit
 * pattern stored in an `atomic<u32>`. Exact (it's a real f32 add, not a fixed-point
 * approximation) and has no range limit; costs retries under heavy contention. The buffer
 * must be declared `var<storage, read_write> <buffer>: array<atomic<u32>>` and holds f32
 * bit patterns -- zero-filling it gives 0.0, and it can be re-bound elsewhere as
 * `array<f32>` to read the result. */
export function atomicAddF32(buffer: string, fnName: string = `${buffer}AtomicAdd`): string {
  return `
fn ${fnName}(index: u32, value: f32) {
  var old = atomicLoad(&${buffer}[index]);
  loop {
    let desired = bitcast<u32>(bitcast<f32>(old) + value);
    let result = atomicCompareExchangeWeak(&${buffer}[index], old, desired);
    if (result.exchanged) { break; }
    old = result.old_value;
  }
}
`;
}

/** A fast, well-distributed 32-bit integer hash (PCG-style output permutation), for
 * per-invocation random numbers seeded from (element index, step, seed) -- no state
 * buffer needed. `rand01(seed)` maps to [0, 1). */
export const HASH_WGSL = `
fn pcgHash(input: u32) -> u32 {
  let state = input * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}
fn rand01(seed: u32) -> f32 {
  return f32(pcgHash(seed) >> 8u) * (1.0 / 16777216.0);
}
`;
