import { createStorageBuffer } from "./buffers.js";

/** How many copies of each pooled resource to keep alive and rotate through, instead of
 * allocating-then-immediately-destroying a fresh buffer on every call -- the fix for real
 * GC pauses from sustained per-frame GPUBuffer/bind-group allocation pressure at up to
 * 60fps (confirmed via Chrome DevTools Performance: GC surges correlated with dropped
 * frames). Must be large enough that, by the time a slot's generation comes back around,
 * the GPU has had a real chance to finish with its previous occupant -- see
 * acquireGenerationSlot/releaseGenerationSlot. Depth 1 disables rotation entirely: every
 * call reuses the one slot, serialized against the GPU's completion signal via
 * acquireGenerationSlot -- the right trade for a memory-constrained device. */
export const DEFAULT_BUFFER_POOL_DEPTH = 3;

/** Buffers at least this big bypass the pool and are allocated fresh each call -- letting
 * the WebGPU driver recycle their VRAM at the OS/driver level instead of holding
 * `depth` live copies of a large buffer pinned in the pool indefinitely. A threshold of 0
 * frees every buffer through the fresh-allocation path -- the minimum-memory setting. */
export const DEFAULT_POOL_SIZE_THRESHOLD = 1024 * 1024; // 1 MB

/** Persists across every call sharing it. `pools` is keyed by an opaque caller-chosen
 * resource key (e.g. "nodeName::callIndex" for a graph-structured caller, or
 * "step::field" for a fixed physics-solver loop) -- each entry a fixed-size ring of
 * `depth` slots, lazily allocated on first use so a resource's first `depth` distinct
 * generations warm the ring gradually instead of all at once. */
export interface BufferPoolState {
  pools: Map<string, (GPUBuffer | null)[]>;
  callGeneration: number;
  confirmedGeneration: number;
  /** Ring depth for this pool. A memory-constrained caller can lower it to 1 (no
   * rotation). Lives here rather than as a module const so two independent pools in one
   * page can pick different trade-offs. */
  depth: number;
  /** Per-pool copy of the pool/fresh-allocation byte threshold. */
  sizeThreshold: number;
}

export interface BufferPoolOptions {
  /** Ring depth (>=1). Omit for DEFAULT_BUFFER_POOL_DEPTH. */
  depth?: number;
  /** Pool byte threshold (>=0). Omit for DEFAULT_POOL_SIZE_THRESHOLD. */
  sizeThreshold?: number;
}

export function createBufferPoolState(options: BufferPoolOptions = {}): BufferPoolState {
  return {
    pools: new Map(),
    callGeneration: 0,
    confirmedGeneration: -1,
    depth: Math.max(1, options.depth ?? DEFAULT_BUFFER_POOL_DEPTH),
    sizeThreshold: Math.max(0, options.sizeThreshold ?? DEFAULT_POOL_SIZE_THRESHOLD),
  };
}

/** Call once, before dispatching anything, from every entry point that shares this pool.
 * WebGPU has no per-resource fence -- the only completion signal at all is
 * `onSubmittedWorkDone()`, which carries a real, measured latency (~30ms in at least one
 * major browser's implementation) independent of how much GPU work is actually involved.
 * This must never let a call reuse a pooled slot before its previous occupant's GPU work
 * has actually finished, without paying that latency on literally every call (which would
 * undo the whole point of pooling). Usually resolves immediately: `confirmedGeneration` is
 * kept caught up asynchronously by `releaseGenerationSlot`, so by the time a slot's
 * generation comes back around (`depth` calls later) it has very likely already been
 * confirmed without this needing to await anything. Only actually awaits when the caller
 * is submitting faster than the GPU + its completion-notification latency can keep up
 * with. */
export async function acquireGenerationSlot(device: GPUDevice, pool: BufferPoolState): Promise<void> {
  const reuseGeneration = pool.callGeneration - pool.depth;
  if (reuseGeneration >= 0 && pool.confirmedGeneration < reuseGeneration) {
    await device.queue.onSubmittedWorkDone();
    pool.confirmedGeneration = pool.callGeneration - 1;
  }
}

/** Call once, right after submit, from the same caller as acquireGenerationSlot. Advances
 * `callGeneration` for whichever call comes next, and -- not awaited here, on purpose --
 * kicks off tracking for when *this* call's own GPU work actually completes, so a future
 * `acquireGenerationSlot` call `depth` generations from now finds `confirmedGeneration`
 * already caught up rather than needing to wait. */
export function releaseGenerationSlot(device: GPUDevice, pool: BufferPoolState): void {
  const myGeneration = pool.callGeneration;
  pool.callGeneration = myGeneration + 1;
  void device.queue.onSubmittedWorkDone().then(() => {
    pool.confirmedGeneration = Math.max(pool.confirmedGeneration, myGeneration);
  });
}

/** A fixed-depth ring-buffer pool keyed by an opaque, caller-chosen `resourceKey`. Reuse
 * safety across calls is the caller's job, via acquireGenerationSlot/releaseGenerationSlot
 * bracketing each call that touches this pool -- by the time `acquire` runs, it's already
 * safe to hand back whichever slot `state.callGeneration % state.depth` points at. */
export class BufferPool {
  constructor(
    private readonly device: GPUDevice,
    private readonly state: BufferPoolState,
  ) {}

  /** Returns the current generation's slot for `resourceKey`, sized to `byteLength` on
   * first use and reused forever after -- safe only if the same key always requests the
   * same size (checked: a larger request throws; true for a caller whose resource shapes are static per key, e.g. a fixed
   * simulation grid or a static-shape compute graph). Buffers >= the pool's
   * `sizeThreshold` bypass pooling and are allocated fresh; the caller owns freeing those. */
  acquire(resourceKey: string, byteLength: number): GPUBuffer {
    if (byteLength >= this.state.sizeThreshold) {
      return createStorageBuffer(this.device, byteLength);
    }
    let slots = this.state.pools.get(resourceKey);
    if (!slots) {
      slots = new Array<GPUBuffer | null>(this.state.depth).fill(null);
      this.state.pools.set(resourceKey, slots);
    }
    const slotIndex = this.state.callGeneration % this.state.depth;
    let buffer = slots[slotIndex];
    if (!buffer) {
      buffer = createStorageBuffer(this.device, byteLength);
      slots[slotIndex] = buffer;
    } else if (buffer.size < byteLength) {
      throw new Error(`BufferPool: "${resourceKey}" was first acquired at ${buffer.size} bytes, now ${byteLength} -- a key must always request the same size.`);
    }
    return buffer;
  }

  /** Every currently-allocated pooled buffer, across all keys -- for a caller that needs
   * to know which buffers must never be destroyed by an external cleanup pass (they
   * persist by design). */
  liveBuffers(): GPUBuffer[] {
    const buffers: GPUBuffer[] = [];
    for (const slots of this.state.pools.values()) {
      for (const buffer of slots) {
        if (buffer) buffers.push(buffer);
      }
    }
    return buffers;
  }
}
