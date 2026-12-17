import { describe, expect, it } from "vitest";
import { createMockDevice } from "./mock-gpu.js";
import { BufferPool, acquireGenerationSlot, createBufferPoolState, releaseGenerationSlot } from "../src/pool.js";

describe("BufferPool", () => {
  it("returns the same buffer for the same key within one generation", () => {
    const { device } = createMockDevice();
    const state = createBufferPoolState({ depth: 3 });
    const pool = new BufferPool(device, state);
    const a = pool.acquire("field:temperature", 64);
    const b = pool.acquire("field:temperature", 64);
    expect(a).toBe(b);
  });

  it("rotates through `depth` distinct buffers as the generation advances, then reuses them", async () => {
    const { device } = createMockDevice();
    const state = createBufferPoolState({ depth: 3 });
    const pool = new BufferPool(device, state);

    const seen: unknown[] = [];
    for (let gen = 0; gen < 6; gen++) {
      await acquireGenerationSlot(device, state);
      seen.push(pool.acquire("field:temperature", 64));
      releaseGenerationSlot(device, state);
    }

    // Depth 3: generation 3 should reuse generation 0's buffer object, etc.
    expect(seen[3]).toBe(seen[0]);
    expect(seen[4]).toBe(seen[1]);
    expect(seen[5]).toBe(seen[2]);
    // But the three ring slots themselves are distinct objects.
    expect(new Set(seen.slice(0, 3)).size).toBe(3);
  });

  it("throws when a key asks for more than its first size", () => {
    const { device } = createMockDevice();
    const pool = new BufferPool(device, createBufferPoolState({ depth: 1 }));
    pool.acquire("k", 64);
    expect(pool.acquire("k", 32).size).toBe(64);
    expect(() => pool.acquire("k", 128)).toThrow(/same size/);
  });

  it("bypasses the pool for buffers at or above sizeThreshold", () => {
    const { device } = createMockDevice();
    const state = createBufferPoolState({ depth: 3, sizeThreshold: 1024 });
    const pool = new BufferPool(device, state);
    const a = pool.acquire("large", 2048);
    const b = pool.acquire("large", 2048);
    expect(a).not.toBe(b);
    expect(pool.liveBuffers()).toHaveLength(0);
  });

  it("depth 1 disables rotation entirely", async () => {
    const { device } = createMockDevice();
    const state = createBufferPoolState({ depth: 1 });
    const pool = new BufferPool(device, state);
    const seen: unknown[] = [];
    for (let gen = 0; gen < 4; gen++) {
      await acquireGenerationSlot(device, state);
      seen.push(pool.acquire("field:temperature", 64));
      releaseGenerationSlot(device, state);
    }
    expect(new Set(seen).size).toBe(1);
  });

  it("liveBuffers reports every pooled buffer across keys", () => {
    const { device } = createMockDevice();
    const state = createBufferPoolState({ depth: 2 });
    const pool = new BufferPool(device, state);
    pool.acquire("a", 16);
    pool.acquire("b", 16);
    expect(pool.liveBuffers()).toHaveLength(2);
  });
});

describe("generation-slot gating", () => {
  it("advances callGeneration on release and tracks confirmedGeneration asynchronously", async () => {
    const { device } = createMockDevice();
    const state = createBufferPoolState({ depth: 2 });
    expect(state.callGeneration).toBe(0);
    await acquireGenerationSlot(device, state);
    releaseGenerationSlot(device, state);
    expect(state.callGeneration).toBe(1);
    // Let the (immediately-resolving, in the mock) onSubmittedWorkDone microtask settle.
    await Promise.resolve();
    await Promise.resolve();
    expect(state.confirmedGeneration).toBeGreaterThanOrEqual(0);
  });

  it("does not await the GPU when reuse is not yet due (generation < depth)", async () => {
    const { device } = createMockDevice();
    const state = createBufferPoolState({ depth: 3 });
    // Generation 0, 1, 2: reuseGeneration is negative, so no wait is needed at all.
    for (let i = 0; i < 3; i++) {
      await acquireGenerationSlot(device, state);
      releaseGenerationSlot(device, state);
    }
    expect(state.callGeneration).toBe(3);
  });
});
