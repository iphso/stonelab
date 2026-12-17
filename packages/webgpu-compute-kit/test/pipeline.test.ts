import { describe, expect, it } from "vitest";
import { createMockDevice } from "./mock-gpu.js";
import { PipelineCache } from "../src/pipeline.js";
import { MAX_WORKGROUPS_PER_DIMENSION } from "../src/dispatch.js";

describe("PipelineCache", () => {
  it("compiles a pipeline once per key and reuses it on later calls", () => {
    const { device } = createMockDevice();
    const cache = new PipelineCache(device);
    let compiled = 0;
    const originalCreate = (device as unknown as { createComputePipeline: () => unknown }).createComputePipeline;
    (device as unknown as { createComputePipeline: () => unknown }).createComputePipeline = () => {
      compiled++;
      return originalCreate.call(device);
    };
    const p1 = cache.getPipeline("step", "/* wgsl */");
    const p2 = cache.getPipeline("step", "/* wgsl (ignored, same key) */");
    expect(p1).toBe(p2);
    expect(compiled).toBe(1);
  });

  it("dispatch records the exact grid it was given", () => {
    const { device, dispatches } = createMockDevice();
    const cache = new PipelineCache(device);
    const pipeline = cache.getPipeline("k", "code");
    const pass = device.createCommandEncoder().beginComputePass();
    const buffer = device.createBuffer({ size: 16, usage: 0 });
    cache.dispatch(pass, pipeline, [buffer], 4, 5, 1);
    expect(dispatches).toMatchObject([{ gridX: 4, gridY: 5, gridZ: 1 }]);
  });

  it("dispatch rejects a grid exceeding the per-dimension workgroup limit", () => {
    const { device } = createMockDevice();
    const cache = new PipelineCache(device);
    const pipeline = cache.getPipeline("k", "code");
    const pass = device.createCommandEncoder().beginComputePass();
    expect(() => cache.dispatch(pass, pipeline, [], MAX_WORKGROUPS_PER_DIMENSION + 1, 1, 1)).toThrow(/exceeds/);
  });

  it("dispatchLinear spreads a large element count across a 2D grid", () => {
    const { device, dispatches } = createMockDevice();
    const cache = new PipelineCache(device);
    const pipeline = cache.getPipeline("k", "code");
    const pass = device.createCommandEncoder().beginComputePass();
    const workgroupSize = 64;
    const elementCount = (MAX_WORKGROUPS_PER_DIMENSION + 10) * workgroupSize;
    cache.dispatchLinear(pass, pipeline, [], elementCount, workgroupSize);
    const grid = dispatches[0]!;
    expect(grid.gridX).toBe(MAX_WORKGROUPS_PER_DIMENSION);
    expect(grid.gridX * grid.gridY * workgroupSize).toBeGreaterThanOrEqual(elementCount);
  });
});

describe("PipelineCache.bind/run", () => {
  it("builds the bind group once and reuses it across runs", () => {
    const { device, dispatches } = createMockDevice();
    let bindGroups = 0;
    const original = (device as unknown as { createBindGroup: (d: unknown) => unknown }).createBindGroup;
    (device as unknown as { createBindGroup: (d: unknown) => unknown }).createBindGroup = (d) => {
      bindGroups++;
      return original.call(device, d);
    };
    const cache = new PipelineCache(device);
    const kernel = cache.bind(cache.getPipeline("k", "code"), [device.createBuffer({ size: 16, usage: 0 })]);
    const pass = device.createCommandEncoder().beginComputePass();
    cache.run(pass, kernel, 2, 3, 4);
    cache.runLinear(pass, kernel, 1000, 64);
    expect(bindGroups).toBe(1);
    expect(dispatches).toMatchObject([
      { gridX: 2, gridY: 3, gridZ: 4 },
      { gridX: 16, gridY: 1, gridZ: 1 },
    ]);
  });
});
