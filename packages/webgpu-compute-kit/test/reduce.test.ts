import { describe, expect, it } from "vitest";
import { createMockDevice } from "./mock-gpu.js";
import { PipelineCache } from "../src/pipeline.js";
import { GpuReduction, reduceFinishSource, reduceGroupCount, reducePartialSource, REDUCE_MAX_PARTIALS } from "../src/reduce.js";

describe("GpuReduction", () => {
  const dot = { label: "dot", inputs: [{ name: "a", type: "f32" }, { name: "b", type: "f32" }], map: "a[i] * b[i]", combine: "sum" as const };

  it("binds inputs after params/partials and the output in the finish pass", () => {
    const src = reducePartialSource(dot);
    expect(src).toContain("@binding(2) var<storage, read> a: array<f32>");
    expect(src).toContain("@binding(3) var<storage, read> b: array<f32>");
    expect(src).toContain("return a[i] * b[i];");
    expect(reduceFinishSource("max")).toContain("@binding(2) var<storage, read_write> out: array<f32>");
  });

  it("uses a finite identity for max/min (WGSL has no infinity literal)", () => {
    // Exact bit patterns: Chrome rejects the decimal literal -3.40282347e+38 as out of f32 range.
    expect(reduceFinishSource("max")).toContain("bitcast<f32>(0xff7fffffu)");
    expect(reduceFinishSource("min")).toContain("bitcast<f32>(0x7f7fffffu)");
    expect(reduceFinishSource("max")).not.toMatch(/e\+38|inf/i);
    const bits = new DataView(new ArrayBuffer(4));
    bits.setUint32(0, 0x7f7fffff, true);
    expect(bits.getFloat32(0, true)).toBe(3.4028234663852886e38); // FLT_MAX
  });

  it("caps first-pass workgroups so the finish pass is one workgroup", () => {
    expect(reduceGroupCount(1)).toBe(1);
    expect(reduceGroupCount(256 * 10)).toBe(10);
    expect(reduceGroupCount(10_000_000)).toBe(REDUCE_MAX_PARTIALS);
  });

  it("always encodes exactly two dispatches", () => {
    const { device, dispatches } = createMockDevice();
    const cache = new PipelineCache(device);
    const reduction = new GpuReduction(device, cache, dot);
    const buf = device.createBuffer({ size: 4000, usage: GPUBufferUsage.STORAGE });
    const bound = reduction.bind([buf, buf], 1000, buf, 3);
    const pass = device.createCommandEncoder().beginComputePass();
    bound.encode(pass);
    expect(dispatches).toMatchObject([
      { gridX: 4, gridY: 1, gridZ: 1 },
      { gridX: 1, gridY: 1, gridZ: 1 },
    ]);
  });

  it("rejects the wrong number of inputs", () => {
    const { device } = createMockDevice();
    const reduction = new GpuReduction(device, new PipelineCache(device), dot);
    const buf = device.createBuffer({ size: 16, usage: 0 });
    expect(() => reduction.bind([buf], 4, buf)).toThrow(/2 input/);
  });
});
