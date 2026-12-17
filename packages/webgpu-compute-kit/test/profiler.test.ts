import { describe, expect, it } from "vitest";
import { createMockDevice } from "./mock-gpu.js";
import { TimestampProfiler, groupByLabel } from "../src/profiler.js";

describe("TimestampProfiler", () => {
  it("throws immediately if the device lacks the timestamp-query feature", () => {
    const { device } = createMockDevice({ timestampQuery: false });
    expect(() => new TimestampProfiler(device, 4)).toThrow(/timestamp-query/);
  });

  it("tracks labels in call order and rejects exceeding its capacity", () => {
    const { device } = createMockDevice({ timestampQuery: true });
    const profiler = new TimestampProfiler(device, 2);
    const encoder = device.createCommandEncoder();
    profiler.beginPass(encoder, "diffuse").end();
    profiler.beginPass(encoder, "pin").end();
    expect(() => profiler.beginPass(encoder, "overflow")).toThrow(/capacity/);
  });

  it("readResults returns one timing per label, in call order", async () => {
    const { device } = createMockDevice({ timestampQuery: true });
    const profiler = new TimestampProfiler(device, 3);
    const encoder = device.createCommandEncoder();
    for (const label of ["diffuse", "pin", "render"]) {
      profiler.beginPass(encoder, label).end();
    }
    profiler.resolve(encoder);
    device.queue.submit([encoder.finish()]);
    const results = await profiler.readResults();
    expect(results.map((r) => r.label)).toEqual(["diffuse", "pin", "render"]);
    profiler.destroy();
  });
});

describe("groupByLabel", () => {
  it("aggregates total/count/avg per label, sorted by total descending", () => {
    const grouped = groupByLabel([
      { label: "diffuse", microseconds: 10 },
      { label: "diffuse", microseconds: 30 },
      { label: "pin", microseconds: 5 },
    ]);
    expect(grouped).toEqual([
      { label: "diffuse", totalMicroseconds: 40, count: 2, avgMicroseconds: 20 },
      { label: "pin", totalMicroseconds: 5, count: 1, avgMicroseconds: 5 },
    ]);
  });
});

describe("PassSequence", () => {
  it("shares one pass without a profiler and opens one per section with one", async () => {
    const { createMockDevice } = await import("./mock-gpu.js");
    const { PassSequence, TimestampProfiler } = await import("../src/profiler.js");
    const { device } = createMockDevice({ timestampQuery: true });
    let passes = 0;
    const encoder = device.createCommandEncoder();
    const original = encoder.beginComputePass.bind(encoder);
    (encoder as unknown as { beginComputePass: (d?: unknown) => unknown }).beginComputePass = (d?: unknown) => {
      passes++;
      return original(d as GPUComputePassDescriptor);
    };
    const plain = new PassSequence(encoder);
    plain.section("a", () => {});
    plain.section("b", () => {});
    plain.end();
    expect(passes).toBe(1);
    const profiled = new PassSequence(encoder, new TimestampProfiler(device, 4));
    profiled.section("a", () => {});
    profiled.section("b", () => {});
    profiled.end();
    expect(passes).toBe(3);
  });
});

describe("PassSequence total timing", () => {
  it("keeps sections in one shared pass and brackets it with one timestamp pair", async () => {
    const { PassSequence, TimestampProfiler } = await import("../src/profiler.js");
    const { device } = createMockDevice({ timestampQuery: true });
    const descriptors: (GPUComputePassDescriptor | undefined)[] = [];
    const encoder = device.createCommandEncoder();
    const original = encoder.beginComputePass.bind(encoder);
    (encoder as unknown as { beginComputePass: (d?: GPUComputePassDescriptor) => unknown }).beginComputePass = (d) => {
      descriptors.push(d);
      return original(d);
    };
    const seq = new PassSequence(encoder, new TimestampProfiler(device, 4), { total: "step" });
    seq.section("a", () => {});
    seq.section("b", () => {});
    seq.end();
    // One working pass (start stamp) plus one empty pass carrying the end stamp.
    expect(descriptors).toHaveLength(2);
    expect(descriptors[0]?.timestampWrites?.beginningOfPassWriteIndex).toBe(0);
    expect(descriptors[0]?.timestampWrites?.endOfPassWriteIndex).toBeUndefined();
    expect(descriptors[1]?.timestampWrites?.endOfPassWriteIndex).toBe(1);
    expect(descriptors[1]?.timestampWrites?.beginningOfPassWriteIndex).toBeUndefined();
  });
});
