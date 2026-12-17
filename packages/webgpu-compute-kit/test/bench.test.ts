import { describe, expect, it } from "vitest";
import { createMockDevice } from "./mock-gpu.js";
import { measureGpu, measureGpuPaired } from "../src/bench.js";

describe("measureGpu", () => {
  it("skips warmup, sums repeated labels per sample and adds derived metrics", async () => {
    const { device } = createMockDevice({ timestampQuery: true });
    let calls = 0;
    const stats = await measureGpu(device, {
      samples: 4,
      warmup: 2,
      warmupMs: 0,
      derived: { total: ["a", "b"] },
      sample: (profiler) => {
        calls++;
        const encoder = device.createCommandEncoder();
        profiler.beginPass(encoder, "a").end();
        profiler.beginPass(encoder, "a").end();
        profiler.beginPass(encoder, "b").end();
        device.queue.submit([encoder.finish()]);
      },
    });
    expect(calls).toBe(6);
    expect(Object.keys(stats).sort()).toEqual(["a", "b", "total"]);
    expect(stats.a!.n).toBe(4);
    expect(stats.total!.median).toBeCloseTo(stats.a!.median + stats.b!.median);
  });
});

describe("measureGpuPaired", () => {
  it("alternates variants per sample and aligns their samples", async () => {
    const { device } = createMockDevice({ timestampQuery: true });
    const calls: string[] = [];
    const sample = (name: string) => (profiler: import("../src/profiler.js").TimestampProfiler) => {
      calls.push(name);
      const encoder = device.createCommandEncoder();
      profiler.beginPass(encoder, "t").end();
      device.queue.submit([encoder.finish()]);
    };
    const [a, b] = await measureGpuPaired(device, { samples: 3, warmup: 1, warmupMs: 0, variants: [sample("a"), sample("b")] });
    expect(calls.join("")).toBe("ab" + "ba" + "ab" + "ba");
    expect(a!.t).toHaveLength(3);
    expect(b!.t).toHaveLength(3);
  });
});
