import { afterEach, describe, expect, it, vi } from "vitest";
import { requestComputeDevice } from "../src/device.js";

afterEach(() => vi.unstubAllGlobals());

describe("shared render and compute device request", () => {
  it("enables renderer features and raises selected limits to the adapter maximum", async () => {
    const device = { features: new Set(["timestamp-query"]),
      addEventListener: vi.fn(), lost: Promise.resolve({ reason: "destroyed", message: "" }) };
    const requestDevice = vi.fn(async () => device);
    const adapter = { features: new Set(["timestamp-query", "core-features-and-limits"]),
      limits: { maxBufferSize: 536870912, maxStorageBufferBindingSize: 268435456 },
      requestDevice, info: {} };
    vi.stubGlobal("navigator", { gpu: { requestAdapter: vi.fn(async () => adapter) }, deviceMemory: 8 });
    const result = await requestComputeDevice({ enableAllSupportedFeatures: true,
      raiseLimits: ["maxBufferSize", "maxStorageBufferBindingSize"],
      requiredLimits: { maxBufferSize: 268435456 } });
    expect(result.device).toBe(device);
    expect(requestDevice).toHaveBeenCalledWith({
      requiredFeatures: ["timestamp-query", "core-features-and-limits"],
      requiredLimits: { maxBufferSize: 536870912, maxStorageBufferBindingSize: 268435456 },
    });
  });
});
