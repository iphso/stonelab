/** Opt-in GPU-buffer leak tracker. Enable by loading the page with `?wgpumem` in the URL
 * (or setting `localStorage.wgpumem = "1"`). Wraps the device's createBuffer so every
 * allocation increments a live counter and the buffer's own destroy() decrements it, then
 * logs the running totals once a second -- broken down by usage class (storage, uniform,
 * mapread). A healthy steady state plateaus; a per-frame leak shows live count/bytes
 * climbing monotonically. Off (and zero-overhead) unless explicitly enabled, so it's safe
 * to ship. */
function memDebugEnabled(): boolean {
  try {
    if (typeof localStorage !== "undefined" && localStorage.getItem("wgpumem")) return true;
  } catch {
    /* localStorage can throw in sandboxed contexts -- ignore */
  }
  return typeof location !== "undefined" && /[?&]wgpumem\b/.test(location.search);
}

interface MemStats {
  live: number;
  bytes: number;
  liveByUsage: Record<string, number>;
  bytesByUsage: Record<string, number>;
}

function usageClass(usage: number): string {
  if (usage & GPUBufferUsage.MAP_READ) return "mapread";
  if (usage & GPUBufferUsage.UNIFORM) return "uniform";
  return "storage";
}

function instrumentDevice(device: GPUDevice): void {
  const stats: MemStats = { live: 0, bytes: 0, liveByUsage: {}, bytesByUsage: {} };
  (globalThis as unknown as { __wgpuMem?: MemStats }).__wgpuMem = stats;

  const realCreate = device.createBuffer.bind(device);
  device.createBuffer = (descriptor: GPUBufferDescriptor): GPUBuffer => {
    const buffer = realCreate(descriptor);
    const cls = usageClass(descriptor.usage);
    const size = descriptor.size;
    stats.live++;
    stats.bytes += size;
    stats.liveByUsage[cls] = (stats.liveByUsage[cls] ?? 0) + 1;
    stats.bytesByUsage[cls] = (stats.bytesByUsage[cls] ?? 0) + size;
    let freed = false;
    const realDestroy = buffer.destroy.bind(buffer);
    buffer.destroy = (): undefined => {
      if (!freed) {
        freed = true;
        stats.live--;
        stats.bytes -= size;
        stats.liveByUsage[cls]! -= 1;
        stats.bytesByUsage[cls]! -= size;
      }
      return realDestroy();
    };
    return buffer;
  };

  setInterval(() => {
    const mb = (stats.bytes / (1024 * 1024)).toFixed(1);
    const byUsage = Object.keys(stats.liveByUsage)
      .map((k) => `${k}=${stats.liveByUsage[k]}(${((stats.bytesByUsage[k] ?? 0) / (1024 * 1024)).toFixed(1)}MB)`)
      .join(" ");
    console.log(`[webgpu-compute-kit mem] live buffers: ${stats.live} (${mb}MB) — ${byUsage}`);
  }, 1000);
}

/** Heuristic device-memory-tier guess, for callers that want to default constrained
 * devices into a lower-memory posture (e.g. a smaller buffer-pool depth). WebGPU has no
 * portable "how much free VRAM is there" query, so this combines the two real signals
 * that do exist:
 *  - adapter.info.isFallbackAdapter: a software/emulated adapter -- definitely
 *    constrained, no real GPU memory management to speak of.
 *  - navigator.deviceMemory (Device Memory API, Chromium-only, capped at 8 for privacy):
 *    approximate *system* RAM in GiB. On integrated-GPU/shared-memory devices (the ones
 *    this heuristic actually targets -- Chromebooks, low-end laptops), system RAM doubles
 *    as the GPU's memory pool, so a low reading is a reasonable proxy even though it isn't
 *    literally VRAM. Threshold of 4 GiB catches entry-level Chromebooks/tablets without
 *    misclassifying typical 8GiB+ laptops (which the API reports as exactly 8, its
 *    reporting ceiling).
 * Both signals are best-effort and can be wrong in either direction on unusual hardware --
 * this only informs a *default*, always overridable by the caller. */
export function isLikelyLowMemoryDevice(adapter: GPUAdapter): boolean {
  if (adapter.info?.isFallbackAdapter) return true;
  const deviceMemory = (navigator as Navigator & { deviceMemory?: number }).deviceMemory;
  return typeof deviceMemory === "number" && deviceMemory <= 4;
}

export interface ComputeDevice {
  device: GPUDevice;
  adapter: GPUAdapter;
  isLikelyLowMemory: boolean;
  /** True if the adapter supports the "timestamp-query" feature and it was requested
   * (see requestComputeDevice's requiredFeatures) -- gates whether TimestampProfiler can
   * be used against this device. */
  supportsTimestampQuery: boolean;
  /** Every optional feature (from `options.optionalFeatures`, plus timestamp-query) the
   * adapter actually had and was therefore enabled. Check this, not the adapter, before
   * using e.g. `enable f16;` in WGSL. */
  enabledFeatures: ReadonlySet<GPUFeatureName>;
}

/** Limits a caller may ask to raise above the WebGPU defaults. The defaults are
 * deliberately low (8 storage buffers per shader stage, 128MB storage bindings), and a
 * default-limits device rejects any pipeline exceeding them -- with an error that only
 * shows up as an invalid pipeline. Raising to the adapter's real limit costs nothing. */
export type RaisableLimit =
  | "maxStorageBuffersPerShaderStage"
  | "maxStorageBufferBindingSize"
  | "maxBufferSize"
  | "maxComputeWorkgroupStorageSize"
  | "maxComputeInvocationsPerWorkgroup"
  | "maxComputeWorkgroupSizeX";

export interface RequestComputeDeviceOptions {
  /** Features to enable only if the adapter supports them (e.g. "shader-f16",
   * "float32-filterable"). Never fails the request -- see `enabledFeatures`. */
  optionalFeatures?: readonly GPUFeatureName[];
  /** Enable every adapter feature when the device will also back a renderer. Mirrors
   * three.js WebGPU's default device request, including core-features-and-limits. */
  enableAllSupportedFeatures?: boolean;
  /** Per-limit minimums the caller *needs*. Each is requested at the adapter's maximum
   * (so later growth doesn't need a new device); if the adapter's maximum is below the
   * requested minimum, the request throws a clear error instead of producing a device
   * that fails pipeline validation later. */
  requiredLimits?: Partial<Record<RaisableLimit, number>>;
  /** Request the adapter's maximum for these limits without imposing a higher minimum.
   * Useful when sharing a device with a renderer whose buffer sizes vary by scene. */
  raiseLimits?: readonly RaisableLimit[];
  /** Called once if the device is lost (driver reset, OOM, tab backgrounded on mobile).
   * Not called for an intentional `device.destroy()`. */
  onLost?: (info: GPUDeviceLostInfo) => void;
  /** Called for every uncaptured validation/OOM/internal error. Defaults to
   * console.error with the error's message, which is better than the browser's default
   * of logging a warning that's easy to miss. */
  onUncapturedError?: (error: GPUError) => void;
}

/** Requests a GPUDevice, opportunistically enabling GPU timestamp profiling when the
 * adapter supports it (features can only be requested at device-creation time, so this
 * happens unconditionally here rather than only when profiling is first used). Throws a
 * clear error if WebGPU isn't available at all or no adapter can be found, rather than
 * letting callers hit a confusing null-reference failure later. */
export async function requestComputeDevice(options: RequestComputeDeviceOptions = {}): Promise<ComputeDevice> {
  if (typeof navigator === "undefined" || !("gpu" in navigator) || !navigator.gpu) {
    throw new Error(
      "WebGPU is not available in this environment (no navigator.gpu). " +
        "This requires a browser with WebGPU support (e.g. Chrome/Edge 113+).",
    );
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) {
    throw new Error("WebGPU adapter request failed — no compatible GPU adapter found.");
  }

  const wanted: GPUFeatureName[] = options.enableAllSupportedFeatures
    ? Array.from(adapter.features) as GPUFeatureName[]
    : ["timestamp-query", ...(options.optionalFeatures ?? [])];
  const requiredFeatures = [...new Set(wanted)].filter((f) => adapter.features.has(f));
  const supportsTimestampQuery = requiredFeatures.includes("timestamp-query");

  const requiredLimits: Record<string, number> = {};
  for (const [name, minimum] of Object.entries(options.requiredLimits ?? {}) as [RaisableLimit, number][]) {
    const available = adapter.limits[name];
    if (available < minimum) {
      throw new Error(
        `This GPU's ${name} is ${available}, but at least ${minimum} is required.`,
      );
    }
    requiredLimits[name] = available;
  }
  for (const name of options.raiseLimits ?? []) requiredLimits[name] = adapter.limits[name];

  const device = await adapter.requestDevice({ requiredFeatures, requiredLimits });
  if (memDebugEnabled()) instrumentDevice(device);

  const onUncapturedError =
    options.onUncapturedError ?? ((error: GPUError) => console.error("[webgpu] uncaptured error:", error.message));
  device.addEventListener("uncapturederror", (event) => onUncapturedError((event as GPUUncapturedErrorEvent).error));
  void device.lost.then((info) => {
    if (info.reason === "destroyed") return;
    if (options.onLost) options.onLost(info);
    else console.error(`[webgpu] device lost (${info.reason}): ${info.message}`);
  });

  return {
    device,
    adapter,
    isLikelyLowMemory: isLikelyLowMemoryDevice(adapter),
    supportsTimestampQuery,
    enabledFeatures: new Set(requiredFeatures),
  };
}
