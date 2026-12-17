// WebGPU in plain Node (Dawn, via the `webgpu` package -- an optional peer dependency): run
// the kit's kernels, tests and benchmarks with no browser and no render loop.
//
// `webgpu@0.3.10` is the newest build whose native module loads on Ubuntu 22.04's libstdc++
// (0.4+ needs GLIBCXX_3.4.32).
//
// GPU choice on Linux with several GPUs: DRI_PRIME=pci-<domain>_<bus>_<dev>_<fn> (read by the
// Mesa device-select Vulkan layer) puts Dawn on the card at that PCI address. Don't select by
// MESA_VK_DEVICE_SELECT=<vendor>:<device>: the 2x RTX 5000 Ada workstation's two cards share
// ids, so that value names "the first match in Vulkan's order", and the order changed across a
// reboot (2026-10-28: 10de:26b2, which used to be GPU 1, landed on GPU 0). `nvidiaGpuOf(process.pid)`
// checks where a run really went.

import { execFileSync } from "node:child_process";

/**
 * Installs the WebGPU globals (GPUBufferUsage, navigator.gpu, ...) and returns the GPU entry
 * point, so browser-style code (requestComputeDevice etc.) runs unchanged.
 * @param {string[]} [dawnOptions] Dawn toggles/options, passed to `create`.
 * @returns {Promise<GPU>}
 */
export async function installNodeWebGpu(dawnOptions = []) {
  const { create, globals } = await import("webgpu");
  Object.assign(globalThis, globals);
  const gpu = create(dawnOptions);
  if (typeof globalThis.navigator === "undefined") {
    Object.defineProperty(globalThis, "navigator", { value: { gpu }, configurable: true });
  } else {
    Object.defineProperty(globalThis.navigator, "gpu", { value: gpu, configurable: true });
  }
  return gpu;
}

/** nvidia-smi's "00000000:E1:00.0" as DRI_PRIME's "pci-0000_e1_00_0". */
export const driPrimeOf = (busId) => {
  const m = /^(?:[0-9a-f]{4})?([0-9a-f]{4}):([0-9a-f]{2}):([0-9a-f]{2})\.([0-9a-f])$/i.exec(busId.trim());
  if (!m) throw new Error(`Unrecognised PCI bus id ${busId}`);
  return `pci-${m[1]}_${m[2]}_${m[3]}_${m[4]}`.toLowerCase();
};

const smi = (args) => {
  try {
    return execFileSync("nvidia-smi", args, { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] });
  } catch {
    return null;
  }
};

/**
 * Load per NVIDIA GPU (nvidia-smi), or null without nvidia-smi: utilization (%) averaged
 * over `samples` readings `intervalMs` apart, and the other processes using each.
 * @returns {Promise<{ index: number, busId: string, utilization: number, memoryUsedMiB: number, memoryFreeMiB: number, processes: number[] }[] | null>}
 */
export async function nvidiaGpuLoad(samples = 5, intervalMs = 200) {
  const gpus = [];
  for (let s = 0; s < samples; s++) {
    const out = smi(["--query-gpu=index,pci.bus_id,utilization.gpu,memory.used,memory.free", "--format=csv,noheader,nounits"]);
    if (out === null) return null;
    for (const line of out.trim().split("\n")) {
      const [index, busId, util, used, free] = line.split(",").map((v) => v.trim());
      const g = (gpus[Number(index)] ??= { index: Number(index), busId, utilization: 0, memoryUsedMiB: Number(used), memoryFreeMiB: Number(free), processes: [] });
      g.utilization += Number(util) / samples;
    }
    if (s + 1 < samples) await new Promise((r) => setTimeout(r, intervalMs));
  }
  for (const g of gpus) g.processes = processesOn(g.index).filter((pid) => pid !== process.pid);
  return gpus;
}

/** Pids nvidia-smi lists on GPU `index` (compute and graphics). */
function processesOn(index) {
  const out = smi(["-i", String(index)]);
  if (out === null) return [];
  // Process table rows: "|    0   N/A  N/A   12345    C   python   ...".
  return [...out.matchAll(/^\|\s+\d+\s+\S+\s+\S+\s+(\d+)\s+/gm)].map((m) => Number(m[1]));
}

/** The nvidia-smi index of the GPU process `pid` has a context on, or null. */
export function nvidiaGpuOf(pid = process.pid) {
  const out = smi([]);
  if (out === null) return null;
  const row = out.split("\n").find((l) => new RegExp(`^\\|\\s+(\\d+)\\s+\\S+\\s+\\S+\\s+${pid}\\s`).test(l));
  return row ? Number(/^\|\s+(\d+)/.exec(row)[1]) : null;
}

/**
 * Points Dawn at a GPU before installNodeWebGpu: "auto" picks the least busy of those with
 * `minFreeMiB` of memory free (other jobs can fill a card's memory while leaving it idle)
 * -- lowest utilization, then fewest other processes, then the higher index (GPU 0 drives
 * the display) -- and a number picks that one. An explicit DRI_PRIME or MESA_VK_DEVICE_SELECT in
 * the environment wins over "auto". Returns the chosen index with every GPU's load (null when unknown).
 * @param {"auto" | number} choice
 * @param {number} [minFreeMiB]
 */
export async function selectNvidiaGpu(choice = "auto", minFreeMiB = 8192) {
  const load = await nvidiaGpuLoad();
  if (choice === "auto" && (process.env.DRI_PRIME !== undefined || process.env.MESA_VK_DEVICE_SELECT !== undefined)) return { index: null, load };
  let index = choice;
  if (choice === "auto") {
    if (!load) return { index: null, load };
    const roomy = load.filter((g) => g.memoryFreeMiB >= minFreeMiB);
    const best = [...(roomy.length ? roomy : load)].sort((a, b) => (roomy.length ? 0 : b.memoryFreeMiB - a.memoryFreeMiB) || a.utilization - b.utilization || a.processes.length - b.processes.length || b.index - a.index)[0];
    index = best.index;
  }
  const gpu = load?.find((g) => g.index === index);
  if (!gpu) throw new Error(`GPU ${index} is not listed by nvidia-smi.`);
  delete process.env.MESA_VK_DEVICE_SELECT;
  process.env.DRI_PRIME = driPrimeOf(gpu.busId);
  return { index, load };
}

/** "GPU 1 (4 other processes, 97% busy before this run)" for the GPU this process landed on. */
export function describeNvidiaGpu(load) {
  const index = nvidiaGpuOf();
  if (index === null) return "GPU unknown (not listed by nvidia-smi)";
  const g = load?.find((x) => x.index === index);
  return g
    ? `GPU ${index} (${g.processes.length} other process${g.processes.length === 1 ? "" : "es"}, ${Math.round(g.utilization)}% busy and ${(g.memoryFreeMiB / 1024).toFixed(1)} GB free before this run)`
    : `GPU ${index}`;
}

/** The product name nvidia-smi reports for GPU `index` (default: the one this process is
 * on), or null without nvidia-smi. Dawn in Node leaves `adapter.info` empty, so this is how
 * a Node run names its adapter. */
export function nvidiaGpuName(index = nvidiaGpuOf()) {
  if (index === null) return null;
  const out = smi(["--query-gpu=name", "--format=csv,noheader", "-i", String(index)]);
  return out ? out.trim() : null;
}
