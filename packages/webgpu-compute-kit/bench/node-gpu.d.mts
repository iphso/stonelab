/** See node-gpu.mjs. */
export function installNodeWebGpu(dawnOptions?: string[]): Promise<GPU>;
/** nvidia-smi PCI bus id ("00000000:E1:00.0") as a DRI_PRIME value ("pci-0000_e1_00_0"). */
export function driPrimeOf(busId: string): string;
export interface NvidiaGpuLoad {
  index: number;
  busId: string;
  /** Percent, averaged over the readings. */
  utilization: number;
  memoryUsedMiB: number;
  memoryFreeMiB: number;
  /** Other processes' pids. */
  processes: number[];
}
export function nvidiaGpuLoad(samples?: number, intervalMs?: number): Promise<NvidiaGpuLoad[] | null>;
export function nvidiaGpuOf(pid?: number): number | null;
export function selectNvidiaGpu(choice?: "auto" | number, minFreeMiB?: number): Promise<{ index: number | null; load: NvidiaGpuLoad[] | null }>;
export function describeNvidiaGpu(load: NvidiaGpuLoad[] | null): string;
export function nvidiaGpuName(index?: number | null): string | null;
