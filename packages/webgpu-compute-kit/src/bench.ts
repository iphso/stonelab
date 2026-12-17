import { summarize, type SampleStats } from "./bench-stats.js";
import { TimestampProfiler } from "./profiler.js";

export interface MeasureGpuOptions {
  /** Timed samples (default 30). */
  samples?: number;
  /** Untimed runs first, to settle caches and lazy pipeline creation (default 5)... */
  warmup?: number;
  /** ...and to keep going for at least this long (default 500 ms), so the GPU has left its
   * idle clocks before the timed samples start. */
  warmupMs?: number;
  /** Timestamp slots one sample may use (default 64). */
  capacity?: number;
  /**
   * Encodes and submits one sample's GPU work, attaching `profiler.timestampWrites(label)`
   * to the passes it wants timed (e.g. via `PassSequence`). May submit several command
   * buffers; the timestamps are resolved in one more submit afterwards. Anything submitted
   * before the first timed pass (restoring a state snapshot, say) is not counted.
   */
  sample: (profiler: TimestampProfiler, index: number) => void | Promise<void>;
  /** Extra metrics summed per sample from several labels, e.g. `{ render: ["splat", "draw"] }`
   * (the median of a sum is not the sum of medians, so this has to happen per sample). */
  derived?: Readonly<Record<string, readonly string[]>>;
}

/**
 * Runs `sample` repeatedly and returns GPU-time statistics per timestamp label, in
 * milliseconds. Labels used more than once within one sample are summed first, so a label
 * reads as "time per sample". Needs a device created with "timestamp-query".
 *
 * The timed samples are submitted back to back and only read afterwards: waiting for each
 * result would leave the GPU idle between samples, and GPUs drop their clocks when idle --
 * measured that way, the same code varied by 60% between runs.
 */
export async function measureGpu(device: GPUDevice, options: MeasureGpuOptions): Promise<Record<string, SampleStats>> {
  const raw = await measureGpuSamples(device, options);
  return Object.fromEntries(Object.entries(raw).map(([label, values]) => [label, summarize(values)]));
}

/** measureGpu's raw per-sample times (ms) per label -- for pooling samples from several
 * interleaved rounds before summarizing. */
export async function measureGpuSamples(device: GPUDevice, options: MeasureGpuOptions): Promise<Record<string, number[]>> {
  const [only] = await measureGpuPaired(device, { ...options, variants: [options.sample] });
  return only!;
}

export interface MeasureGpuPairedOptions extends Omit<MeasureGpuOptions, "sample"> {
  /** One `sample` function per variant (see MeasureGpuOptions.sample). */
  variants: readonly MeasureGpuOptions["sample"][];
}

/**
 * Like measureGpuSamples, for several variants at once: sample i of every variant is
 * submitted back to back (in alternating order -- forward on even i, reversed on odd -- so
 * neither side always goes first), so each one runs under the same GPU conditions. Returns
 * one per-label sample record per variant, aligned by index: entry i of each variant's
 * arrays is one pair (or tuple) for `pairedRatio`.
 *
 * This is the measurement to trust on a GPU shared with other work: another process's load
 * changes over seconds, and slows every member of a tuple alike, so per-pair ratios stay
 * stable when absolute times swing several-fold.
 */
export async function measureGpuPaired(device: GPUDevice, options: MeasureGpuPairedOptions): Promise<Record<string, number[]>[]> {
  const { variants } = options;
  const samples = options.samples ?? 30;
  const warmup = options.warmup ?? 5;
  const warmupMs = options.warmupMs ?? 500;
  const capacity = options.capacity ?? 64;

  const runOne = async (variant: number, index: number): Promise<TimestampProfiler> => {
    const profiler = new TimestampProfiler(device, capacity);
    await variants[variant]!(profiler, index);
    const encoder = device.createCommandEncoder();
    profiler.resolve(encoder);
    device.queue.submit([encoder.finish()]);
    return profiler;
  };
  const order = (i: number) => (i % 2 === 0 ? variants.map((_, v) => v) : variants.map((_, v) => variants.length - 1 - v));

  const warmStart = performance.now();
  let index = 0;
  const warming: TimestampProfiler[] = [];
  while (index < warmup || performance.now() - warmStart < warmupMs) {
    for (const v of order(index)) warming.push(await runOne(v, index));
    index++;
    // Keep at most a few samples in flight so the elapsed time means GPU time.
    if (warming.length >= 4) {
      await device.queue.onSubmittedWorkDone();
      for (const p of warming.splice(0)) p.destroy();
    }
  }
  const timed: TimestampProfiler[][] = variants.map(() => []);
  for (let i = 0; i < samples; i++, index++) for (const v of order(index)) timed[v]!.push(await runOne(v, index));
  for (const p of warming) p.destroy();

  const results: Record<string, number[]>[] = [];
  for (const profilers of timed) {
    const perLabel = new Map<string, number[]>();
    for (const profiler of profilers) {
      const timings = await profiler.readResults();
      profiler.destroy();
      const sums = new Map<string, number>();
      for (const t of timings) sums.set(t.label, (sums.get(t.label) ?? 0) + t.microseconds / 1000);
      for (const [name, labels] of Object.entries(options.derived ?? {})) {
        sums.set(name, labels.reduce((total, label) => total + (sums.get(label) ?? 0), 0));
      }
      for (const [label, ms] of sums) {
        const list = perLabel.get(label) ?? [];
        list.push(ms);
        perLabel.set(label, list);
      }
    }
    results.push(Object.fromEntries(perLabel));
  }
  return results;
}
