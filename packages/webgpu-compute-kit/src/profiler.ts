export interface LabeledTiming {
  label: string;
  microseconds: number;
}

export interface GroupedTiming {
  label: string;
  totalMicroseconds: number;
  count: number;
  avgMicroseconds: number;
}

async function readQuerySetTimestamps(device: GPUDevice, queryBuffer: GPUBuffer, count: number): Promise<BigUint64Array> {
  const byteLength = count * 8; // GPUQuerySet timestamp entries are u64 nanoseconds
  const staging = device.createBuffer({ size: byteLength, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(queryBuffer, 0, staging, 0, byteLength);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const copy = new BigUint64Array(staging.getMappedRange(0, byteLength).slice(0));
  staging.unmap();
  staging.destroy();
  return copy;
}

/**
 * GPU-side timestamp profiling for a fixed-size batch of compute dispatches, each in its
 * own pass. `timestampWrites` can only be attached at pass boundaries, never inserted
 * mid-pass -- so per-dispatch timing inherently requires one pass per dispatch, still all
 * within a single encoder/submit (so this doesn't force a CPU/GPU sync stall between
 * dispatches, just a little pass-transition overhead). Requires the adapter to have been
 * granted the "timestamp-query" feature at device-creation time (see
 * `requestComputeDevice`'s `supportsTimestampQuery`).
 *
 * One-shot: construct, call `beginPass` once per dispatch (up to `capacity`), `resolve`
 * once after the last one, submit the encoder, then `readResults`. A fresh instance is
 * needed for each profiling run.
 *
 * Per-dispatch passes measure each dispatch in isolation, losing whatever overlap/
 * pipelining consecutive dispatches get when they share one pass in normal (non-profiling)
 * execution -- treat relative timings (which dispatch is expensive) as the reliable
 * signal, not the profiled total as a stand-in for real per-frame GPU time.
 */
export class TimestampProfiler {
  private readonly device: GPUDevice;
  private readonly capacity: number;
  private readonly querySet: GPUQuerySet;
  private readonly queryBuffer: GPUBuffer;
  private readonly labels: string[] = [];

  constructor(device: GPUDevice, capacity: number) {
    if (!device.features.has("timestamp-query")) {
      throw new Error(
        "TimestampProfiler requires the WebGPU 'timestamp-query' feature, which this device wasn't created with " +
          "(see requestComputeDevice's supportsTimestampQuery).",
      );
    }
    this.device = device;
    this.capacity = capacity;
    this.querySet = device.createQuerySet({ type: "timestamp", count: capacity * 2 });
    this.queryBuffer = device.createBuffer({
      size: capacity * 2 * 8,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
  }

  /** Reserves the next timestamp slot pair for `label` and returns the `timestampWrites`
   * descriptor for it -- works for both compute and render passes (their descriptor shapes
   * are identical), e.g. `encoder.beginRenderPass({ ...desc, timestampWrites: p.timestampWrites("draw") })`. */
  timestampWrites(label: string): GPUComputePassTimestampWrites & GPURenderPassTimestampWrites {
    const index = this.labels.length;
    if (index >= this.capacity) {
      throw new Error(`TimestampProfiler: exceeded capacity of ${this.capacity} dispatches (label "${label}").`);
    }
    this.labels.push(label);
    return {
      querySet: this.querySet,
      beginningOfPassWriteIndex: index * 2,
      endOfPassWriteIndex: index * 2 + 1,
    };
  }

  /** Begins one timestamped compute pass for `label`, up to `capacity` calls per instance. */
  beginPass(encoder: GPUCommandEncoder, label: string): GPUComputePassEncoder {
    return encoder.beginComputePass({ timestampWrites: this.timestampWrites(label) });
  }

  /** Resolves the query set into the readback buffer -- call once, after every `beginPass`
   * call's pass has been `.end()`'d, before submitting the encoder. */
  resolve(encoder: GPUCommandEncoder): void {
    encoder.resolveQuerySet(this.querySet, 0, this.labels.length * 2, this.queryBuffer, 0);
  }

  /** Reads back the resolved timestamps and computes each dispatch's duration. Call after
   * the encoder containing `resolve` has been submitted. */
  async readResults(): Promise<LabeledTiming[]> {
    const timestamps = await readQuerySetTimestamps(this.device, this.queryBuffer, this.labels.length * 2);
    return this.labels.map((label, i) => {
      const start = timestamps[i * 2]!;
      const end = timestamps[i * 2 + 1]!;
      return { label, microseconds: Number(end - start) / 1000 };
    });
  }

  /** Releases the query set and readback buffer. Call after `readResults` resolves. */
  destroy(): void {
    this.querySet.destroy();
    this.queryBuffer.destroy();
  }
}

/** Aggregates per-dispatch timings by label (e.g. op name/kernel name), sorted by total
 * time descending -- the "where do I focus" view. */
export function groupByLabel(timings: readonly LabeledTiming[]): GroupedTiming[] {
  const byLabel = new Map<string, { total: number; count: number }>();
  for (const t of timings) {
    const entry = byLabel.get(t.label) ?? { total: 0, count: 0 };
    entry.total += t.microseconds;
    entry.count += 1;
    byLabel.set(t.label, entry);
  }
  return Array.from(byLabel.entries())
    .map(([label, { total, count }]) => ({ label, totalMicroseconds: total, count, avgMicroseconds: total / count }))
    .sort((a, b) => b.totalMicroseconds - a.totalMicroseconds);
}

/**
 * How a PassSequence uses its profiler:
 * - "sections": every section gets its own timestamped pass (a per-stage breakdown, which
 *   costs whatever overlap consecutive dispatches would have had in one pass);
 * - `{ total: label }`: sections share passes exactly as when unprofiled, and one
 *   timestamp pair brackets the whole sequence -- the honest end-to-end GPU time.
 */
export type PassSequenceTiming = "sections" | { total: string };

/** Encodes a sequence of labeled compute sections. Normally every section shares one
 * compute pass (no pass-transition overhead); given a TimestampProfiler, each section gets
 * its own timestamped pass instead -- so a solver writes its step once and gets per-stage
 * GPU timings for free, without an `if (profiling)` branch at every dispatch site. With
 * `timing = { total }`, the passes stay shared and the whole sequence is timed instead. */
export class PassSequence {
  private pass: GPUComputePassEncoder | null = null;
  private readonly span: (GPUComputePassTimestampWrites & GPURenderPassTimestampWrites) | null;
  private spanStarted = false;

  constructor(
    private readonly encoder: GPUCommandEncoder,
    private readonly profiler?: TimestampProfiler,
    timing: PassSequenceTiming = "sections",
  ) {
    this.span = profiler && timing !== "sections" ? profiler.timestampWrites(timing.total) : null;
  }

  section(label: string, encode: (pass: GPUComputePassEncoder) => void): void {
    if (this.profiler && !this.span) {
      const pass = this.profiler.beginPass(this.encoder, label);
      encode(pass);
      pass.end();
      return;
    }
    if (!this.pass) {
      if (this.span && !this.spanStarted) {
        this.spanStarted = true;
        this.pass = this.encoder.beginComputePass({
          timestampWrites: { querySet: this.span.querySet, beginningOfPassWriteIndex: this.span.beginningOfPassWriteIndex },
        });
      } else {
        this.pass = this.encoder.beginComputePass();
      }
    }
    encode(this.pass);
  }

  /** Ends the shared pass, if one is open. Call before any non-compute encoder command.
   * In `{ total }` timing, also stamps the end time (an empty pass right after), so the
   * span covers everything up to the last `end()`. */
  end(): void {
    if (!this.pass) return;
    this.pass.end();
    this.pass = null;
    if (this.span) {
      this.encoder
        .beginComputePass({ timestampWrites: { querySet: this.span.querySet, endOfPassWriteIndex: this.span.endOfPassWriteIndex } })
        .end();
    }
  }
}
