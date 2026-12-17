/**
 * Benchmark statistics and baseline comparison -- pure functions, no WebGPU, so both the
 * in-page benchmark (`bench.ts`) and the Node-side runner (`bench/runner.mjs`) share them.
 * Units are whatever the samples are in (the kit's benchmarks use milliseconds).
 */

export interface SampleStats {
  n: number;
  median: number;
  mean: number;
  min: number;
  max: number;
  p10: number;
  p90: number;
}

/** Linear-interpolated quantile of an ascending-sorted array, q in [0, 1]. */
export function quantile(sorted: readonly number[], q: number): number {
  if (sorted.length === 0) return NaN;
  const pos = (sorted.length - 1) * Math.min(Math.max(q, 0), 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (pos - lo);
}

export function summarize(samples: readonly number[]): SampleStats {
  const sorted = [...samples].sort((a, b) => a - b);
  const n = sorted.length;
  return {
    n,
    median: quantile(sorted, 0.5),
    mean: n === 0 ? NaN : sorted.reduce((s, x) => s + x, 0) / n,
    min: n === 0 ? NaN : sorted[0]!,
    max: n === 0 ? NaN : sorted[n - 1]!,
    p10: quantile(sorted, 0.1),
    p90: quantile(sorted, 0.9),
  };
}

export type ComparisonStatus = "faster" | "slower" | "same" | "new" | "missing";

export interface ComparisonRow {
  name: string;
  baseline: number | null;
  current: number | null;
  /** current - baseline (medians), null when either side is missing. */
  delta: number | null;
  /** delta / baseline. */
  relative: number | null;
  /** The change needed to count as faster/slower for this metric. */
  threshold: number | null;
  status: ComparisonStatus;
}

export interface CompareOptions {
  /** Relative change of the median that counts (default 0.1 = 10%). */
  relativeTolerance?: number;
  /** Absolute change of the median that counts, in sample units (default 0.05). */
  absoluteTolerance?: number;
  /** Multiple of the baseline's p10-p90 spread that also has to be exceeded (default 1):
   * a noisy metric needs a bigger change before it is called a regression. */
  noiseFactor?: number;
}

/** Compares medians metric by metric. A change only counts when it exceeds all of: the
 * relative tolerance, the absolute tolerance, and `noiseFactor` times the baseline's own
 * p10-p90 spread. */
export function compareToBaseline(
  current: Readonly<Record<string, SampleStats>>,
  baseline: Readonly<Record<string, SampleStats>>,
  options: CompareOptions = {},
): ComparisonRow[] {
  const rel = options.relativeTolerance ?? 0.1;
  const abs = options.absoluteTolerance ?? 0.05;
  const noise = options.noiseFactor ?? 1;
  const names = [...new Set([...Object.keys(baseline), ...Object.keys(current)])];
  return names.map((name): ComparisonRow => {
    const b = baseline[name];
    const c = current[name];
    if (!b) return { name, baseline: null, current: c!.median, delta: null, relative: null, threshold: null, status: "new" };
    if (!c) return { name, baseline: b.median, current: null, delta: null, relative: null, threshold: null, status: "missing" };
    const delta = c.median - b.median;
    const threshold = Math.max(rel * b.median, abs, noise * (b.p90 - b.p10));
    const status: ComparisonStatus = delta > threshold ? "slower" : delta < -threshold ? "faster" : "same";
    return { name, baseline: b.median, current: c.median, delta, relative: b.median !== 0 ? delta / b.median : null, threshold, status };
  });
}

/** A fixed-width text table of a comparison (for terminals and CI logs). */
export function formatComparison(rows: readonly ComparisonRow[], unit = "ms"): string {
  const fmt = (v: number | null, digits = 3) => (v === null ? "-" : v.toFixed(digits));
  const mark: Record<ComparisonStatus, string> = { faster: "faster", slower: "SLOWER", same: "", new: "new", missing: "missing" };
  const table = [
    ["metric", `baseline ${unit}`, `current ${unit}`, "change", ""],
    ...rows.map((r) => [
      r.name,
      fmt(r.baseline),
      fmt(r.current),
      r.relative === null ? "-" : `${r.relative >= 0 ? "+" : ""}${(r.relative * 100).toFixed(1)}%`,
      mark[r.status],
    ]),
  ];
  const widths = table[0]!.map((_, col) => Math.max(...table.map((row) => row[col]!.length)));
  return table.map((row) => row.map((cell, col) => (col === 0 ? cell.padEnd(widths[col]!) : cell.padStart(widths[col]!))).join("  ").trimEnd()).join("\n");
}

export interface PairedRatio {
  /** Pairs used (pairs with a non-positive or non-finite side are dropped). */
  n: number;
  /** current / base, as the geometric median of the per-pair ratios. */
  ratio: number;
  /** Bootstrap confidence interval of `ratio`. */
  lo: number;
  hi: number;
  /** median(current) - median(base), in sample units. */
  delta: number;
  /** "faster"/"slower" only when the whole interval is past `tolerance` and |delta| is past
   * `absoluteTolerance`. */
  status: "faster" | "slower" | "same";
}

export interface PairedRatioOptions {
  /** Confidence level of [lo, hi] (default 0.95). */
  confidence?: number;
  /** Bootstrap resamples (default 2000). */
  resamples?: number;
  /** Relative change the interval has to clear to count (default 0.02 = 2%). */
  tolerance?: number;
  /** Change in sample units that has to be exceeded too (default 0): timestamps of a kernel
   * of a few microseconds are quantized coarsely enough to fake a few-% "change". */
  absoluteTolerance?: number;
  /** Bootstrap PRNG seed (default 1), so a report is reproducible from its samples. */
  seed?: number;
}

/**
 * Compares paired samples (`base[i]` and `current[i]` measured back to back, e.g. by
 * measureGpuPaired) by their per-pair ratios: the median log ratio, with a percentile
 * bootstrap interval. Load from other processes on the GPU scales both members of a pair,
 * so it cancels in the ratio where it would swamp a comparison of separate medians.
 *
 * Under heavy sharing the ratios are a mixture -- most pairs near the true ratio, a minority
 * with one member hit harder -- which the median shrugs off, but it takes hundreds of pairs
 * to pin it to ~1% (A/A on a fully loaded RTX 5000 Ada: +-10% at 40 pairs, +-0.3% at 400).
 */
export function pairedRatio(base: readonly number[], current: readonly number[], options: PairedRatioOptions = {}): PairedRatio {
  const confidence = options.confidence ?? 0.95;
  const resamples = options.resamples ?? 2000;
  const tolerance = options.tolerance ?? 0.02;
  const logs: number[] = [];
  for (let i = 0; i < Math.min(base.length, current.length); i++) {
    const r = current[i]! / base[i]!;
    if (Number.isFinite(r) && r > 0) logs.push(Math.log(r));
  }
  const n = logs.length;
  const median = (xs: number[]) => quantile(xs.sort((a, b) => a - b), 0.5);
  const delta = median([...current]) - median([...base]);
  if (n === 0) return { n, ratio: NaN, lo: NaN, hi: NaN, delta, status: "same" };
  // mulberry32: small, seedable, plenty for resampling indices.
  let s = (options.seed ?? 1) >>> 0;
  const random = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const boot: number[] = [];
  const draw = new Array<number>(n);
  for (let b = 0; b < resamples; b++) {
    for (let i = 0; i < n; i++) draw[i] = logs[Math.floor(random() * n)]!;
    boot.push(median(draw));
  }
  boot.sort((a, b) => a - b);
  const tail = (1 - confidence) / 2;
  const [ratio, lo, hi] = [median([...logs]), quantile(boot, tail), quantile(boot, 1 - tail)].map(Math.exp) as [number, number, number];
  const big = Math.abs(delta) > (options.absoluteTolerance ?? 0);
  const status = big && hi < 1 - tolerance ? "faster" : big && lo > 1 + tolerance ? "slower" : "same";
  return { n, ratio, lo, hi, delta, status };
}

/** "0.912x [0.897, 0.925] faster" -- a PairedRatio in one line. */
export function formatPairedRatio(r: PairedRatio): string {
  const x = (v: number) => v.toFixed(3);
  return `${x(r.ratio)}x [${x(r.lo)}, ${x(r.hi)}]${r.status === "same" ? "" : ` ${r.status}`}`;
}
