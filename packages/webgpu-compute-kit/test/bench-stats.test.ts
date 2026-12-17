import { describe, expect, it } from "vitest";
import { compareToBaseline, formatComparison, formatPairedRatio, pairedRatio, quantile, summarize } from "../src/bench-stats.js";

describe("summarize", () => {
  it("computes order statistics", () => {
    const s = summarize([5, 1, 4, 2, 3]);
    expect(s).toMatchObject({ n: 5, median: 3, mean: 3, min: 1, max: 5 });
    expect(s.p10).toBeCloseTo(1.4);
    expect(s.p90).toBeCloseTo(4.6);
    expect(quantile([], 0.5)).toBeNaN();
  });
});

describe("compareToBaseline", () => {
  const stats = (median: number, spread = 0) => ({ n: 10, median, mean: median, min: median, max: median, p10: median - spread / 2, p90: median + spread / 2 });

  it("classifies faster, slower, same, new and missing", () => {
    const rows = compareToBaseline(
      { a: stats(1.0), b: stats(2.5), c: stats(0.5), d: stats(1) },
      { a: stats(1.02), b: stats(2.0), c: stats(1.0), e: stats(1) },
    );
    const status = Object.fromEntries(rows.map((r) => [r.name, r.status]));
    expect(status).toEqual({ a: "same", b: "slower", c: "faster", e: "missing", d: "new" });
  });

  it("needs a bigger change on a noisy metric", () => {
    const [row] = compareToBaseline({ a: stats(1.3) }, { a: stats(1.0, 0.5) });
    expect(row!.status).toBe("same");
    expect(row!.threshold).toBeCloseTo(0.5);
  });

  it("ignores changes below the absolute floor", () => {
    const [row] = compareToBaseline({ a: stats(0.03) }, { a: stats(0.01) });
    expect(row!.status).toBe("same");
  });

  it("formats an aligned table", () => {
    const text = formatComparison(compareToBaseline({ step: stats(2.5) }, { step: stats(2.0) }));
    expect(text).toContain("SLOWER");
    expect(text).toContain("+25.0%");
    expect(text.split("\n")).toHaveLength(2);
  });
});

describe("pairedRatio", () => {
  // Pairs under a load that swings 3x between pairs: separate medians can't see a 10% change
  // through that, the per-pair ratios can.
  const load = Array.from({ length: 40 }, (_, i) => 1 + 2 * ((i * 7) % 13) / 12);
  const noise = (i: number) => 1 + 0.01 * Math.sin(i * 2.3);

  it("finds a change hidden under shared load", () => {
    const base = load.map((l, i) => 2 * l * noise(i));
    const current = load.map((l, i) => 1.8 * l * noise(i + 17));
    const r = pairedRatio(base, current);
    expect(r.n).toBe(40);
    expect(r.ratio).toBeCloseTo(0.9, 2);
    expect(r.lo).toBeLessThan(0.9);
    expect(r.hi).toBeGreaterThan(0.9);
    expect(r.hi).toBeLessThan(0.98);
    expect(r.status).toBe("faster");
    expect(formatPairedRatio(r)).toMatch(/^0\.9\d\dx \[0\.\d+, 0\.\d+\] faster$/);
  });

  it("calls equal code the same, and is reproducible", () => {
    const base = load.map((l, i) => l * noise(i));
    const current = load.map((l, i) => l * noise(i + 5));
    const r = pairedRatio(base, current);
    expect(r.status).toBe("same");
    expect(r.lo).toBeLessThan(1);
    expect(r.hi).toBeGreaterThan(1);
    expect(pairedRatio(base, current)).toEqual(r);
  });

  it("drops unusable pairs", () => {
    const r = pairedRatio([1, 0, 2, NaN], [1.5, 1, 3, 1]);
    expect(r.n).toBe(2);
    expect(r.ratio).toBeCloseTo(1.5);
    expect(pairedRatio([], []).status).toBe("same");
  });
});

describe("pairedRatio absoluteTolerance", () => {
  it("ignores a consistent but tiny difference", () => {
    const base = Array.from({ length: 30 }, () => 0.034);
    const current = Array.from({ length: 30 }, () => 0.035);
    expect(pairedRatio(base, current).status).toBe("slower");
    expect(pairedRatio(base, current, { absoluteTolerance: 0.002 }).status).toBe("same");
  });
});
