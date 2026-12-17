import { describe, expect, it } from "vitest";
import { defaultClampAbs, fixedCapacity, fixedPointWgsl, fixedSumHost, fromFixed, roundHalfEven, toFixed } from "../src/fixed.js";

describe("fixed point (CPU)", () => {
  it("rounds half to even, like WGSL's round", () => {
    expect([0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, -3.5, 2.4, 2.6, -2.6].map(roundHalfEven)).toEqual([0, 2, 2, 4, -0, -2, -2, -4, 2, 3, -3]);
  });

  it("toFixed quantizes at the scale, clamped, and fromFixed inverts it to f32 precision", () => {
    const scale = 2 ** 20;
    expect(toFixed(1, scale)).toBe(scale);
    expect(toFixed(-1.5, scale)).toBe(-1.5 * scale);
    expect(toFixed(1e9, scale)).toBe(defaultClampAbs(scale) * scale);
    expect(toFixed(-1e9, scale)).toBe(-defaultClampAbs(scale) * scale);
    expect(toFixed(0.25, scale, 0.125)).toBe(0.125 * scale);
    expect(toFixed(2.5 / scale, scale)).toBe(2); // a half rounds to even
    expect(fromFixed(toFixed(0.3, scale), scale)).toBeCloseTo(0.3, 6);
    expect(fromFixed(toFixed(0.3, scale), scale)).toBe(Math.fround(Math.fround(toFixed(0.3, scale)) * Math.fround(1 / scale)));
  });

  it("fixedCapacity states the overflow budget", () => {
    const c = fixedCapacity(2 ** 20, 8);
    expect(c.maxAbsSum).toBeCloseTo(2048, 0);
    expect(c.terms).toBe(255);
    expect(c.resolution).toBe(2 ** -20);
  });

  it("fixedSumHost wraps like an i32", () => {
    expect(fixedSumHost([2147483647, 1])).toBe(-2147483648);
    expect(fixedSumHost([1, 2, 3])).toBe(6);
  });

  it("the WGSL declares the scale, clamp and inverse as f32 literals", () => {
    const wgsl = fixedPointWgsl({ scale: 2 ** 20 });
    expect(wgsl).toContain("const FIXED_SCALE: f32 = 1048576.0;");
    expect(wgsl).toContain("const FIXED_CLAMP: f32 = 2047.0;");
    expect(wgsl).toContain("f32(q) * 9.5367431640625e-7");
    expect(() => fixedPointWgsl({ scale: 0 })).toThrow(/positive/);
  });
});
