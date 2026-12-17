import { describe, expect, it } from "vitest";
import { compareArrays, ulpDistance } from "../src/verify.js";

describe("ulpDistance", () => {
  it("counts representable f32 steps, across zero", () => {
    expect(ulpDistance(1, 1)).toBe(0);
    expect(ulpDistance(1, 1 + 2 ** -23)).toBe(1);
    expect(ulpDistance(0, -0)).toBe(0);
    // Smallest denormals either side of zero are two steps apart.
    expect(ulpDistance(2 ** -149, -(2 ** -149))).toBe(2);
    expect(ulpDistance(-1, -1 - 2 ** -23)).toBe(1);
  });
});

describe("compareArrays", () => {
  it("passes floats within the default 4 ulps, and lists the first mismatches", () => {
    const expected = Float32Array.from([1, 2, 3, 4]);
    const gpu = Float32Array.from([1, 2 + 2 ** -22, 3.5, 0]);
    const r = compareArrays("y", gpu, expected, null, 1);
    expect(r.mismatches).toBe(2);
    expect(r.first).toEqual([{ index: 2, gpu: 3.5, expected: 3 }]);
    expect(r.maxAbs).toBe(4);
  });

  it("an element passes when within any of ulps, rel or abs", () => {
    const expected = Float32Array.from([1e-8, 100]);
    const gpu = Float32Array.from([0, 100.01]);
    expect(compareArrays("y", gpu, expected, { ulps: 4 }).mismatches).toBe(2);
    expect(compareArrays("y", gpu, expected, { abs: 1e-6, rel: 1e-3 }).mismatches).toBe(0);
  });

  it("treats NaN as equal only to NaN, and counts GPU NaN/Inf where the reference is finite", () => {
    const expected = Float32Array.from([NaN, 1, Infinity]);
    const gpu = Float32Array.from([NaN, NaN, Infinity]);
    const r = compareArrays("y", gpu, expected, null);
    expect(r.mismatches).toBe(1);
    expect(r.nonFinite).toBe(1);
  });

  it("compares integers exactly, whatever the float tolerance, unless `integer` allows a difference", () => {
    const r = compareArrays("counts", Uint32Array.from([1, 2, 4]), Uint32Array.from([1, 2, 3]), { abs: 10 });
    expect(r.format).toBe("u32");
    expect(r.mismatches).toBe(1);
    const fixed = compareArrays("accum", Int32Array.from([-5, 100, 7]), Int32Array.from([-3, 100, 9]), { integer: 2 });
    expect(fixed.mismatches).toBe(0);
    expect(fixed.maxAbs).toBe(2);
    expect(compareArrays("accum", Int32Array.from([-6]), Int32Array.from([-3]), { integer: 2 }).mismatches).toBe(1);
  });

  it("flags a length mismatch", () => {
    expect(compareArrays("y", new Float32Array(3), new Float32Array(4), null).mismatches).toBe(1);
  });
});
