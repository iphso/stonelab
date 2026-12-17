import { describe, expect, it } from "vitest";
import { FrontFactor, frontFactorReference, loadKernelsSync, luFrontReference, NoPivotError } from "../src";

function rng(seed: number) {
  let s = seed >>> 0;
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 2 ** 32 - 0.5; };
}
const bits = (a: Float64Array) => new BigUint64Array(a.buffer, a.byteOffset, a.length);
function expectBitwise(a: Float64Array, b: Float64Array) {
  expect(a.length).toBe(b.length);
  const x = bits(a), y = bits(b);
  for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) throw new Error(`differs at ${i}: ${a[i]} vs ${b[i]}`);
}
/** A front-like block: diagonally weighted, a share of exact zeros and negative zeros. */
function block(m: number, r: () => number, zeros = 0.2) {
  const F = new Float64Array(m * m);
  for (let i = 0; i < m * m; i++) { const u = r(); F[i] = u < zeros - 0.5 ? (u < -0.45 ? -0 : 0) : r(); }
  for (let i = 0; i < m; i++) F[i * m + i] += 3 * (1 + r());
  return F;
}

describe("lu_front (wasm) vs luFrontReference", () => {
  const ff = new FrontFactor(loadKernelsSync());
  for (const [m, k] of [[1, 1], [2, 1], [9, 4], [32, 32], [33, 32], [65, 33], [100, 64], [257, 120], [300, 300], [64, 0], [411, 77]]) {
    it(`m=${m} k=${k}`, () => {
      const r = rng(m * 7919 + k);
      const A = block(m, r), B = A.slice();
      const pa = new Int32Array(k), pb = new Int32Array(k);
      expect(ff.luFront(A, m, k, pa, 1e-14)).toBe(luFrontReference(B, m, k, pb, 1e-14));
      expect(Array.from(pa)).toEqual(Array.from(pb));
      expectBitwise(A, B);
    });
  }
  it("reports the column with no pivot, NaN included", () => {
    for (const bad of [0, NaN]) {
      const m = 40, k = 40, A = block(m, rng(3));
      for (let i = 0; i < k; i++) A[i * m + 5] = bad;      // column 5 has nothing to pivot on in the own rows
      const B = A.slice();
      const r = ff.luFront(A, m, k, new Int32Array(k), 1e-14);
      expect(r).toBe(luFrontReference(B, m, k, new Int32Array(k), 1e-14));
      expect(r).toBe(5);
    }
  });
});

describe("FrontFactor.factor (assembly + LU + pack) vs frontFactorReference", () => {
  const ff = new FrontFactor(loadKernelsSync());
  it("random fronts with children, bitwise", () => {
    const r = rng(42);
    for (let trial = 0; trial < 40; trial++) {
      const m = 1 + Math.floor((r() + 0.5) * 220), k = Math.max(1, Math.floor((r() + 0.5) * m));
      const ne = m * 3;
      const entOff = Int32Array.from({ length: ne }, (_, t) => t < m ? t * m + t : Math.floor((r() + 0.5) * m * m));
      const vals = Float64Array.from({ length: ne }, (_, t) => t < m ? 5 + r() : r());
      const kids = Array.from({ length: Math.floor((r() + 0.5) * 3) }, () => {
        const mc = Math.max(1, Math.floor((r() + 0.5) * Math.min(m, 60)));
        const perm = Array.from({ length: m }, (_, i) => i).sort(() => r());
        return { C: Float64Array.from({ length: mc * mc }, () => r()), map: Int32Array.from(perm.slice(0, mc)) };
      });
      const len = k * (2 * m - k);
      const oa = new Float64Array(len + 5), ob = new Float64Array(len + 5), pa = new Int32Array(k + 3), pb = new Int32Array(k + 3);
      let sa: Float64Array | null = null, sb: Float64Array | null = null, ea: unknown = null, eb: unknown = null;
      try { sa = ff.factor(m, k, entOff, vals, kids, 1e-14, oa, 5, pa, 3); } catch (e) { ea = e; }
      try { sb = frontFactorReference(m, k, entOff, vals, kids, 1e-14, ob, 5, pb, 3); } catch (e) { eb = e; }
      expect(ea instanceof NoPivotError).toBe(eb instanceof NoPivotError);
      if (ea) { expect((ea as NoPivotError).column).toBe((eb as NoPivotError).column); continue; }
      expectBitwise(oa, ob);
      expect(Array.from(pa)).toEqual(Array.from(pb));
      expect(sa === null).toBe(sb === null);
      if (sa && sb) expectBitwise(sa, sb);
    }
  });
});

describe("Scratch", () => {
  it("a region of an odd number of doubles past the initial block fits the layout begin() sized", async () => {
    const { Heap, Scratch } = await import("../src");
    const S = new Scratch(new Heap(loadKernelsSync()));
    for (const n of [9001, 70001, 12345]) { S.begin(8 * n); expect(() => S.take(8 * n)).not.toThrow(); }
  });
});
