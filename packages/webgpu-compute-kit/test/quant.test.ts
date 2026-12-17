import { describe, expect, it } from "vitest";
import {
  activationLut,
  calibrateActivationScale,
  packActivationsNCHW,
  packConvWeights,
  packInt8,
  packRows,
  quantizeActivations,
  quantizeBias,
  quantizeMultiplier,
  quantizeWeightsPerChannel,
  requantizeHost,
  requantParams,
  roundHalfAway,
  siluLut,
  unpackActivationsNCHW,
  unpackInt8,
  unpackRows,
} from "../src/quant.js";
import { seededRandom } from "../src/verify.js";

describe("quant: CPU helpers", () => {
  it("rounds half away from zero", () => {
    expect([0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 2.4, -2.6].map(roundHalfAway)).toEqual([1, 2, 3, -1, -2, -3, 2, -3]);
  });

  it("packs four int8 per u32, little-endian, and unpacks them", () => {
    const words = packInt8([1, -1, 127, -128]);
    expect(words[0]).toBe(0x807fff01);
    expect(Array.from(unpackInt8(words))).toEqual([1, -1, 127, -128]);
    expect(() => packInt8([1, 2, 3])).toThrow(/multiple of 4/);
    const rand = seededRandom(3);
    const q = Int8Array.from({ length: 4000 }, () => Math.floor(rand() * 256) - 128);
    expect(unpackInt8(packInt8(q))).toEqual(q);
  });

  it("quantizes weights per output channel to [-127, 127] with the row's max at 127", () => {
    const w = new Float32Array([0.5, -1, 0.25, 0, 0, 0, 2, 2, -4]);
    const { q, scales } = quantizeWeightsPerChannel(w, 3);
    expect(Array.from(q)).toEqual([64, -127, 32, 0, 0, 0, 64, 64, -127]);
    expect(scales[0]).toBe(1 / 127);
    expect(scales[1]).toBe(1); // an all-zero row
    expect(scales[2]).toBe(4 / 127);
  });

  it("calibrates an activation scale from the max or a percentile", () => {
    expect(calibrateActivationScale([1, -254, 3])).toBe(2);
    expect(calibrateActivationScale([])).toBe(1);
    expect(calibrateActivationScale([0, 0])).toBe(1);
    const p = calibrateActivationScale(Array.from({ length: 100 }, (_, i) => i), { percentile: 0.5 });
    expect(p).toBe(50 / 127);
    expect(Array.from(quantizeActivations([2, -3.5, 1000, -1000], 1))).toEqual([2, -4, 127, -128]);
  });

  it("quantizeMultiplier reproduces the real multiplier to 2^-31 and round-trips through requantizeHost", () => {
    const rand = seededRandom(9);
    for (let t = 0; t < 2000; t++) {
      const m = 2 ** (rand() * 36 - 30) * (0.5 + rand() / 2);
      const { mult, shift } = quantizeMultiplier(m);
      expect(mult).toBeGreaterThanOrEqual(2 ** 30);
      expect(mult).toBeLessThan(2 ** 31);
      expect(shift).toBeGreaterThanOrEqual(1);
      expect(shift).toBeLessThanOrEqual(62);
      expect(Math.abs(mult / 2 ** shift - m)).toBeLessThanOrEqual(m * 2 ** -31);
      const acc = Math.floor(rand() * 2 ** 32) - 2 ** 31;
      // The exact answer rounds acc * m half up; the integer version may differ by one
      // only when acc * m sits within 2^-31 relative of a half.
      const exact = Math.floor(acc * m + 0.5);
      expect(Math.abs(requantizeHost(acc, mult, shift) - Math.min(127, Math.max(-128, exact)))).toBeLessThanOrEqual(1);
    }
    expect(quantizeMultiplier(0)).toEqual({ mult: 0, shift: 1 });
    expect(quantizeMultiplier(0.5)).toEqual({ mult: 2 ** 30, shift: 31 });
    expect(quantizeMultiplier(1)).toEqual({ mult: 2 ** 30, shift: 30 });
    expect(() => quantizeMultiplier(-1)).toThrow();
    expect(() => quantizeMultiplier(2 ** 40)).toThrow(/shift/);
  });

  it("requantizeHost: one rounding, half up, saturating to int8", () => {
    const { mult, shift } = quantizeMultiplier(0.5);
    expect(requantizeHost(3, mult, shift)).toBe(2); // 1.5 -> 2
    expect(requantizeHost(-3, mult, shift)).toBe(-1); // -1.5 -> -1 (half up)
    expect(requantizeHost(5, mult, shift)).toBe(3); // 2.5 -> 3
    expect(requantizeHost(1000, mult, shift)).toBe(127);
    expect(requantizeHost(-1000, mult, shift)).toBe(-128);
    expect(requantizeHost(2147483647, mult, shift)).toBe(127);
    expect(requantizeHost(-2147483648, mult, shift)).toBe(-128);
  });

  it("requantParams and quantizeBias are per channel", () => {
    const words = requantParams(0.1, [0.2, 0.4], 0.05);
    expect(words.length).toBe(4);
    expect(words[0]! / 2 ** words[1]!).toBeCloseTo(0.4, 8);
    expect(words[2]! / 2 ** words[3]!).toBeCloseTo(0.8, 8);
    expect(Array.from(quantizeBias([1, -1], 0.1, [0.2, 0.4]))).toEqual([50, -25]);
  });

  it("activation tables are indexed by q + 128 and saturate", () => {
    const lut = siluLut(0.1, 0.05);
    expect(lut.length).toBe(256);
    expect(lut[128]).toBe(0);
    expect(lut[128 + 20]).toBe(Math.round((2 / (1 + Math.exp(-2))) / 0.05));
    expect(lut[255]).toBe(127); // silu(12.7) / 0.05 = 254: saturates
    expect(lut[0]).toBe(0); // silu(-12.8) ~ -0.00004 rounds to zero
    const identity = activationLut((x) => x, 1, 1);
    expect(Array.from(identity)).toEqual(Array.from({ length: 256 }, (_, i) => i - 128));
  });

  it("NCHW packing puts four channels per word and pads the channel count", () => {
    const [batch, c, h, w] = [2, 5, 3, 4];
    const rand = seededRandom(4);
    const q = Int8Array.from({ length: batch * c * h * w }, () => Math.floor(rand() * 256) - 128);
    const words = packActivationsNCHW(q, batch, c, h, w);
    expect(words.length).toBe(batch * 2 * h * w);
    expect(words[0]! & 0xff).toBe(q[0]! & 0xff);
    expect((words[0]! >>> 8) & 0xff).toBe(q[h * w]! & 0xff);
    expect(words[h * w]! >>> 8).toBe(0); // channel 4 is in word plane 1, its upper bytes are padding
    expect(unpackActivationsNCHW(words, batch, c, h, w)).toEqual(q);
    const wq = Int8Array.from({ length: 3 * 5 * 9 }, () => Math.floor(rand() * 256) - 128);
    const wWords = packConvWeights(wq, 3, 5, 3);
    expect(wWords.length).toBe(3 * 2 * 9);
    expect(wWords[0]! & 0xff).toBe(wq[0]! & 0xff);
    expect((wWords[9 + 1]! >>> 8) & 0xff).toBe(0); // [co 0][ci4 1] holds channel 4 then padding
    const rows = packRows(wq, 15, 9);
    expect(rows.length).toBe(15 * 3);
    expect(unpackRows(rows, 15, 9)).toEqual(wq);
  });
});
