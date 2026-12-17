import { describe, expect, it } from "vitest";
import { digestCombine, digestHex, digestHost, pcgHash } from "../src/digest.js";

describe("digestHost", () => {
  it("is sensitive to position, value and length", () => {
    const a = digestHex(digestHost(new Uint32Array([1, 2, 3])));
    expect(a).toHaveLength(16);
    expect(digestHex(digestHost(new Uint32Array([2, 1, 3])))).not.toBe(a);
    expect(digestHex(digestHost(new Uint32Array([1, 2, 3, 0])))).not.toBe(a);
    expect(digestHex(digestHost(new Uint32Array([1, 2, 4])))).not.toBe(a);
    expect(digestHex(digestHost(new Uint32Array([])))).not.toBe(digestHex(digestHost(new Uint32Array([0]))));
  });

  it("reads any typed array as its u32 words", () => {
    const f = new Float32Array([1.5, -2.25]);
    expect(digestHost(f)).toEqual(digestHost(new Uint32Array(f.buffer)));
    expect(() => digestHost(new Uint8Array(3))).toThrow(/whole number of u32 words/);
  });

  it("64-bit combine carries", () => {
    expect(digestCombine({ lo: 0xffffffff, hi: 1 }, { lo: 1, hi: 2 })).toEqual({ lo: 0, hi: 4 });
    expect(digestCombine({ lo: 0xffffffff, hi: 0xffffffff }, { lo: 1, hi: 0 })).toEqual({ lo: 0, hi: 0 });
  });

  it("pcgHash is stable (reference values)", () => {
    // Fixed so a change to the hash is noticed: these values are part of the digest's definition.
    expect([pcgHash(0), pcgHash(1), pcgHash(0xffffffff)]).toEqual([129708002, 2831084092, 3861530882]);
    expect(digestHex(digestHost(new Uint32Array([1, 2, 3])))).toBe("7ac65231aedeec59");
    expect(digestHex(digestHost(new Uint32Array([])))).toBe("85ffea83de898a4f");
  });
});
