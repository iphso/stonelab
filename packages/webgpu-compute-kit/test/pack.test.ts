import { describe, expect, it } from "vitest";
import { strToU8, zipSync } from "fflate";
import { float32FromBytes, loadZipPack } from "../src/pack.js";

function makeZip(manifest: object, extra: Record<string, Uint8Array> = {}): Uint8Array {
  return zipSync({ "manifest.json": strToU8(JSON.stringify(manifest)), ...extra });
}

describe("loadZipPack", () => {
  it("parses the manifest and exposes raw entries", async () => {
    const floats = new Float32Array([1.5, -2, 3]);
    const zip = makeZip({ format: "test-v1", n: 3 }, { "a.f32.bin": new Uint8Array(floats.buffer) });
    const pack = await loadZipPack<{ format: string; n: number }>(zip, { expectedFormat: "test-v1" });
    expect(pack.manifest.n).toBe(3);
    expect(Array.from(float32FromBytes(pack.files["a.f32.bin"]!))).toEqual([1.5, -2, 3]);
  });

  it("rejects a format mismatch and a missing manifest", async () => {
    await expect(loadZipPack(makeZip({ format: "other" }), { expectedFormat: "test-v1" })).rejects.toThrow(/other/);
    await expect(loadZipPack(zipSync({ "x.bin": new Uint8Array(4) }))).rejects.toThrow(/manifest/);
  });

  it("copies misaligned entries into an aligned Float32Array", () => {
    const backing = new Uint8Array(13);
    const view = backing.subarray(1, 13); // byteOffset 1: can't be aliased as Float32Array
    new DataView(view.buffer, view.byteOffset).setFloat32(0, 42, true);
    expect(float32FromBytes(view)[0]).toBe(42);
    expect(() => float32FromBytes(new Uint8Array(5))).toThrow(/multiple of 4/);
  });
});
