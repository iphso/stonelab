import { describe, expect, it } from "vitest";
import { uniformStruct } from "../src/uniforms.js";

describe("uniformStruct", () => {
  it("packs a trailing scalar into a vec3's spare slot (WGSL alignment rules)", () => {
    // Ember's volume.wgsl Uniforms, whose offsets were previously hand-derived in a comment.
    const layout = uniformStruct([
      ["viewProj", "mat4x4f"],
      ["cameraPos", "vec3f"],
      ["stepCount", "f32"],
      ["gridDims", "vec3f"],
      ["restValue", "f32"],
      ["minValue", "f32"],
      ["maxValue", "f32"],
    ] as const);
    expect(layout.offsets).toEqual({ viewProj: 0, cameraPos: 64, stepCount: 76, gridDims: 80, restValue: 92, minValue: 96, maxValue: 100 });
    expect(layout.byteSize).toBe(112);
  });

  it("aligns a vec3 after a lone scalar to the next 16 bytes", () => {
    const layout = uniformStruct([
      ["n", "u32"],
      ["origin", "vec3f"],
    ] as const);
    expect(layout.offsets).toEqual({ n: 0, origin: 16 });
    expect(layout.byteSize).toBe(32);
  });

  it("aligns vec2 to 8 bytes and pads the struct to 16", () => {
    const layout = uniformStruct([
      ["a", "f32"],
      ["b", "vec2f"],
      ["c", "u32"],
    ] as const);
    expect(layout.offsets).toEqual({ a: 0, b: 8, c: 16 });
    expect(layout.byteSize).toBe(32);
  });

  it("writes each field with its own scalar encoding", () => {
    const layout = uniformStruct([
      ["count", "u32"],
      ["offset", "i32"],
      ["dt", "f32"],
      ["dims", "vec3u"],
    ] as const);
    const view = new DataView(layout.pack({ count: 7, offset: -3, dt: 0.25, dims: [4, 5, 6] }));
    expect(view.getUint32(0, true)).toBe(7);
    expect(view.getInt32(4, true)).toBe(-3);
    expect(view.getFloat32(8, true)).toBe(0.25);
    expect([view.getUint32(16, true), view.getUint32(20, true), view.getUint32(24, true)]).toEqual([4, 5, 6]);
  });

  it("rejects a missing field instead of silently writing NaN or 0", () => {
    const layout = uniformStruct([
      ["a", "f32"],
      ["eps", "f32"],
    ] as const);
    expect(() => layout.pack({ a: 1 } as unknown as { a: number; eps: number })).toThrow(/eps/);
  });

  it("rejects a component-count mismatch and duplicate names", () => {
    const layout = uniformStruct([["v", "vec3f"]] as const);
    expect(() => layout.pack({ v: [1, 2] })).toThrow(/3 component/);
    expect(() => uniformStruct([["x", "f32"], ["x", "u32"]] as const)).toThrow(/duplicate/);
  });
});

describe("uniformStruct.wgsl", () => {
  it("emits the WGSL struct in declaration order with predeclared type aliases", () => {
    const layout = uniformStruct([
      ["dims", "vec3u"],
      ["dt", "f32"],
      ["viewProj", "mat4x4f"],
    ] as const);
    expect(layout.wgsl("Params")).toBe("struct Params {\n  dims: vec3u,\n  dt: f32,\n  viewProj: mat4x4f,\n}\n");
  });
});

describe("uniformStruct.zeroValues", () => {
  it("gives every field a zero of the right shape, which packs", () => {
    const layout = uniformStruct([["dims", "vec3u"], ["dt", "f32"], ["m", "mat4x4f"]] as const);
    const zeros = layout.zeroValues();
    expect(zeros).toEqual({ dims: [0, 0, 0], dt: 0, m: new Array(16).fill(0) });
    expect(new Uint8Array(layout.pack({ ...zeros, dt: 1 })).some((b) => b !== 0)).toBe(true);
    expect(layout.fields.map(([name]) => name)).toEqual(["dims", "dt", "m"]);
  });
});
