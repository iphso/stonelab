import { describe, expect, test } from "vitest";
import { encodeBricks } from "../../src/cinema/cache";
import { encodeVdb, gridName } from "../../src/cinema/vdb";

// The full check is against OpenVDB itself (vdb-check.cpp: every voxel, bitwise, and the transform);
// these run without it.
describe("encodeVdb", () => {
  const dims = [19, 23, 11] as const;
  const blob = new Float32Array(19 * 23 * 11).fill(300);
  blob[5 + 19 * (7 + 23 * 3)] = 1500;
  const grid = (name: string, data: Float32Array) => ({ name, bricks: encodeBricks(data, dims, 1), stride: 1, channels: [0], dims, dx: 0.05, origin: [0, 0, 0] as const });

  test("writes a VDB 224 header", () => {
    const bytes = encodeVdb([grid("temperature", blob)]);
    const v = new DataView(bytes.buffer);
    expect(v.getUint32(0, true)).toBe(0x56444220);
    expect(v.getUint32(8, true)).toBe(224);
    expect(new TextDecoder().decode(bytes.subarray(21, 21 + 36))).toMatch(/^[0-9a-f-]{36}$/);
  });
  test("one leaf per brick holding the value; an all-background grid is just its root", () => {
    const one = encodeVdb([grid("t", blob)]).byteLength;
    const none = encodeVdb([grid("t", new Float32Array(19 * 23 * 11).fill(300))]).byteLength;
    // a leaf is its mask in the topology, then mask + flag byte + 512 floats; plus a 32^3 and a 16^3 node
    expect(one - none).toBe(64 + 64 + 1 + 2048 + (2 * 4096 + 1 + 4 * 32768) + (2 * 512 + 1 + 4 * 4096) + 12);
  });
  test("refuses duplicate names", () => {
    expect(() => encodeVdb([grid("a", blob), grid("a", blob)])).toThrow(/unique/);
  });
  test("grid names from channel labels", () => {
    expect(gridName("temperature K")).toBe("temperature");
    expect(gridName("rho_b kg/m^3")).toBe("rho_b");
  });
});
