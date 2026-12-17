import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, test } from "vitest";
import { ACTIVITY_BLOCK } from "@stonelab/physics/grid/activity";
import { BRICK, cellVelocity, decodeBricks, decodeFrame, encodeBricks, encodeFrame, type FieldInfo } from "../../src/cinema/cache";
import { SimCacheReader, SimCacheWriter } from "../../src/cinema/cache-node";

const bitsEqual = (a: Float32Array, b: Float32Array) => Buffer.compare(Buffer.from(a.buffer, a.byteOffset, a.byteLength), Buffer.from(b.buffer, b.byteOffset, b.byteLength)) === 0;

// A grid that isn't a multiple of the brick size, ambient everywhere but a hot blob, with values a
// lossy or epsilon test would mangle (a denormal, -0, a NaN) and one cell a hair off ambient.
function field(dims: [number, number, number], stride: number): Float32Array {
  const [nx, ny, nz] = dims;
  const d = new Float32Array(nx * ny * nz * stride);
  for (let c = 0; c < nx * ny * nz; c++) d.set([293.15, 0, 0, 0].slice(0, stride), c * stride);
  for (let k = 4; k < 9; k++) for (let j = 10; j < 14; j++) for (let i = 2; i < 6; i++) d[(i + nx * (j + ny * k)) * stride] = 1200 + i;
  d[1] = 1e-45;
  d[(nx * ny * nz - 1) * stride] = -0;
  d[stride * 7 + 1] = NaN;
  d[stride * (nx * 20 + 3)] = Math.fround(293.15) + 3e-5;
  return d;
}

describe("brick-sparse cells", () => {
  test("bricks are the solvers' activity blocks (the P-2/P-4 layout)", () => expect(BRICK).toBe(ACTIVITY_BLOCK));
  const dims: [number, number, number] = [19, 23, 11];
  test.each([1, 2, 4])("round-trips bitwise (stride %i)", (stride) => {
    const d = field(dims, stride);
    const b = encodeBricks(d, dims, stride);
    expect(bitsEqual(decodeBricks(b, dims, stride), d)).toBe(true);
    // only the bricks touched keep data: of 3x3x2, the corner (denormal/NaN), the blob, the near-ambient cell, the far corner
    expect(b.ids.length).toBeLessThan(18);
    expect(b.ids.length).toBeGreaterThan(0);
  });
  test("an all-background field keeps no bricks", () => {
    const d = new Float32Array(19 * 23 * 11).fill(5);
    const b = encodeBricks(d, dims, 1);
    expect(b.ids.length).toBe(0);
    expect(bitsEqual(decodeBricks(b, dims, 1), d)).toBe(true);
  });
});

describe("frames", () => {
  const dims: [number, number, number] = [19, 23, 11];
  const fields: Record<string, FieldInfo> = {
    gas: { layout: "cell", stride: 4, channels: ["T", "fuel", "smoke", "steam"], count: 19 * 23 * 11 },
    ground: { layout: "column", stride: 4, channels: ["a", "b", "c", "d"] },
    sparks: { layout: "particles", stride: 8, channels: [], count: 3 },
  };
  const data = { gas: field(dims, 4), ground: Float32Array.from({ length: 19 * 11 * 4 }, (_, i) => i * 0.5), sparks: Float32Array.from({ length: 24 }, (_, i) => -i) };
  const frame = { index: 7, t: 7 / 30, simTime: 6.2, state: { params: { ambient: 293.15 }, obstacle: null }, data };

  test("encode/decode keeps every field and the state", () => {
    const back = decodeFrame(encodeFrame(frame, fields, dims));
    expect(back.index).toBe(7);
    expect(back.simTime).toBe(6.2);
    expect(back.state).toEqual(frame.state);
    for (const k of Object.keys(fields)) expect(bitsEqual(back.data[k]!, data[k as keyof typeof data])).toBe(true);
  });

  test("written and streamed back from disk", async () => {
    const dir = mkdtempSync(join(tmpdir(), "slc-"));
    try {
      const w = new SimCacheWriter(dir, { origin: [0, 0, 0], dx: 0.1, dims }, fields, { app: "test" });
      // (add moves the arrays to the writer thread, so each call gets its own copies)
      const copy = () => Object.fromEntries(Object.entries(data).map(([k, a]) => [k, a.slice()]));
      await w.add({ ...frame, data: copy() });
      await w.add({ ...frame, index: 8, simTime: 6.3, data: copy() });
      await w.close();
      const r = new SimCacheReader(dir);
      expect(r.manifest.meta).toEqual({ app: "test" });
      expect(r.manifest.frames.map((f) => f.index)).toEqual([7, 8]);
      const f7 = await r.frame(7);
      expect(bitsEqual(f7.data.gas!, data.gas)).toBe(true);
      expect((await r.frame(8)).simTime).toBe(6.3);
      await expect(r.frame(9)).rejects.toThrow(/no cached frame 9/);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test("a frame the writer thread can't write fails the run", async () => {
    const dir = mkdtempSync(join(tmpdir(), "slc-"));
    try {
      const w = new SimCacheWriter(dir, { origin: [0, 0, 0], dx: 0.1, dims }, fields, { app: "test" });
      await w.add({ ...frame, data: { ground: data.ground.slice() } });
      await expect(w.close()).rejects.toThrow(/frame 7: .*no data for field gas/);
      expect(new SimCacheReader(dir).manifest.frames).toEqual([]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe("cellVelocity", () => {
  // u = x, v = 2y, w = -z on the faces (face coordinates in cells): cell centres get (i+1/2, 2(j+1/2), -(k+1/2))
  test("averages each cell's two faces per axis", () => {
    const [nx, ny, nz] = [3, 4, 5];
    const faces = new Float32Array((nx + 1) * ny * nz + nx * (ny + 1) * nz + nx * ny * (nz + 1));
    let f = 0;
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i <= nx; i++) faces[f++] = i;
    for (let k = 0; k < nz; k++) for (let j = 0; j <= ny; j++) for (let i = 0; i < nx; i++) faces[f++] = 2 * j;
    for (let k = 0; k <= nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) faces[f++] = -k;
    const v = cellVelocity(faces, [nx, ny, nz]);
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = 3 * (i + nx * (j + ny * k));
      expect([v[c], v[c + 1], v[c + 2]]).toEqual([i + 0.5, 2 * j + 1, -(k + 0.5)]);
    }
  });
});
