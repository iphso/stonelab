import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, test } from "vitest";
import { brickGrid, decodeRenderFrame, dilateBricks, encodeRenderFrame, RENDER_BRICK_BYTES, type RenderFrame } from "../../src/cinema/render-cache";
import { cacheKind, RenderCacheReader, RenderCacheWriter, SimCacheReader } from "../../src/cinema/cache-node";

const dims: [number, number, number] = [19, 23, 11];

function frame(index: number, ids: number[]): RenderFrame {
  const n = ids.length;
  const vol = new Uint8Array(n * RENDER_BRICK_BYTES).map((_, i) => (i * 7 + index) & 255);
  const vel = new Uint8Array(n * RENDER_BRICK_BYTES).map((_, i) => (i * 13 + index) & 255);
  return { index, t: index / 30, simTime: index / 60, state: { time: index, params: { ambient: 300 } }, ids: Uint32Array.from(ids), vol, vel };
}

describe("render cache frames", () => {
  test("round-trip", () => {
    const f = frame(3, [0, 4, 17]);
    const g = decodeRenderFrame(encodeRenderFrame(f, dims));
    expect(g.dims).toEqual(dims);
    expect([...g.ids]).toEqual([0, 4, 17]);
    expect(Buffer.compare(Buffer.from(g.vol), Buffer.from(f.vol))).toBe(0);
    expect(Buffer.compare(Buffer.from(g.vel), Buffer.from(f.vel))).toBe(0);
    expect(g.state).toEqual(f.state);
  });
  test("an empty frame", () => {
    const g = decodeRenderFrame(encodeRenderFrame(frame(0, []), dims));
    expect(g.ids.length).toBe(0);
    expect(g.vol.byteLength).toBe(0);
  });
  test("sections must match the brick count", () => {
    const f = { ...frame(1, [2]), vel: new Uint8Array(8) };
    expect(() => encodeRenderFrame(f, dims)).toThrow();
  });
});

describe("brick margin", () => {
  test("one brick on every side, clipped at the grid", () => {
    const [bx, by, bz] = brickGrid(dims); // 3 x 3 x 2
    const mask = new Uint32Array(bx * by * bz);
    mask[0] = 1;
    expect([...dilateBricks(mask, dims)]).toEqual([0, 1, 3, 4, 9, 10, 12, 13]);
    mask.fill(0);
    mask[1 + bx * 1] = 1; // centre of the bottom layer: every brick
    expect(dilateBricks(mask, dims).length).toBe(bx * by * bz);
    expect(dilateBricks(new Uint32Array(bx * by * bz), dims).length).toBe(0);
  });
});

describe("render cache on disk", () => {
  test("writes in the background, reads back in order, and is told apart from a sim cache", async () => {
    const dir = mkdtempSync(join(tmpdir(), "render-cache-"));
    try {
      const domain = { dims, origin: [0, 0, 0] as [number, number, number], dx: 0.1 } as never;
      const w = new RenderCacheWriter(dir, domain, { scene: "test" }, undefined, 2);
      const frames = [frame(0, [1]), frame(1, []), frame(2, [0, 5, 6, 17])];
      for (const f of frames) await w.add(f);
      await w.close();
      expect(cacheKind(dir)).toBe("render");
      expect(() => new SimCacheReader(dir)).toThrow(/render cache/);
      const r = new RenderCacheReader(dir);
      expect(r.manifest.frames.map((f) => f.index)).toEqual([0, 1, 2]);
      expect(r.manifest.meta).toEqual({ scene: "test" });
      for (const f of frames) {
        const g = await r.frame(f.index);
        expect([...g.ids]).toEqual([...f.ids]);
        expect(Buffer.compare(Buffer.from(g.vol), Buffer.from(f.vol))).toBe(0);
        expect(g.simTime).toBe(f.simTime);
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
