import { describe, expect, it } from "vitest";
import { PARTICLE_TILE as P2G_TILE, TILE_FACES as P2G_TILE_FACES } from "../../src/liquid/particle-tiles.js";

describe("tiled P2G", () => {
  it("fits a tile's face sums in WebGPU's default workgroup memory", () => {
    // Mass + momentum (i32 each) per face, plus a few words of bookkeeping.
    expect(2 * P2G_TILE_FACES * 4 + 64).toBeLessThanOrEqual(16384);
  });

  it("covers the stencil halo: tile + 2 cells across each axis, + 1 along it", () => {
    const [x, y, z] = P2G_TILE;
    expect(P2G_TILE_FACES).toBe((x + 1) * (y + 2) * (z + 2) + (x + 2) * (y + 1) * (z + 2) + (x + 2) * (y + 2) * (z + 1));
  });
});
