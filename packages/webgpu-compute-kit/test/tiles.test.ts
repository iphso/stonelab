import { describe, expect, it } from "vitest";
import { createMockDevice } from "./mock-gpu.js";
import { PipelineCache } from "../src/pipeline.js";
import { SPARSE_TILE, TileList, tileDims, tileWgsl } from "../src/tiles.js";

describe("tiles", () => {
  it("counts tiles per axis, rounding up", () => {
    expect(SPARSE_TILE[0] * SPARSE_TILE[1] * SPARSE_TILE[2]).toBe(64);
    expect(tileDims([33, 4, 5])).toEqual([3, 2, 3]);
    expect(tileDims([8, 8, 8], [4, 4, 4])).toEqual([2, 2, 2]);
  });

  it("generates tile geometry over the given dims expression", () => {
    const src = tileWgsl("params.dims");
    expect(src).toContain("(params.dims + TILE_SHAPE");
    for (const fn of ["tileDims", "tileCellCoords", "tileCell", "tileOf"]) expect(src).toContain(`fn ${fn}(`);
  });

  it("builds a list in three dispatches, and needs a mask or a mark", () => {
    const { device, dispatches } = createMockDevice();
    const pipelines = new PipelineCache(device);
    const list = device.createBuffer({ size: 4 * 1001, usage: 0 });
    expect(() => new TileList(device, pipelines, { label: "t", numTiles: 1000, list })).toThrow(/mask or a mark/);
    const mask = device.createBuffer({ size: 4000, usage: 0 });
    const tiles = new TileList(device, pipelines, { label: "t", numTiles: 1000, list, mask });
    tiles.encode(device.createCommandEncoder().beginComputePass());
    expect(dispatches.length).toBe(3);
    tiles.listAll();
  });
});
