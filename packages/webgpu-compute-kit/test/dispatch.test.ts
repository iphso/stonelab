import { describe, expect, it } from "vitest";
import { computeDispatchGrid, MAX_WORKGROUPS_PER_DIMENSION } from "../src/dispatch.js";

describe("computeDispatchGrid", () => {
  it("uses a 1D grid when workgroups fit in one dimension", () => {
    expect(computeDispatchGrid(1)).toEqual({ x: 1, y: 1 });
    expect(computeDispatchGrid(1000)).toEqual({ x: 1000, y: 1 });
    expect(computeDispatchGrid(MAX_WORKGROUPS_PER_DIMENSION)).toEqual({ x: MAX_WORKGROUPS_PER_DIMENSION, y: 1 });
  });

  it("spreads into a 2D grid once the 1D limit is exceeded", () => {
    const total = MAX_WORKGROUPS_PER_DIMENSION + 1;
    const grid = computeDispatchGrid(total)!;
    expect(grid.x).toBe(MAX_WORKGROUPS_PER_DIMENSION);
    expect(grid.x * grid.y).toBeGreaterThanOrEqual(total);
  });

  it("returns null when even a full 2D grid can't cover the request", () => {
    const total = MAX_WORKGROUPS_PER_DIMENSION * MAX_WORKGROUPS_PER_DIMENSION + 1;
    expect(computeDispatchGrid(total)).toBeNull();
  });
});
