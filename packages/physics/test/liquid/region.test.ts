import { describe, expect, it } from "vitest";
import { regionRadius } from "../../src/liquid/region.js";

describe("liquid region", () => {
  it("dilates by whole tiles covering the reach on each axis (16x2x2 tiles)", () => {
    expect(regionRadius(1)).toEqual([1, 1, 1]);
    expect(regionRadius(5)).toEqual([1, 3, 3]);
    expect(regionRadius(17)).toEqual([2, 9, 9]);
  });
});
