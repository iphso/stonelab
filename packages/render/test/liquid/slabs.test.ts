import { describe, expect, it } from "vitest";
import { fieldSlabs } from "../../src/liquid/renderer.js";
import { sprayCoarsening, sprayLayout } from "../../src/pathtrace/liquid.js";

describe("fieldSlabs", () => {
  it("is the whole field when it fits", () => {
    expect(fieldSlabs([100, 20, 30], 60000)).toEqual([{ x0: 0, x1: 100, hold0: 0, hold1: 100 }]);
  });

  it("cuts a field too big for one buffer into slabs that fit, on 8-voxel columns, covering it once", () => {
    // the tsunami street at render factor 2, in 2 GB bindings
    const dims: [number, number, number] = [3308, 508, 406];
    const max = Math.floor(2147483644 / 4);
    const slabs = fieldSlabs(dims, max);
    expect(slabs.length).toBe(2);
    let x = 0;
    for (const s of slabs) {
      expect(s.x0).toBe(x);
      expect(s.x0 % 8).toBe(0);
      expect((s.hold1 - s.hold0) * dims[1] * dims[2]).toBeLessThanOrEqual(max);
      // the apron: the resolve's blur and the foam's reads stay inside what the slab holds
      expect(s.hold0).toBe(Math.max(0, s.x0 - 12));
      expect(s.hold1).toBe(Math.min(dims[0], s.x1 + 12));
      x = s.x1;
    }
    expect(x).toBe(dims[0]);
  });

  it("refuses a cross-section too big for any slab", () => {
    expect(() => fieldSlabs([100, 100, 100], 100 * 100 * 20)).toThrow();
  });
});

describe("sprayCoarsening", () => {
  it("keeps the render voxel when the spray grid fits, and coarsens by a divisor of the field when not", () => {
    expect(sprayCoarsening([1654, 254, 203], 536870911)).toBe(1);
    expect(sprayCoarsening([3308, 508, 406], 536870911)).toBe(2);
  });
});

describe("sprayLayout", () => {
  it("keeps the render voxel, packing two to a word when one a word won't fit, and coarsens only past that", () => {
    const limit = 2 ** 31 - 4;
    expect(sprayLayout([1654, 254, 203], limit)).toEqual({ coarse: 1, packed: false });
    // the street at render factor 2: 682 M voxels, 2.7 GB a word each, 1.36 GB packed
    expect(sprayLayout([3308, 508, 406], limit)).toEqual({ coarse: 1, packed: true });
    expect(sprayLayout([3308, 508, 812], limit)).toEqual({ coarse: 2, packed: false });
  });
});
