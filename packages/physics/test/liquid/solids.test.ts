import { describe, expect, it } from "vitest";
import { fractionInside, solidField } from "../../src/liquid/solids.js";

describe("fractionInside", () => {
  it("is 0 or 1 with every corner on one side", () => {
    expect(fractionInside(1, 1, 1, 1)).toBe(0);
    expect(fractionInside(-1, -1, -1, -1)).toBe(1);
  });

  it("measures a straight edge across the square", () => {
    // Inside below the line halfway up: corners 0, 1 at the bottom, 2, 3 at the top.
    expect(fractionInside(-1, -1, 1, 1)).toBeCloseTo(0.5);
    // A quarter of the way up.
    expect(fractionInside(-1, -1, 3, 3)).toBeCloseTo(0.25);
  });

  it("cuts a corner triangle, and its complement", () => {
    // Inside only near corner 0, the edge through the midpoints of its two sides.
    expect(fractionInside(-1, 1, 3, 1)).toBeCloseTo(0.125);
    expect(fractionInside(1, -1, -3, -1)).toBeCloseTo(0.875);
  });

  it("does not depend on which corner the list starts from", () => {
    const c = [-0.3, 0.7, 1.2, -0.1];
    const a = fractionInside(c[0]!, c[1]!, c[2]!, c[3]!);
    expect(fractionInside(c[1]!, c[2]!, c[3]!, c[0]!)).toBeCloseTo(a);
    expect(fractionInside(c[2]!, c[3]!, c[0]!, c[1]!)).toBeCloseTo(a);
  });
});

describe("solidField", () => {
  const field = solidField({
    shapes: [{ kind: "box", min: [0, 0, 0], max: [1, 0.2, 1] }],
    holes: [{ kind: "cylinder", center: [0.5, 0.5], radius: 0.1, y0: -1, y1: 1 }],
  });

  it("is the signed distance to a box", () => {
    expect(field.sdf([0.2, 0.1, 0.2])).toBeCloseTo(-0.1);
    expect(field.sdf([0.2, 0.5, 0.2])).toBeCloseTo(0.3);
  });

  it("cuts its holes through the shapes", () => {
    expect(field.sdf([0.5, 0.1, 0.5])).toBeGreaterThan(0);
    expect(field.sdf([0.65, 0.1, 0.5])).toBeLessThan(0);
  });

  it("writes the same shapes into its WGSL", () => {
    expect(field.wgsl).toContain("fn sceneSdf(p: vec3f) -> f32");
    expect(field.wgsl).toContain("sdBox(");
    expect(field.wgsl).toContain("d = max(d, -sdCylinderY(");
  });
});

describe("hidden solids", () => {
  it("stay in the sim's field but leave the renderer's visible field and materials", () => {
    const field = solidField({
      shapes: [
        { kind: "box", min: [0, 0, 0], max: [1, 1, 1], material: "brick" },
        { kind: "box", min: [2, 0, 0], max: [3, 1, 1], material: "crane", hidden: true },
      ],
    });
    expect(field.sdf([2.5, 0.5, 0.5])).toBeLessThan(0);
    expect(field.wgsl).toContain("vec3f(2.5, 0.5, 0.5)");
    const visible = field.renderWgsl.slice(field.renderWgsl.indexOf("fn visibleSdf"), field.renderWgsl.indexOf("fn sceneMaterial"));
    expect(visible).toContain("vec3f(0.5, 0.5, 0.5)");
    expect(visible).not.toContain("vec3f(2.5, 0.5, 0.5)");
    expect(field.renderWgsl).toContain("const SOLID_HI = vec3f(1.0, 1.0, 1.0)");
  });

  it("change nothing when none is hidden", () => {
    const field = solidField({ shapes: [{ kind: "box", min: [0, 0, 0], max: [1, 1, 1] }] });
    expect(field.renderWgsl).toContain("return sceneSdf(p);");
  });
});
