import { describe, expect, it } from "vitest";
import { lookAt, multiply, perspective } from "../src/render/mat4.js";

function identity(): Float32Array {
  const m = new Float32Array(16);
  m[0] = 1;
  m[5] = 1;
  m[10] = 1;
  m[15] = 1;
  return m;
}

function transformPoint(m: Float32Array, p: readonly [number, number, number]): [number, number, number, number] {
  const [x, y, z] = p;
  return [
    m[0]! * x + m[4]! * y + m[8]! * z + m[12]!,
    m[1]! * x + m[5]! * y + m[9]! * z + m[13]!,
    m[2]! * x + m[6]! * y + m[10]! * z + m[14]!,
    m[3]! * x + m[7]! * y + m[11]! * z + m[15]!,
  ];
}

describe("multiply", () => {
  it("multiplying by the identity is a no-op", () => {
    const m = perspective(Math.PI / 3, 16 / 9, 0.1, 100);
    const result = multiply(m, identity());
    expect(Array.from(result)).toEqual(Array.from(m));
    const result2 = multiply(identity(), m);
    expect(Array.from(result2)).toEqual(Array.from(m));
  });
});

describe("lookAt", () => {
  it("places the origin directly in front of the camera along -Z in view space", () => {
    const view = lookAt([0, 0, 5], [0, 0, 0], [0, 1, 0]);
    const [x, y, z] = transformPoint(view, [0, 0, 0]);
    expect(x).toBeCloseTo(0, 6);
    expect(y).toBeCloseTo(0, 6);
    expect(z).toBeCloseTo(-5, 6);
  });

  it("keeps the eye position at the view-space origin", () => {
    const eye: [number, number, number] = [3, 2, 5];
    const view = lookAt(eye, [0, 0, 0], [0, 1, 0]);
    const [x, y, z] = transformPoint(view, eye);
    expect(x).toBeCloseTo(0, 5);
    expect(y).toBeCloseTo(0, 5);
    expect(z).toBeCloseTo(0, 5);
  });
});

describe("perspective", () => {
  it("maps the near plane to NDC z=0 and the far plane to NDC z=1 (WebGPU's [0,1] depth range, not OpenGL's [-1,1])", () => {
    const near = 1;
    const far = 100;
    const m = perspective(Math.PI / 2, 1, near, far);

    const [, , zNear, wNear] = transformPoint(m, [0, 0, -near]);
    expect(zNear / wNear).toBeCloseTo(0, 6);

    const [, , zFar, wFar] = transformPoint(m, [0, 0, -far]);
    expect(zFar / wFar).toBeCloseTo(1, 6);
  });
});

describe("invert", () => {
  it("round-trips a view-projection matrix to identity", async () => {
    const { invert } = await import("../src/render/mat4.js");
    const vp = multiply(perspective(0.8, 1.5, 0.1, 50), lookAt([3, 2, 5], [0.5, 0.2, 0.1], [0, 1, 0]));
    const inv = invert(vp)!;
    const product = multiply(vp, inv);
    for (let i = 0; i < 16; i++) expect(product[i]!).toBeCloseTo(i % 5 === 0 ? 1 : 0, 4);
    expect(invert(new Float32Array(16))).toBeNull();
  });
});
